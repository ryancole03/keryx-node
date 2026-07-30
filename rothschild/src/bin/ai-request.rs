use std::{error::Error, io, str::FromStr};

use clap::{Arg, Command, value_parser};
use keryx_addresses::{Address, Prefix, Version};
use keryx_consensus_core::{
    config::params::DEVNET_PARAMS,
    constants::TX_VERSION,
    mass::MassCalculator,
    network::NetworkType,
    sign::sign,
    subnets::{SUBNETWORK_ID_AI_REQUEST, SUBNETWORK_ID_NATIVE},
    tx::{
        MutableTransaction, ScriptPublicKey, Transaction, TransactionId, TransactionInput, TransactionOutpoint, TransactionOutput,
        UtxoEntry,
    },
};
use keryx_grpc_client::GrpcClient;
use keryx_inference::{
    AiRequestPayload, AiRequestState, MAX_AI_REQUEST_PAYLOAD_LEN, MIN_AI_REQUEST_PRIORITY_FEE, build_ai_request_state_script,
};
use keryx_notify::subscription::context::SubscriptionContext;
use keryx_rpc_core::{RpcUtxoEntry, api::rpc::RpcApi, notify::mode::NotificationMode};
use keryx_txscript::pay_to_address_script;
use secp256k1::Keypair;

const SD_1_5_MODEL_ID: [u8; 32] = [
    0x96, 0x85, 0x39, 0x4c, 0xae, 0x6e, 0xde, 0x69, 0xf2, 0x8d, 0x17, 0x99, 0xad, 0x54, 0xbd, 0x7c, 0x05, 0x9a, 0x94, 0x1e, 0xb3,
    0xd3, 0x05, 0x48, 0x02, 0xbf, 0x31, 0x84, 0x22, 0x29, 0x47, 0x45,
];
const REFUND_SEQUENCE: u64 = 1_000;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[tokio::main]
async fn main() -> Result<()> {
    let matches = Command::new("ai-request")
        .about("Submit or refund a funded SD 1.5 AiRequest (devnet only)")
        .arg(Arg::new("rpc").long("rpc").required(true).help("keryxd gRPC host:port"))
        .arg(Arg::new("private-key").long("private-key").required(true).help("32-byte requester private key in hex"))
        .arg(
            Arg::new("reward")
                .long("reward")
                .required(true)
                .value_parser(value_parser!(u64))
                .help("Inference reward in sompi; must match the request escrow when refunding"),
        )
        .arg(
            Arg::new("priority-fee")
                .long("priority-fee")
                .default_value("30000000")
                .value_parser(value_parser!(u64))
                .help("Fee in sompi"),
        )
        .subcommand_required(true)
        .subcommand(
            Command::new("request")
                .arg(Arg::new("prompt").long("prompt").required(true))
                .arg(Arg::new("max-tokens").long("max-tokens").default_value("0").value_parser(value_parser!(u32))),
        )
        .subcommand(Command::new("refund").arg(Arg::new("request-txid").long("request-txid").required(true)))
        .get_matches();

    let rpc_server = matches.get_one::<String>("rpc").unwrap();
    let reward = *matches.get_one::<u64>("reward").unwrap();
    let priority_fee = *matches.get_one::<u64>("priority-fee").unwrap();
    if reward == 0 || priority_fee < MIN_AI_REQUEST_PRIORITY_FEE {
        return Err(input_error("reward must be positive and priority-fee must be at least 30000000 sompi"));
    }

    let key = parse_key(matches.get_one::<String>("private-key").unwrap())?;
    let pubkey = key.x_only_public_key().0.serialize();
    let address = Address::new(Prefix::from(NetworkType::Devnet), Version::PubKey, &pubkey);
    eprintln!("requester address: {address}");
    let rpc = GrpcClient::connect_with_args(
        NotificationMode::Direct,
        format!("grpc://{rpc_server}"),
        Some(SubscriptionContext::new()),
        true,
        None,
        false,
        Some(500_000),
        Default::default(),
    )
    .await?;
    let dag = rpc.get_block_dag_info().await?;
    if dag.network.network_type != NetworkType::Devnet {
        return Err(input_error("refusing to run: RPC is not devnet"));
    }

    let mut tx = match matches.subcommand().unwrap() {
        ("request", args) => {
            let prompt = args.get_one::<String>("prompt").unwrap().as_bytes().to_vec();
            let max_tokens = *args.get_one::<u32>("max-tokens").unwrap();
            let payload = AiRequestPayload::new(SD_1_5_MODEL_ID, max_tokens, reward, priority_fee, prompt).serialize();
            if payload.len() > MAX_AI_REQUEST_PAYLOAD_LEN {
                return Err(input_error("prompt is too long for an AiRequest payload"));
            }
            let required = reward.checked_add(priority_fee).ok_or_else(|| input_error("reward plus fee overflows"))?;
            let mut available = rpc
                .get_utxos_by_addresses(vec![address.clone()])
                .await?
                .into_iter()
                .filter(|item| is_mature(&item.utxo_entry, dag.virtual_daa_score))
                .map(|item| (TransactionOutpoint::from(item.outpoint), UtxoEntry::from(item.utxo_entry)))
                .collect::<Vec<_>>();
            available.sort_unstable_by_key(|(_, entry)| std::cmp::Reverse(entry.amount));
            let mut selected = Vec::new();
            let mut total = 0u64;
            for utxo in available {
                total = total.checked_add(utxo.1.amount).ok_or_else(|| input_error("selected UTXO value overflows"))?;
                selected.push(utxo);
                if total > required {
                    break;
                }
            }
            if total <= required {
                return Err(input_error("mature requester UTXOs do not cover reward plus fee"));
            }
            let (outpoints, entries): (Vec<_>, Vec<_>) = selected.into_iter().unzip();

            let outputs = vec![
                TransactionOutput::new(total - required, pay_to_address_script(&address)),
                TransactionOutput::new(
                    reward,
                    ScriptPublicKey::from_vec(0, build_ai_request_state_script(&AiRequestState { requester_pubkey: pubkey })),
                ),
            ];
            signed_transaction(
                Transaction::new_non_finalized(
                    TX_VERSION,
                    outpoints.into_iter().map(|outpoint| TransactionInput::new(outpoint, vec![], 0, 1)).collect(),
                    outputs,
                    0,
                    SUBNETWORK_ID_AI_REQUEST,
                    0,
                    payload,
                ),
                entries,
                key,
            )
        }
        ("refund", args) => {
            if reward <= priority_fee {
                return Err(input_error("reward must exceed priority-fee for a nonzero refund"));
            }
            let request_txid = TransactionId::from_str(args.get_one::<String>("request-txid").unwrap())?;
            let state_spk = ScriptPublicKey::from_vec(0, build_ai_request_state_script(&AiRequestState { requester_pubkey: pubkey }));
            let entry = UtxoEntry::new(reward, state_spk, 0, false);
            let mut tx = signed_transaction(
                Transaction::new_non_finalized(
                    TX_VERSION,
                    vec![TransactionInput::new(TransactionOutpoint::new(request_txid, 1), vec![], REFUND_SEQUENCE, 1)],
                    vec![TransactionOutput::new(reward - priority_fee, pay_to_address_script(&address))],
                    0,
                    SUBNETWORK_ID_NATIVE,
                    0,
                    vec![],
                ),
                vec![entry],
                key,
            );
            tx.inputs[0].signature_script.push(0x51); // OP_TRUE selects the requester refund branch.
            tx
        }
        _ => unreachable!(),
    };

    tx.finalize();
    let txid = tx.id();
    rpc.submit_transaction(tx.as_ref().into(), false).await?;
    println!("{txid}");
    Ok(())
}

fn signed_transaction(tx: Transaction, entries: Vec<UtxoEntry>, key: Keypair) -> Transaction {
    let signable = MutableTransaction::with_entries(tx, entries);
    let mass = MassCalculator::new_with_consensus_params(&DEVNET_PARAMS)
        .calc_contextual_masses(&signable.as_verifiable())
        .expect("one nonzero input and output")
        .storage_mass;
    signable.tx.set_mass(mass);
    sign(signable, key).tx
}

fn parse_key(hex: &str) -> Result<Keypair> {
    let mut bytes = [0u8; 32];
    faster_hex::hex_decode(hex.as_bytes(), &mut bytes).map_err(|_| input_error("private-key must be exactly 64 hex characters"))?;
    Ok(Keypair::from_seckey_slice(secp256k1::SECP256K1, &bytes)?)
}

fn is_mature(entry: &RpcUtxoEntry, virtual_daa_score: u64) -> bool {
    let confirmations = if entry.is_coinbase { DEVNET_PARAMS.coinbase_maturity() * 2 } else { 10 };
    entry.block_daa_score.saturating_add(confirmations) < virtual_daa_score
}

fn input_error(message: &'static str) -> Box<dyn Error> {
    io::Error::new(io::ErrorKind::InvalidInput, message).into()
}
