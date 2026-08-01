use std::{error::Error, io};

use keryx_addresses::{Address, Prefix, Version};
use keryx_consensus_core::{
    Hash,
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
    AiRequestPayload, AiRequestState, MAX_AI_REQUEST_PAYLOAD_LEN, MIN_AI_REQUEST_PAYLOAD_LEN, MIN_AI_REQUEST_PRIORITY_FEE,
    build_ai_request_state_script,
};
use keryx_rpc_core::{RpcUtxoEntry, api::rpc::RpcApi};
use keryx_txscript::pay_to_address_script;
use secp256k1::Keypair;

pub const SD_1_5_MODEL_ID: [u8; 32] = [
    0x96, 0x85, 0x39, 0x4c, 0xae, 0x6e, 0xde, 0x69, 0xf2, 0x8d, 0x17, 0x99, 0xad, 0x54, 0xbd, 0x7c, 0x05, 0x9a, 0x94, 0x1e, 0xb3,
    0xd3, 0x05, 0x48, 0x02, 0xbf, 0x31, 0x84, 0x22, 0x29, 0x47, 0x45,
];
pub const REFUND_SEQUENCE: u64 = 1_000;
pub const MAX_SD_PROMPT_BYTES: usize = MAX_AI_REQUEST_PAYLOAD_LEN - MIN_AI_REQUEST_PAYLOAD_LEN;

pub type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub struct FundedRequest {
    pub transaction: Transaction,
    pub request_txid: TransactionId,
    pub serialized_payload: Vec<u8>,
    pub derived_seed: u64,
    pub selected_outpoints: Vec<TransactionOutpoint>,
}

pub struct SubmittedRequest {
    pub request_txid: TransactionId,
    pub pre_submit_sink: Hash,
    pub serialized_payload: Vec<u8>,
    pub derived_seed: u64,
    pub selected_outpoints: Vec<TransactionOutpoint>,
}

impl SubmittedRequest {
    pub fn from_funded(request: FundedRequest, pre_submit_sink: Hash) -> Self {
        Self {
            request_txid: request.request_txid,
            pre_submit_sink,
            serialized_payload: request.serialized_payload,
            derived_seed: request.derived_seed,
            selected_outpoints: request.selected_outpoints,
        }
    }
}

pub fn parse_private_key(hex: &str) -> Result<Keypair> {
    let mut bytes = [0u8; 32];
    faster_hex::hex_decode(hex.as_bytes(), &mut bytes).map_err(|_| input_error("private-key must be exactly 64 hex characters"))?;
    Ok(Keypair::from_seckey_slice(secp256k1::SECP256K1, &bytes)?)
}

pub fn devnet_address(key: &Keypair) -> Address {
    Address::new(Prefix::from(NetworkType::Devnet), Version::PubKey, &key.x_only_public_key().0.serialize())
}

pub fn validate_funding(reward: u64, priority_fee: u64) -> Result<()> {
    if reward == 0 || priority_fee < MIN_AI_REQUEST_PRIORITY_FEE {
        return Err(input_error("reward must be positive and priority-fee must be at least 30000000 sompi"));
    }
    Ok(())
}

pub fn is_mature(entry: &RpcUtxoEntry, virtual_daa_score: u64) -> bool {
    let confirmations = if entry.is_coinbase { DEVNET_PARAMS.coinbase_maturity() * 2 } else { 10 };
    entry.block_daa_score.saturating_add(confirmations) < virtual_daa_score
}

pub fn derived_seed(request_txid: TransactionId) -> u64 {
    let bytes = request_txid.as_bytes();
    u64::from_le_bytes(bytes[..8].try_into().expect("transaction IDs are 32 bytes"))
}

pub fn build_sd_request(
    key: &Keypair,
    reward: u64,
    priority_fee: u64,
    prompt: Vec<u8>,
    max_tokens: u32,
    available: Vec<(TransactionOutpoint, UtxoEntry)>,
) -> Result<FundedRequest> {
    validate_funding(reward, priority_fee)?;
    let payload = serialize_payload(reward, priority_fee, prompt, max_tokens)?;
    let required = reward.checked_add(priority_fee).ok_or_else(|| input_error("reward plus fee overflows"))?;
    let selected = select_funding(available, required)?;
    let total = selected.iter().map(|(_, entry)| entry.amount).sum::<u64>();
    let selected_outpoints = selected.iter().map(|(outpoint, _)| *outpoint).collect::<Vec<_>>();
    let entries = selected.into_iter().map(|(_, entry)| entry).collect();
    let address = devnet_address(key);
    let pubkey = key.x_only_public_key().0.serialize();
    let outputs = vec![
        TransactionOutput::new(total - required, pay_to_address_script(&address)),
        TransactionOutput::new(
            reward,
            ScriptPublicKey::from_vec(0, build_ai_request_state_script(&AiRequestState { requester_pubkey: pubkey })),
        ),
    ];
    let mut transaction = signed_transaction(
        Transaction::new_non_finalized(
            TX_VERSION,
            selected_outpoints.iter().map(|outpoint| TransactionInput::new(*outpoint, vec![], 0, 1)).collect(),
            outputs,
            0,
            SUBNETWORK_ID_AI_REQUEST,
            0,
            payload.clone(),
        ),
        entries,
        key.clone(),
    );
    transaction.finalize();
    let request_txid = transaction.id();
    Ok(FundedRequest {
        transaction,
        request_txid,
        serialized_payload: payload,
        derived_seed: derived_seed(request_txid),
        selected_outpoints,
    })
}

pub fn build_sd_requests(
    key: &Keypair,
    reward: u64,
    priority_fee: u64,
    prompt: Vec<u8>,
    max_tokens: u32,
    count: usize,
    mut available: Vec<(TransactionOutpoint, UtxoEntry)>,
) -> Result<Vec<FundedRequest>> {
    if count == 0 {
        return Err(input_error("request count must be positive"));
    }
    let mut requests = Vec::with_capacity(count);
    for _ in 0..count {
        let request = build_sd_request(key, reward, priority_fee, prompt.clone(), max_tokens, available.clone())?;
        available.retain(|(outpoint, _)| !request.selected_outpoints.contains(outpoint));
        requests.push(request);
    }
    Ok(requests)
}

pub async fn submit_sd_request(
    rpc: &GrpcClient,
    key: &Keypair,
    reward: u64,
    priority_fee: u64,
    prompt: Vec<u8>,
    max_tokens: u32,
) -> Result<SubmittedRequest> {
    let (pre_submit_sink, mut requests) = prepare_sd_requests(rpc, key, reward, priority_fee, prompt, max_tokens, 1).await?;
    let request = requests.pop().expect("one request was built");
    rpc.submit_transaction(request.transaction.as_ref().into(), false).await?;
    Ok(SubmittedRequest::from_funded(request, pre_submit_sink))
}

pub async fn prepare_sd_requests(
    rpc: &GrpcClient,
    key: &Keypair,
    reward: u64,
    priority_fee: u64,
    prompt: Vec<u8>,
    max_tokens: u32,
    count: usize,
) -> Result<(Hash, Vec<FundedRequest>)> {
    let dag = rpc.get_block_dag_info().await?;
    ensure_devnet(dag.network.network_type)?;
    let address = devnet_address(key);
    let available = rpc
        .get_utxos_by_addresses(vec![address])
        .await?
        .into_iter()
        .filter(|item| is_mature(&item.utxo_entry, dag.virtual_daa_score))
        .map(|item| (TransactionOutpoint::from(item.outpoint), UtxoEntry::from(item.utxo_entry)))
        .collect();
    Ok((dag.sink, build_sd_requests(key, reward, priority_fee, prompt, max_tokens, count, available)?))
}

pub fn build_refund_transaction(key: &Keypair, reward: u64, priority_fee: u64, request_txid: TransactionId) -> Result<Transaction> {
    validate_funding(reward, priority_fee)?;
    if reward <= priority_fee {
        return Err(input_error("reward must exceed priority-fee for a nonzero refund"));
    }
    let pubkey = key.x_only_public_key().0.serialize();
    let state_spk = ScriptPublicKey::from_vec(0, build_ai_request_state_script(&AiRequestState { requester_pubkey: pubkey }));
    let entry = UtxoEntry::new(reward, state_spk, 0, false);
    let mut transaction = signed_transaction(
        Transaction::new_non_finalized(
            TX_VERSION,
            vec![TransactionInput::new(TransactionOutpoint::new(request_txid, 1), vec![], REFUND_SEQUENCE, 1)],
            vec![TransactionOutput::new(reward - priority_fee, pay_to_address_script(&devnet_address(key)))],
            0,
            SUBNETWORK_ID_NATIVE,
            0,
            vec![],
        ),
        vec![entry],
        key.clone(),
    );
    transaction.inputs[0].signature_script.push(0x51);
    transaction.finalize();
    Ok(transaction)
}

pub async fn submit_refund(
    rpc: &GrpcClient,
    key: &Keypair,
    reward: u64,
    priority_fee: u64,
    request_txid: TransactionId,
) -> Result<TransactionId> {
    let dag = rpc.get_block_dag_info().await?;
    ensure_devnet(dag.network.network_type)?;
    let transaction = build_refund_transaction(key, reward, priority_fee, request_txid)?;
    let txid = transaction.id();
    rpc.submit_transaction(transaction.as_ref().into(), false).await?;
    Ok(txid)
}

fn serialize_payload(reward: u64, priority_fee: u64, prompt: Vec<u8>, max_tokens: u32) -> Result<Vec<u8>> {
    let payload = AiRequestPayload::new(SD_1_5_MODEL_ID, max_tokens, reward, priority_fee, prompt).serialize();
    if payload.len() > MAX_AI_REQUEST_PAYLOAD_LEN {
        return Err(input_error("prompt is too long for an AiRequest payload"));
    }
    Ok(payload)
}

fn select_funding(
    mut available: Vec<(TransactionOutpoint, UtxoEntry)>,
    required: u64,
) -> Result<Vec<(TransactionOutpoint, UtxoEntry)>> {
    available.sort_unstable_by_key(|(_, entry)| std::cmp::Reverse(entry.amount));
    let mut selected = Vec::new();
    let mut total = 0u64;
    for utxo in available {
        total = total.checked_add(utxo.1.amount).ok_or_else(|| input_error("selected UTXO value overflows"))?;
        selected.push(utxo);
        if total > required {
            return Ok(selected);
        }
    }
    Err(input_error("mature requester UTXOs do not cover reward plus fee"))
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

fn ensure_devnet(network_type: NetworkType) -> Result<()> {
    if network_type != NetworkType::Devnet {
        return Err(input_error("refusing to run: RPC is not devnet"));
    }
    Ok(())
}

fn input_error(message: &'static str) -> Box<dyn Error + Send + Sync> {
    io::Error::new(io::ErrorKind::InvalidInput, message).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utxo(id: u8, amount: u64) -> (TransactionOutpoint, UtxoEntry) {
        (
            TransactionOutpoint::new(Hash::from_bytes([id; 32]), 0),
            UtxoEntry::new(amount, ScriptPublicKey::from_vec(0, vec![]), 0, false),
        )
    }

    #[test]
    fn prompt_bounds() {
        let overhead = serialize_payload(1, MIN_AI_REQUEST_PRIORITY_FEE, vec![], 0).unwrap().len();
        let max_prompt = MAX_AI_REQUEST_PAYLOAD_LEN - overhead;
        assert_eq!(MAX_SD_PROMPT_BYTES, max_prompt);
        assert!(serialize_payload(1, MIN_AI_REQUEST_PRIORITY_FEE, vec![0; max_prompt], 0).is_ok());
        assert!(serialize_payload(1, MIN_AI_REQUEST_PRIORITY_FEE, vec![0; max_prompt + 1], 0).is_err());
    }

    #[test]
    fn funding_selection_uses_multiple_largest_utxos() {
        let selected = select_funding(vec![utxo(1, 6), utxo(2, 4), utxo(3, 10)], 15).unwrap();
        assert_eq!(selected.iter().map(|(_, entry)| entry.amount).collect::<Vec<_>>(), vec![10, 6]);
    }

    #[test]
    fn exact_and_insufficient_funding_are_rejected() {
        assert!(select_funding(vec![utxo(1, 10)], 10).is_err());
        assert!(select_funding(vec![utxo(1, 9)], 10).is_err());
    }

    #[test]
    fn batch_requests_reserve_disjoint_funding() {
        let key = Keypair::from_seckey_slice(secp256k1::SECP256K1, &[7; 32]).unwrap();
        let requests = build_sd_requests(
            &key,
            50_000_000,
            MIN_AI_REQUEST_PRIORITY_FEE,
            b"two images".to_vec(),
            0,
            2,
            vec![utxo(1, 100_000_000), utxo(2, 100_000_000)],
        )
        .unwrap();
        assert_eq!(requests.len(), 2);
        assert_ne!(requests[0].selected_outpoints, requests[1].selected_outpoints);
        assert_ne!(requests[0].request_txid, requests[1].request_txid);
    }

    #[test]
    fn seed_uses_first_txid_word_little_endian() {
        let mut bytes = [0u8; 32];
        bytes[..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(derived_seed(Hash::from_bytes(bytes)), 0x0807_0605_0403_0201);
    }
}
