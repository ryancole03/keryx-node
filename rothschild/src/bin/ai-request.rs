use std::str::FromStr;

use clap::{Arg, Command, value_parser};
use keryx_consensus_core::tx::TransactionId;
use keryx_grpc_client::GrpcClient;
use keryx_notify::subscription::context::SubscriptionContext;
use keryx_rpc_core::notify::mode::NotificationMode;
use rothschild::{Result, devnet_address, parse_private_key, submit_refund, submit_sd_request, validate_funding};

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
    validate_funding(reward, priority_fee)?;

    let key = parse_private_key(matches.get_one::<String>("private-key").unwrap())?;
    let address = devnet_address(&key);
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
    let txid = match matches.subcommand().unwrap() {
        ("request", args) => {
            let prompt = args.get_one::<String>("prompt").unwrap().as_bytes().to_vec();
            let max_tokens = *args.get_one::<u32>("max-tokens").unwrap();
            submit_sd_request(&rpc, &key, reward, priority_fee, prompt, max_tokens).await?.request_txid
        }
        ("refund", args) => {
            let request_txid = TransactionId::from_str(args.get_one::<String>("request-txid").unwrap())?;
            submit_refund(&rpc, &key, reward, priority_fee, request_txid).await?
        }
        _ => unreachable!(),
    };

    println!("{txid}");
    Ok(())
}
