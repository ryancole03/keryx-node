use std::{
    collections::{HashMap, HashSet},
    fs::{File, OpenOptions},
    io::{BufRead, BufReader, Read, Write},
    net::SocketAddr,
    path::{Path, PathBuf},
    str::FromStr,
    sync::{Arc, Mutex as StdMutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path as AxumPath, Request, State},
    http::{HeaderValue, StatusCode, header},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};
use clap::{Arg, Command, value_parser};
use keryx_consensus_core::{Hash, network::NetworkType, tx::TransactionId};
use keryx_grpc_client::GrpcClient;
use keryx_inference::{AiClaimPayload, AiResponsePayload, parse_ai_lease_state_script};
use keryx_notify::subscription::context::SubscriptionContext;
use keryx_rpc_core::{
    RpcDataVerbosityLevel, RpcOptionalTransaction, RpcTransaction, api::rpc::RpcApi, notify::mode::NotificationMode,
};
use rothschild::{
    MAX_SD_PROMPT_BYTES, SubmittedRequest, devnet_address, is_mature, parse_private_key, prepare_sd_requests,
    validate_funding,
};
use secp256k1::Keypair;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::{Mutex, RwLock};

const INDEX_HTML: &str = include_str!("../../static/index.html");
const MAX_RESULT_BYTES: usize = 1_048_576;
const PPM_HEADER: &[u8] = b"P6\n512 512\n255\n";
const PPM_LENGTH: usize = PPM_HEADER.len() + 512 * 512 * 3;
const SD_QUALITY_STEPS: [u32; 4] = [12, 20, 30, 40];

fn default_quality_steps() -> u32 {
    0
}

mod u64_string {
    use serde::{Deserializer, Serializer, de};
    use std::fmt;

    pub fn serialize<S: Serializer>(value: &u64, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&value.to_string())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
        struct Visitor;

        impl<'de> de::Visitor<'de> for Visitor {
            type Value = u64;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an unsigned integer or decimal string")
            }

            fn visit_u64<E: de::Error>(self, value: u64) -> Result<u64, E> {
                Ok(value)
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<u64, E> {
                value.parse().map_err(E::custom)
            }
        }

        deserializer.deserialize_any(Visitor)
    }
}

type WebResult<T> = Result<T, AppError>;

#[derive(Clone)]
struct AppState {
    rpc: Arc<GrpcClient>,
    key: Keypair,
    reward: u64,
    priority_fee: u64,
    ipfs_api: SocketAddr,
    requests: Arc<RwLock<HashMap<String, RequestRecord>>>,
    tracker: Arc<RwLock<ChainTracker>>,
    results: Arc<RwLock<HashMap<String, Bytes>>>,
    submit_lock: Arc<Mutex<()>>,
    journal: Arc<Journal>,
    anchor: Arc<Mutex<Hash>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct RequestRecord {
    request_txid: String,
    prompt: String,
    #[serde(default = "default_quality_steps")]
    quality_steps: u32,
    #[serde(with = "u64_string")]
    derived_seed: u64,
    reward_sompi: u64,
    priority_fee_sompi: u64,
    pre_submit_sink: String,
    status: String,
    claim_txid: Option<String>,
    claimant: Option<String>,
    response_txid: Option<String>,
    cid: Option<String>,
    response_length: Option<u32>,
    terminal_daa_score: Option<u64>,
    canonical: bool,
    ever_canonical: bool,
    error: Option<String>,
    updated_at: u64,
}

impl RequestRecord {
    fn submitted(prompt: String, quality_steps: u32, reward: u64, priority_fee: u64, request: SubmittedRequest) -> Self {
        Self {
            request_txid: request.request_txid.to_string(),
            prompt,
            quality_steps,
            derived_seed: request.derived_seed,
            reward_sompi: reward,
            priority_fee_sompi: priority_fee,
            pre_submit_sink: request.pre_submit_sink.to_string(),
            status: "request_pending".into(),
            claim_txid: None,
            claimant: None,
            response_txid: None,
            cid: None,
            response_length: None,
            terminal_daa_score: None,
            canonical: false,
            ever_canonical: false,
            error: None,
            updated_at: now(),
        }
    }

    fn reset_chain_state(&mut self) {
        self.status = if self.ever_canonical { "stale" } else { "request_pending" }.into();
        self.claim_txid = None;
        self.claimant = None;
        self.response_txid = None;
        self.cid = None;
        self.response_length = None;
        self.terminal_daa_score = None;
        self.canonical = false;
        self.error = None;
    }
}

#[derive(Serialize)]
struct SubmitResponse {
    requests: Vec<RequestRecord>,
    reward_sompi: u64,
    priority_fee_sompi: u64,
    error: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SubmitBody {
    prompt: String,
    count: u8,
    #[serde(default = "default_quality_steps")]
    quality_steps: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Outpoint {
    txid: String,
    index: u32,
}

#[derive(Clone, Debug)]
enum ChainEvent {
    Request { txid: String, daa_score: u64 },
    Lease { txid: String, request_txid: String, claimant: String, terminal_daa_score: u64, inputs: Vec<Outpoint> },
    Response { txid: String, request_txid: String, cid: String, response_length: u32, inputs: Vec<Outpoint> },
    NativeSpend { inputs: Vec<Outpoint> },
}

#[derive(Clone, Debug)]
struct BlockEvents {
    hash: String,
    events: Vec<ChainEvent>,
}

#[derive(Default)]
struct ChainTracker {
    blocks: Vec<BlockEvents>,
    virtual_daa_score: u64,
}

impl ChainTracker {
    fn remove(&mut self, hash: &str) {
        self.blocks.retain(|block| block.hash != hash);
    }

    fn add(&mut self, block: BlockEvents) {
        self.remove(&block.hash);
        self.blocks.push(block);
    }

    fn reduce(&self, record: &mut RequestRecord) {
        record.reset_chain_state();
        let mut state_outpoint = Outpoint { txid: record.request_txid.clone(), index: 1 };
        let mut request_seen = false;

        for block in &self.blocks {
            for event in &block.events {
                match event {
                    ChainEvent::Request { txid, daa_score } if txid == &record.request_txid => {
                        request_seen = true;
                        record.canonical = true;
                        record.ever_canonical = true;
                        record.status = "request_confirmed".into();
                        record.terminal_daa_score = Some(daa_score.saturating_add(1_000));
                    }
                    ChainEvent::Lease { txid, request_txid, claimant, terminal_daa_score, inputs }
                        if request_seen && request_txid == &record.request_txid && inputs.contains(&state_outpoint) =>
                    {
                        record.status = "lease_active".into();
                        record.claim_txid = Some(txid.clone());
                        record.claimant = Some(claimant.clone());
                        record.terminal_daa_score = Some(*terminal_daa_score);
                        state_outpoint = Outpoint { txid: txid.clone(), index: 0 };
                    }
                    ChainEvent::Response { txid, request_txid, cid, response_length, inputs }
                        if request_seen && request_txid == &record.request_txid && inputs.contains(&state_outpoint) =>
                    {
                        record.status = "response_confirmed".into();
                        record.response_txid = Some(txid.clone());
                        record.cid = Some(cid.clone());
                        record.response_length = Some(*response_length);
                    }
                    ChainEvent::NativeSpend { inputs } if request_seen && inputs.contains(&state_outpoint) => {
                        record.status = "refunded".into();
                    }
                    _ => {}
                }
            }
        }

        if request_seen
            && matches!(record.status.as_str(), "request_confirmed" | "lease_active")
            && record.terminal_daa_score.is_some_and(|deadline| self.virtual_daa_score >= deadline)
        {
            record.status = "refund_available".into();
        }
    }
}

struct Journal {
    file: StdMutex<File>,
}

#[derive(Serialize, Deserialize)]
struct PreparedJournalEntry {
    request: RequestRecord,
    transaction: RpcTransaction,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum JournalLine {
    Prepared(PreparedJournalEntry),
    Record(RequestRecord),
}

impl Journal {
    fn open(path: PathBuf) -> WebResult<(Self, HashMap<String, RequestRecord>, Option<Hash>, HashMap<String, RpcTransaction>)> {
        if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        repair_journal_tail(&path)?;
        let (records, anchor, prepared) = replay_journal(&path)?;
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        Ok((Self { file: StdMutex::new(file) }, records, anchor, prepared))
    }

    fn append(&self, record: &RequestRecord) -> WebResult<()> {
        self.write(record)
    }

    fn append_prepared(&self, request: &RequestRecord, transaction: &RpcTransaction) -> WebResult<()> {
        self.write(&PreparedJournalEntry { request: request.clone(), transaction: transaction.clone() })
    }

    fn write(&self, value: &impl Serialize) -> WebResult<()> {
        let mut file = self.file.lock().map_err(|_| AppError::internal("journal lock poisoned"))?;
        serde_json::to_writer(&mut *file, value)?;
        file.write_all(b"\n")?;
        file.flush()?;
        file.sync_data()?;
        Ok(())
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let matches = Command::new("image-web")
        .about("Local private-devnet image request console")
        .arg(Arg::new("listen").long("listen").default_value("127.0.0.1:8080"))
        .arg(Arg::new("rpc").long("rpc").required(true))
        .arg(Arg::new("private-key-file").long("private-key-file").required(true))
        .arg(Arg::new("ipfs-api").long("ipfs-api").default_value("127.0.0.1:5001"))
        .arg(Arg::new("journal").long("journal").default_value("image-web.ndjson"))
        .arg(Arg::new("reward").long("reward").default_value("50000000").value_parser(value_parser!(u64)))
        .arg(Arg::new("priority-fee").long("priority-fee").default_value("30000000").value_parser(value_parser!(u64)))
        .get_matches();

    let listen = parse_loopback(matches.get_one::<String>("listen").unwrap(), "listen")?;
    let rpc_server = matches.get_one::<String>("rpc").unwrap();
    let _rpc_addr = parse_loopback(rpc_server, "rpc")?;
    let ipfs_api = parse_loopback(matches.get_one::<String>("ipfs-api").unwrap(), "ipfs-api")?;
    let reward = *matches.get_one::<u64>("reward").unwrap();
    let priority_fee = *matches.get_one::<u64>("priority-fee").unwrap();
    validate_funding(reward, priority_fee)?;
    let key_hex = std::fs::read_to_string(matches.get_one::<String>("private-key-file").unwrap())?;
    let key = parse_private_key(key_hex.trim())?;
    let rpc = Arc::new(connect_rpc(rpc_server).await?);
    let dag = rpc.get_block_dag_info().await?;
    if dag.network.network_type != NetworkType::Devnet {
        return Err(AppError::bad_request("RPC is not devnet").into());
    }

    let (journal, records, replay_anchor, prepared) = Journal::open(PathBuf::from(matches.get_one::<String>("journal").unwrap()))?;
    let anchor = replay_anchor.unwrap_or(dag.sink);
    for transaction in prepared.into_values() {
        if let Err(error) = rpc.submit_transaction(transaction, false).await {
            eprintln!("prepared request replay deferred: {error}");
        }
    }
    let state = AppState {
        rpc,
        key,
        reward,
        priority_fee,
        ipfs_api,
        requests: Arc::new(RwLock::new(records)),
        tracker: Arc::new(RwLock::new(ChainTracker::default())),
        results: Arc::new(RwLock::new(HashMap::new())),
        submit_lock: Arc::new(Mutex::new(())),
        journal: Arc::new(journal),
        anchor: Arc::new(Mutex::new(anchor)),
    };

    let poll_state = state.clone();
    tokio::spawn(async move {
        loop {
            if let Err(error) = poll_chain(&poll_state).await {
                eprintln!("chain poll failed: {}", error.message);
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    });

    let app = Router::new()
        .route("/", get(index))
        .route("/ready", get(ready))
        .route("/favicon.ico", get(favicon))
        .route("/api/requests", post(create_requests))
        .route("/api/requests/{txid}", get(get_request))
        .route("/api/requests/{txid}/result", get(get_result))
        .layer(DefaultBodyLimit::max(16 * 1024))
        .layer(middleware::from_fn(security_headers))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(listen).await?;
    eprintln!("image web: http://{listen} requester={}", devnet_address(&key));
    axum::serve(listener, app).with_graceful_shutdown(shutdown()).await?;
    Ok(())
}

async fn connect_rpc(server: &str) -> Result<GrpcClient, Box<dyn std::error::Error + Send + Sync>> {
    Ok(GrpcClient::connect_with_args(
        NotificationMode::Direct,
        format!("grpc://{server}"),
        Some(SubscriptionContext::new()),
        true,
        None,
        false,
        Some(500_000),
        Default::default(),
    )
    .await?)
}

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn favicon() -> StatusCode {
    StatusCode::NO_CONTENT
}

async fn ready(State(state): State<AppState>) -> WebResult<StatusCode> {
    let dag = state.rpc.get_block_dag_info().await.map_err(AppError::from_display)?;
    let available = state
        .rpc
        .get_utxos_by_addresses(vec![devnet_address(&state.key)])
        .await
        .map_err(AppError::from_display)?
        .into_iter()
        .filter(|item| is_mature(&item.utxo_entry, dag.virtual_daa_score))
        .map(|item| item.utxo_entry.amount)
        .sum::<u64>();
    if available < state.reward + state.priority_fee {
        return Err(AppError::unavailable("waiting for mature requester funds"));
    }
    Ok(StatusCode::NO_CONTENT)
}

async fn create_requests(State(state): State<AppState>, Json(body): Json<SubmitBody>) -> WebResult<Json<SubmitResponse>> {
    validate_submission(&body)?;
    let prompt = body.prompt.trim().to_owned();
    let _guard = state.submit_lock.lock().await;
    let (pre_submit_sink, prepared) = prepare_sd_requests(
        state.rpc.as_ref(),
        &state.key,
        state.reward,
        state.priority_fee,
        prompt.as_bytes().to_vec(),
        body.quality_steps,
        body.count as usize,
    )
    .await
    .map_err(AppError::from_display)?;
    let mut created = Vec::with_capacity(prepared.len());
    let mut submission_error = None;
    for request in prepared {
        let rpc_transaction: RpcTransaction = request.transaction.as_ref().into();
        let submitted = SubmittedRequest::from_funded(request, pre_submit_sink);
        let mut record = RequestRecord::submitted(prompt.clone(), body.quality_steps, state.reward, state.priority_fee, submitted);
        state.journal.append_prepared(&record, &rpc_transaction)?;
        state.requests.write().await.insert(record.request_txid.clone(), record.clone());
        *state.anchor.lock().await = pre_submit_sink;
        match state.rpc.submit_transaction(rpc_transaction, false).await {
            Ok(_) => created.push(record),
            Err(error) => {
                record.error = Some(format!("submission acknowledgement failed; canonical tracking remains active: {error}"));
                record.updated_at = now();
                state.journal.append(&record)?;
                state.requests.write().await.insert(record.request_txid.clone(), record.clone());
                submission_error = record.error.clone();
                created.push(record);
                break;
            }
        }
    }
    Ok(Json(SubmitResponse {
        requests: created,
        reward_sompi: state.reward,
        priority_fee_sompi: state.priority_fee,
        error: submission_error,
    }))
}

async fn get_request(State(state): State<AppState>, AxumPath(txid): AxumPath<String>) -> WebResult<Json<RequestRecord>> {
    validate_txid(&txid)?;
    state.requests.read().await.get(&txid).cloned().map(Json).ok_or_else(|| AppError::not_found("request is not tracked"))
}

async fn get_result(State(state): State<AppState>, AxumPath(txid): AxumPath<String>) -> WebResult<Response> {
    validate_txid(&txid)?;
    let bytes =
        state.results.read().await.get(&txid).cloned().ok_or_else(|| AppError::not_found("validated result is not available"))?;
    Ok(([(header::CONTENT_TYPE, "image/x-portable-pixmap"), (header::CACHE_CONTROL, "no-store")], bytes).into_response())
}

async fn poll_chain(state: &AppState) -> WebResult<()> {
    let start = *state.anchor.lock().await;
    let response = state
        .rpc
        .get_virtual_chain_from_block_v2(start, Some(RpcDataVerbosityLevel::High), None)
        .await
        .map_err(AppError::from_display)?;
    let dag = state.rpc.get_block_dag_info().await.map_err(AppError::from_display)?;
    {
        let mut tracker = state.tracker.write().await;
        tracker.virtual_daa_score = dag.virtual_daa_score;
        for hash in response.removed_chain_block_hashes.iter() {
            tracker.remove(&hash.to_string());
        }
        let mut relevant = state.requests.read().await.keys().cloned().collect::<HashSet<_>>();
        for block in &tracker.blocks {
            for event in &block.events {
                if let ChainEvent::Lease { txid, .. } = event {
                    relevant.insert(txid.clone());
                }
            }
        }
        for accepted in response.chain_block_accepted_transactions.iter() {
            let hash = accepted
                .chain_block_header
                .hash
                .ok_or_else(|| AppError::internal("full chain response omitted block hash"))?
                .to_string();
            let daa_score = accepted.chain_block_header.daa_score.unwrap_or_default();
            let events = accepted
                .accepted_transactions
                .iter()
                .filter_map(|tx| classify_transaction(tx, daa_score))
                .filter(|event| match event {
                    ChainEvent::Request { txid, .. } => relevant.contains(txid),
                    ChainEvent::Lease { txid, request_txid, .. } if relevant.contains(request_txid) => {
                        relevant.insert(txid.clone());
                        true
                    }
                    ChainEvent::Response { request_txid, .. } => relevant.contains(request_txid),
                    ChainEvent::NativeSpend { inputs, .. } => inputs.iter().any(|input| relevant.contains(&input.txid)),
                    _ => false,
                })
                .collect::<Vec<_>>();
            if !events.is_empty() {
                tracker.add(BlockEvents { hash, events });
            }
        }
    }
    *state.anchor.lock().await = next_chain_anchor(&response.added_chain_block_hashes, start);

    let before = state.requests.read().await.clone();
    let tracker = state.tracker.read().await;
    let mut after = before.clone();
    for record in after.values_mut() {
        tracker.reduce(record);
    }
    drop(tracker);

    for (txid, record) in after.iter_mut() {
        if record.status == "response_confirmed" {
            if let (Some(cid), Some(length)) = (record.cid.clone(), record.response_length) {
                match fetch_and_validate_image(state.ipfs_api, &cid, length).await {
                    Ok(bytes) => {
                        state.results.write().await.insert(txid.clone(), bytes);
                        record.status = "image_available".into();
                        record.error = None;
                    }
                    Err(error) => record.error = Some(error.message),
                }
            }
        } else {
            state.results.write().await.remove(txid);
        }
        if before.get(txid) != Some(record) {
            record.updated_at = now();
            state.journal.append(record)?;
        }
    }
    let mut live = state.requests.write().await;
    merge_request_snapshots(&mut live, after);
    Ok(())
}

fn merge_request_snapshots(live: &mut HashMap<String, RequestRecord>, polled: HashMap<String, RequestRecord>) {
    live.extend(polled);
}

fn classify_transaction(tx: &RpcOptionalTransaction, daa_score: u64) -> Option<ChainEvent> {
    let txid = tx.verbose_data.as_ref()?.transaction_id?.to_string();
    let inputs = tx
        .inputs
        .iter()
        .filter_map(|input| {
            let outpoint = input.previous_outpoint.as_ref()?;
            Some(Outpoint { txid: outpoint.transaction_id?.to_string(), index: outpoint.index? })
        })
        .collect::<Vec<_>>();
    if let Some(claim) = tx.payload.as_deref().and_then(AiClaimPayload::deserialize) {
        let lease = tx.outputs.first()?.script_public_key.as_ref().and_then(|spk| parse_ai_lease_state_script(spk.script()))?;
        if claim.request_txid != lease.request_txid || claim.claimant_pubkey != lease.claimant_pubkey {
            return None;
        }
        return Some(ChainEvent::Lease {
            txid,
            request_txid: TransactionId::from_bytes(lease.request_txid).to_string(),
            claimant: faster_hex::hex_string(&lease.claimant_pubkey),
            terminal_daa_score: lease.terminal_daa_score,
            inputs,
        });
    }
    if let Some(response) = tx.payload.as_deref().and_then(AiResponsePayload::deserialize) {
        return Some(ChainEvent::Response {
            txid,
            request_txid: TransactionId::from_bytes(response.request_hash).to_string(),
            cid: response.cid_v0(),
            response_length: response.response_length,
            inputs,
        });
    }
    if !inputs.is_empty() && tx.payload.as_deref().is_none_or(|payload| payload.is_empty()) {
        return Some(ChainEvent::NativeSpend { inputs });
    }
    tx.payload.as_deref().is_some_and(|payload| !payload.is_empty()).then_some(ChainEvent::Request { txid, daa_score })
}

async fn fetch_and_validate_image(api: SocketAddr, cid: &str, expected_length: u32) -> WebResult<Bytes> {
    let cid = cid.to_owned();
    tokio::task::spawn_blocking(move || {
        let multihash = bs58::decode(&cid).into_vec().map_err(|_| AppError::bad_gateway("response CID is not base58"))?;
        if multihash.len() != 34 || multihash[..2] != [0x12, 0x20] {
            return Err(AppError::bad_gateway("response CID is not a CIDv0 sha2-256 multihash"));
        }
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(15))
            .timeout_connect(Duration::from_secs(2))
            .timeout_read(Duration::from_secs(10))
            .timeout_write(Duration::from_secs(2))
            .build();
        let block_url = format!("http://{api}/api/v0/block/get?arg={cid}");
        let block_response =
            agent.post(&block_url).call().map_err(|error| AppError::bad_gateway(format!("IPFS block request failed: {error}")))?;
        let mut block = Vec::new();
        block_response.into_reader().take((MAX_RESULT_BYTES + 1) as u64).read_to_end(&mut block).map_err(AppError::from)?;
        if block.len() > MAX_RESULT_BYTES || Sha256::digest(&block).as_slice() != &multihash[2..] {
            return Err(AppError::bad_gateway("IPFS root block does not match its CID"));
        }

        let cat_url = format!("http://{api}/api/v0/cat?arg={cid}");
        let response = agent.post(&cat_url).call().map_err(|error| AppError::bad_gateway(format!("IPFS cat failed: {error}")))?;
        let mut bytes = Vec::new();
        response.into_reader().take((MAX_RESULT_BYTES + 1) as u64).read_to_end(&mut bytes).map_err(AppError::from)?;
        validate_ppm(&bytes, expected_length)?;
        verify_unixfs_import(&agent, api, &cid, &bytes)?;
        Ok(Bytes::from(bytes))
    })
    .await
    .map_err(|_| AppError::internal("IPFS validation task failed"))?
}

fn verify_unixfs_import(agent: &ureq::Agent, api: SocketAddr, expected_cid: &str, bytes: &[u8]) -> WebResult<()> {
    let boundary = "keryx-verify-boundary";
    let mut body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"image.ppm\"\r\nContent-Type: image/x-portable-pixmap\r\n\r\n"
    )
    .into_bytes();
    body.extend_from_slice(bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let url = format!("http://{api}/api/v0/add?only-hash=true&pin=false&quieter=true");
    let response = agent
        .post(&url)
        .set("Content-Type", &format!("multipart/form-data; boundary={boundary}"))
        .send_bytes(&body)
        .map_err(|error| AppError::bad_gateway(format!("IPFS only-hash verification failed: {error}")))?;
    let response_body =
        response.into_string().map_err(|error| AppError::bad_gateway(format!("IPFS only-hash response failed: {error}")))?;
    let value: serde_json::Value = serde_json::from_str(&response_body)
        .map_err(|error| AppError::bad_gateway(format!("IPFS only-hash response was invalid: {error}")))?;
    if value.get("Hash").and_then(serde_json::Value::as_str) != Some(expected_cid) {
        return Err(AppError::bad_gateway("IPFS result bytes do not reproduce the committed CID"));
    }
    Ok(())
}

fn validate_ppm(bytes: &[u8], expected_length: u32) -> WebResult<()> {
    if bytes.len() > MAX_RESULT_BYTES {
        return Err(AppError::bad_gateway("IPFS result exceeds one MiB"));
    }
    if bytes.len() != expected_length as usize || bytes.len() != PPM_LENGTH {
        return Err(AppError::bad_gateway("IPFS result length does not match the payable response"));
    }
    if !bytes.starts_with(PPM_HEADER) {
        return Err(AppError::bad_gateway("IPFS result is not a 512x512 binary PPM"));
    }
    Ok(())
}

fn validate_submission(body: &SubmitBody) -> WebResult<()> {
    let prompt = body.prompt.trim();
    if prompt.is_empty() {
        return Err(AppError::bad_request("prompt is required"));
    }
    if prompt.len() > MAX_SD_PROMPT_BYTES {
        return Err(AppError::bad_request(format!("prompt exceeds {MAX_SD_PROMPT_BYTES} UTF-8 bytes")));
    }
    if !(1..=4).contains(&body.count) {
        return Err(AppError::bad_request("count must be between 1 and 4"));
    }
    if !SD_QUALITY_STEPS.contains(&body.quality_steps) {
        return Err(AppError::bad_request("quality steps must be one of 12, 20, 30, or 40"));
    }
    Ok(())
}

fn validate_txid(txid: &str) -> WebResult<()> {
    TransactionId::from_str(txid).map(|_| ()).map_err(|_| AppError::bad_request("invalid request transaction ID"))
}

fn next_chain_anchor(added: &[Hash], sink: Hash) -> Hash {
    added.last().copied().unwrap_or(sink)
}

fn parse_loopback(value: &str, name: &str) -> WebResult<SocketAddr> {
    let address = value.parse::<SocketAddr>().map_err(|_| AppError::bad_request(format!("{name} must be an IP socket address")))?;
    if !address.ip().is_loopback() {
        return Err(AppError::bad_request(format!("{name} must use a loopback IP")));
    }
    Ok(address)
}

fn repair_journal_tail(path: &Path) -> WebResult<()> {
    if !path.exists() {
        return Ok(());
    }
    let bytes = std::fs::read(path)?;
    let mut offset = 0usize;
    let mut valid_end = 0usize;
    for segment in bytes.split_inclusive(|byte| *byte == b'\n') {
        let end = offset + segment.len();
        let line = std::str::from_utf8(segment).map_err(|_| AppError::internal("journal is not UTF-8"))?.trim();
        if line.is_empty() || serde_json::from_str::<JournalLine>(line).is_ok() {
            valid_end = end;
        } else if end == bytes.len() && !bytes.ends_with(b"\n") {
            OpenOptions::new().write(true).open(path)?.set_len(valid_end as u64)?;
            return Ok(());
        } else {
            return Err(AppError::internal("journal contains an invalid interior line"));
        }
        offset = end;
    }
    if !bytes.is_empty() && valid_end == bytes.len() && !bytes.ends_with(b"\n") {
        OpenOptions::new().append(true).open(path)?.write_all(b"\n")?;
    }
    Ok(())
}

fn replay_journal(path: &Path) -> WebResult<(HashMap<String, RequestRecord>, Option<Hash>, HashMap<String, RpcTransaction>)> {
    if !path.exists() {
        return Ok((HashMap::new(), None, HashMap::new()));
    }
    let lines = BufReader::new(File::open(path)?).lines().collect::<Result<Vec<_>, _>>()?;
    let mut records = HashMap::new();
    let mut anchor = None;
    let mut prepared = HashMap::new();
    for (index, line) in lines.iter().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let entry = serde_json::from_str::<JournalLine>(line)
            .map_err(|error| AppError::internal(format!("journal line {} is invalid: {error}", index + 1)))?;
        let record = match entry {
            JournalLine::Prepared(entry) => {
                prepared.insert(entry.request.request_txid.clone(), entry.transaction);
                entry.request
            }
            JournalLine::Record(record) => record,
        };
        if anchor.is_none() {
            anchor = Hash::from_str(&record.pre_submit_sink).ok();
        }
        if matches!(record.status.as_str(), "response_confirmed" | "image_available" | "refunded") {
            prepared.remove(&record.request_txid);
        }
        records.insert(record.request_txid.clone(), record);
    }
    Ok((records, anchor, prepared))
}

async fn security_headers(request: Request, next: Next) -> Response {
    let mut response = next.run(request).await;
    let headers = response.headers_mut();
    headers.insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    headers.insert(header::REFERRER_POLICY, HeaderValue::from_static("no-referrer"));
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(
            "default-src 'self'; connect-src 'self'; img-src 'self' blob:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'",
        ),
    );
    response
}

async fn shutdown() {
    let _ = tokio::signal::ctrl_c().await;
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

#[derive(Debug)]
struct AppError {
    status: StatusCode,
    message: String,
}

impl AppError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self { status: StatusCode::BAD_REQUEST, message: message.into() }
    }

    fn not_found(message: impl Into<String>) -> Self {
        Self { status: StatusCode::NOT_FOUND, message: message.into() }
    }

    fn bad_gateway(message: impl Into<String>) -> Self {
        Self { status: StatusCode::BAD_GATEWAY, message: message.into() }
    }

    fn unavailable(message: impl Into<String>) -> Self {
        Self { status: StatusCode::SERVICE_UNAVAILABLE, message: message.into() }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self { status: StatusCode::INTERNAL_SERVER_ERROR, message: message.into() }
    }

    fn from_display(error: impl std::fmt::Display) -> Self {
        Self::internal(error.to_string())
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        (self.status, Json(serde_json::json!({ "error": self.message }))).into_response()
    }
}

impl From<std::io::Error> for AppError {
    fn from(error: std::io::Error) -> Self {
        Self::internal(error.to_string())
    }
}

impl From<serde_json::Error> for AppError {
    fn from(error: serde_json::Error) -> Self {
        Self::internal(error.to_string())
    }
}

impl From<AppError> for Box<dyn std::error::Error + Send + Sync> {
    fn from(error: AppError) -> Self {
        std::io::Error::other(error.message).into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> RequestRecord {
        RequestRecord {
            request_txid: TransactionId::from_bytes([1; 32]).to_string(),
            prompt: "test".into(),
            quality_steps: default_quality_steps(),
            derived_seed: 1,
            reward_sompi: 50_000_000,
            priority_fee_sompi: 30_000_000,
            pre_submit_sink: Hash::from_bytes([2; 32]).to_string(),
            status: "request_pending".into(),
            claim_txid: None,
            claimant: None,
            response_txid: None,
            cid: None,
            response_length: None,
            terminal_daa_score: None,
            canonical: false,
            ever_canonical: false,
            error: None,
            updated_at: 1,
        }
    }

    #[test]
    fn only_loopback_addresses_are_allowed() {
        assert!(parse_loopback("127.0.0.1:8080", "listen").is_ok());
        assert!(parse_loopback("[::1]:8080", "listen").is_ok());
        assert!(parse_loopback("0.0.0.0:8080", "listen").is_err());
        assert!(parse_loopback("192.168.1.2:8080", "listen").is_err());
    }

    #[test]
    fn request_bounds_are_enforced() {
        assert!(validate_submission(&SubmitBody { prompt: "image".into(), count: 2, quality_steps: 20 }).is_ok());
        assert!(validate_submission(&SubmitBody { prompt: "x".repeat(MAX_SD_PROMPT_BYTES), count: 1, quality_steps: 12 }).is_ok());
        assert!(validate_submission(&SubmitBody { prompt: " ".into(), count: 1, quality_steps: 20 }).is_err());
        assert!(
            validate_submission(&SubmitBody { prompt: "x".repeat(MAX_SD_PROMPT_BYTES + 1), count: 1, quality_steps: 20 }).is_err()
        );
        assert!(validate_submission(&SubmitBody { prompt: "image".into(), count: 5, quality_steps: 20 }).is_err());
        assert!(validate_submission(&SubmitBody { prompt: "image".into(), count: 1, quality_steps: 8 }).is_err());
    }

    #[test]
    fn canonical_cursor_advances_only_to_the_last_returned_block() {
        let first = Hash::from_bytes([1; 32]);
        let last = Hash::from_bytes([2; 32]);
        let start = Hash::from_bytes([3; 32]);
        assert_eq!(next_chain_anchor(&[first, last], start), last);
        assert_eq!(next_chain_anchor(&[], start), start);
    }

    #[test]
    fn seed_serialization_preserves_u64_precision_and_reads_old_journals() {
        let mut record = record();
        record.derived_seed = 10_077_695_285_938_157_777;
        let json = serde_json::to_string(&record).unwrap();
        assert!(json.contains("\"derived_seed\":\"10077695285938157777\""));
        assert_eq!(serde_json::from_str::<RequestRecord>(&json).unwrap().derived_seed, record.derived_seed);

        let old_journal = json.replace("\"10077695285938157777\"", "10077695285938157777");
        assert_eq!(serde_json::from_str::<RequestRecord>(&old_journal).unwrap().derived_seed, record.derived_seed);
    }

    #[test]
    fn old_journals_preserve_unknown_quality() {
        let mut value = serde_json::to_value(record()).unwrap();
        value.as_object_mut().unwrap().remove("quality_steps");
        assert_eq!(serde_json::from_value::<RequestRecord>(value).unwrap().quality_steps, 0);
    }

    #[test]
    fn reducer_reverts_competing_claims_and_accepts_only_current_lease_response() {
        let mut record = record();
        let request = record.request_txid.clone();
        let claim_a = TransactionId::from_bytes([3; 32]).to_string();
        let claim_b = TransactionId::from_bytes([4; 32]).to_string();
        let response = TransactionId::from_bytes([5; 32]).to_string();
        let mut tracker = ChainTracker { virtual_daa_score: 50, blocks: vec![] };
        tracker.add(BlockEvents {
            hash: "request-block".into(),
            events: vec![ChainEvent::Request { txid: request.clone(), daa_score: 10 }],
        });
        tracker.add(BlockEvents {
            hash: "claim-a".into(),
            events: vec![ChainEvent::Lease {
                txid: claim_a.clone(),
                request_txid: request.clone(),
                claimant: "a".into(),
                terminal_daa_score: 1_010,
                inputs: vec![Outpoint { txid: request.clone(), index: 1 }],
            }],
        });
        tracker.add(BlockEvents {
            hash: "claim-b".into(),
            events: vec![ChainEvent::Lease {
                txid: claim_b,
                request_txid: request.clone(),
                claimant: "b".into(),
                terminal_daa_score: 1_010,
                inputs: vec![Outpoint { txid: request.clone(), index: 1 }],
            }],
        });
        tracker.add(BlockEvents {
            hash: "response".into(),
            events: vec![ChainEvent::Response {
                txid: response.clone(),
                request_txid: request,
                cid: "QmTest".into(),
                response_length: PPM_LENGTH as u32,
                inputs: vec![Outpoint { txid: claim_a.clone(), index: 0 }],
            }],
        });
        tracker.reduce(&mut record);
        assert_eq!(record.claim_txid.as_deref(), Some(claim_a.as_str()));
        assert_eq!(record.response_txid.as_deref(), Some(response.as_str()));
        tracker.remove("claim-a");
        tracker.reduce(&mut record);
        assert_eq!(record.status, "lease_active");
        assert_eq!(record.claimant.as_deref(), Some("b"));
        assert!(record.response_txid.is_none());
    }

    #[test]
    fn journal_replays_last_snapshot_and_ignores_truncated_tail() {
        let path = std::env::temp_dir().join(format!("keryx-image-web-{}.ndjson", std::process::id()));
        let first = record();
        let mut second = first.clone();
        second.status = "lease_active".into();
        let data =
            format!("{}\n{}\n{{\"request_txid\"", serde_json::to_string(&first).unwrap(), serde_json::to_string(&second).unwrap());
        std::fs::write(&path, data).unwrap();
        repair_journal_tail(&path).unwrap();
        let (replayed, _, _) = replay_journal(&path).unwrap();
        assert_eq!(replayed[&first.request_txid].status, "lease_active");
        let mut journal = OpenOptions::new().append(true).open(&path).unwrap();
        serde_json::to_writer(&mut journal, &first).unwrap();
        journal.write_all(b"\n").unwrap();
        drop(journal);
        let (replayed, _, _) = replay_journal(&path).unwrap();
        assert_eq!(replayed[&first.request_txid].status, "request_pending");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn journal_rejects_newline_terminated_corruption() {
        let path = std::env::temp_dir().join(format!("keryx-image-web-corrupt-{}.ndjson", std::process::id()));
        std::fs::write(&path, b"{not-json}\n").unwrap();
        assert!(repair_journal_tail(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn journal_recovers_prepared_transaction_until_response_is_terminal() {
        let path = std::env::temp_dir().join(format!("keryx-image-web-prepared-{}.ndjson", std::process::id()));
        let request = record();
        let transaction = keryx_consensus_core::tx::Transaction::new(
            0,
            vec![],
            vec![],
            0,
            keryx_consensus_core::subnets::SUBNETWORK_ID_NATIVE,
            0,
            vec![],
        );
        let rpc_transaction: RpcTransaction = (&transaction).into();
        let (journal, _, _, _) = Journal::open(path.clone()).unwrap();
        journal.append_prepared(&request, &rpc_transaction).unwrap();
        drop(journal);

        let (_, _, prepared) = replay_journal(&path).unwrap();
        assert!(prepared.contains_key(&request.request_txid));

        let (journal, _, _, _) = Journal::open(path.clone()).unwrap();
        let mut completed = request.clone();
        completed.status = "response_confirmed".into();
        journal.append(&completed).unwrap();
        drop(journal);

        let (_, _, prepared) = replay_journal(&path).unwrap();
        assert!(!prepared.contains_key(&request.request_txid));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn chain_poll_merge_preserves_requests_submitted_during_poll() {
        let existing = record();
        let mut submitted = existing.clone();
        submitted.request_txid = TransactionId::from_bytes([9; 32]).to_string();
        let mut live =
            HashMap::from([(existing.request_txid.clone(), existing.clone()), (submitted.request_txid.clone(), submitted.clone())]);
        let mut updated = existing.clone();
        updated.status = "request_confirmed".into();

        merge_request_snapshots(&mut live, HashMap::from([(updated.request_txid.clone(), updated)]));

        assert_eq!(live[&existing.request_txid].status, "request_confirmed");
        assert_eq!(live[&submitted.request_txid], submitted);
    }

    #[test]
    fn ppm_validation_binds_length_and_header() {
        let mut ppm = PPM_HEADER.to_vec();
        ppm.resize(PPM_LENGTH, 7);
        assert!(validate_ppm(&ppm, PPM_LENGTH as u32).is_ok());
        assert!(validate_ppm(&ppm, (PPM_LENGTH - 1) as u32).is_err());
        ppm[0] = b'X';
        assert!(validate_ppm(&ppm, PPM_LENGTH as u32).is_err());
    }
}
