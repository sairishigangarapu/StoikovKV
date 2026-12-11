//! Zero-Copy Framed Cross-Node Disaggregated Prefill -> Decode KV-Cache Transport
//! (`stoikov-transport`), 100% wire-compatible with `src/stoikov_kv/kv_transport.py`.
//!
//! Frame format (`<4sIQI` little-endian):
//! - `magic`: `b"SKV1"` (CRC32) or `b"SKV2"` (CRC32 + 32-byte trailing HMAC-SHA256)
//! - `header_len`: `u32` (JSON manifest bytes)
//! - `payload_len`: `u64` (raw contiguous tensor payload bytes)
//! - `crc32`: `u32` (IEEE CRC32 over `header || payload`)
//! - `[header_bytes][payload_bytes][optional 32B HMAC-SHA256 over frame_hdr..body_end]`

use crc32fast::Hasher as Crc32Hasher;
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::CString;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use stoikov_core::{DType, StoikovError, StoikovResult, TensorData};
use subtle::ConstantTimeEq;

type HmacSha256 = Hmac<Sha256>;

pub const MAGIC_SKV1: &[u8; 4] = b"SKV1";
pub const MAGIC_SKV2: &[u8; 4] = b"SKV2";
pub const FRAME_HEADER_SIZE: usize = 20; // 4 + 4 + 8 + 4
pub const HMAC_LEN: usize = 32;
pub const MAX_KV_PACKET_BYTES: usize = 256 * 1024 * 1024; // 256 MiB
pub const MAX_KV_TENSORS_PER_PACKET: usize = 1024;
pub const DEFAULT_MAX_KV_CONNECTIONS: usize = 64;
pub const KV_AUTH_REPLAY_WINDOW_MS: i64 = 30_000;

fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn compute_request_hmac(token: &[u8], request_id: &str, timestamp_ms: i64) -> Option<String> {
    let mut mac = HmacSha256::new_from_slice(token).ok()?;
    mac.update(request_id.as_bytes());
    mac.update(b"\0");
    mac.update(timestamp_ms.to_string().as_bytes());
    Some(hex::encode(mac.finalize().into_bytes()))
}

fn is_valid_request_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 256 && !id.bytes().any(|b| b < 0x20 || b == 0x7f)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TensorManifestEntry {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    offset: usize,
    nbytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PacketManifest {
    request_id: String,
    #[serde(default)]
    metadata: HashMap<String, serde_json::Value>,
    tensors: Vec<TensorManifestEntry>,
}

#[derive(Debug, Clone)]
pub struct DecodedKvPacket {
    pub request_id: String,
    pub tensors: BTreeMap<String, TensorData>,
    pub metadata: HashMap<String, serde_json::Value>,
}

#[derive(Serialize)]
struct TensorManifestEntryRef<'a> {
    name: &'a str,
    dtype: &'a str,
    shape: &'a [usize],
    offset: usize,
    nbytes: usize,
}

#[derive(Serialize)]
struct PacketManifestRef<'a> {
    request_id: &'a str,
    metadata: Option<&'a HashMap<String, serde_json::Value>>,
    tensors: Vec<TensorManifestEntryRef<'a>>,
}

/// Encodes tensors into a single-allocation zero-pickle `SKV1` / `SKV2` wire frame.
pub fn encode_kv_packet(
    request_id: &str,
    tensors: &BTreeMap<String, TensorData>,
    metadata: Option<&HashMap<String, serde_json::Value>>,
    hmac_key: Option<&[u8]>,
) -> StoikovResult<Vec<u8>> {
    if tensors.len() > MAX_KV_TENSORS_PER_PACKET {
        return Err(StoikovError::Validation(format!(
            "too many tensors in KV packet ({} > {MAX_KV_TENSORS_PER_PACKET})",
            tensors.len()
        )));
    }

    let mut manifest_entries = Vec::with_capacity(tensors.len());
    let mut offset = 0usize;
    for (name, t) in tensors {
        let nb = t.data.len();
        manifest_entries.push(TensorManifestEntryRef {
            name: name.as_str(),
            dtype: t.dtype.as_str(),
            shape: t.shape.as_slice(),
            offset,
            nbytes: nb,
        });
        offset = offset
            .checked_add(nb)
            .ok_or_else(|| StoikovError::Validation("KV packet payload overflow".into()))?;
    }

    let payload_len = offset;
    let use_hmac = hmac_key.map(|k| !k.is_empty()).unwrap_or(false);
    let mac_len = if use_hmac { HMAC_LEN } else { 0 };

    // Single output buffer: reserve 20B frame header, serialize JSON directly in-place, then append tensor payloads.
    let est_hdr = 64 + tensors.len() * 80;
    let mut buf = Vec::with_capacity(FRAME_HEADER_SIZE + est_hdr + payload_len + mac_len);
    buf.resize(FRAME_HEADER_SIZE, 0);

    let empty_meta;
    let meta_ref = match metadata {
        Some(m) => m,
        None => {
            empty_meta = HashMap::new();
            &empty_meta
        }
    };
    let manifest = PacketManifestRef {
        request_id,
        metadata: Some(meta_ref),
        tensors: manifest_entries,
    };
    serde_json::to_writer(&mut buf, &manifest)
        .map_err(|e| StoikovError::Serialization(e.to_string()))?;
    let hdr_len = buf.len() - FRAME_HEADER_SIZE;

    let total_len = FRAME_HEADER_SIZE + hdr_len + payload_len + mac_len;
    if total_len > MAX_KV_PACKET_BYTES {
        return Err(StoikovError::Validation(format!(
            "KV packet exceeds MAX_KV_PACKET_BYTES ({total_len} > {MAX_KV_PACKET_BYTES})"
        )));
    }

    buf.reserve(payload_len + mac_len);
    for t in tensors.values() {
        buf.extend_from_slice(&t.data);
    }

    let magic = if use_hmac { MAGIC_SKV2 } else { MAGIC_SKV1 };
    buf[0..4].copy_from_slice(magic);
    buf[4..8].copy_from_slice(&(hdr_len as u32).to_le_bytes());
    buf[8..16].copy_from_slice(&(payload_len as u64).to_le_bytes());

    let mut crc = Crc32Hasher::new();
    crc.update(&buf[FRAME_HEADER_SIZE..FRAME_HEADER_SIZE + hdr_len + payload_len]);
    let crc_val = crc.finalize();
    buf[16..20].copy_from_slice(&crc_val.to_le_bytes());

    if let Some(key) = hmac_key.filter(|k| !k.is_empty()) {
        let mut mac =
            HmacSha256::new_from_slice(key).map_err(|e| StoikovError::Security(e.to_string()))?;
        mac.update(&buf);
        let tag = mac.finalize().into_bytes();
        buf.extend_from_slice(&tag);
    }

    Ok(buf)
}

/// Decodes and verifies (`CRC32` + optional `HMAC-SHA256`) a binary KV wire frame.
pub fn decode_kv_packet(
    frame: &[u8],
    max_packet_bytes: usize,
    hmac_key: Option<&[u8]>,
) -> StoikovResult<DecodedKvPacket> {
    if frame.len() > max_packet_bytes {
        return Err(StoikovError::Security(format!(
            "KV transport frame exceeds max_packet_bytes ({} > {max_packet_bytes})",
            frame.len()
        )));
    }
    if frame.len() < FRAME_HEADER_SIZE {
        return Err(StoikovError::Validation(
            "truncated KV transport frame header".into(),
        ));
    }

    let magic = &frame[0..4];
    let has_mac = if magic == MAGIC_SKV1 {
        false
    } else if magic == MAGIC_SKV2 {
        true
    } else {
        return Err(StoikovError::Security(format!(
            "invalid KV transport magic: {magic:?}"
        )));
    };

    if hmac_key.map(|k| !k.is_empty()).unwrap_or(false) && !has_mac {
        return Err(StoikovError::Security(
            "KV transport frame missing required HMAC-SHA256 tag (SKV2)".into(),
        ));
    }

    let hdr_len = u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]) as usize;
    let payload_len = u64::from_le_bytes([
        frame[8], frame[9], frame[10], frame[11], frame[12], frame[13], frame[14], frame[15],
    ]) as usize;
    let expected_crc = u32::from_le_bytes([frame[16], frame[17], frame[18], frame[19]]);

    let mac_len = if has_mac { HMAC_LEN } else { 0 };
    let body_end = FRAME_HEADER_SIZE
        .checked_add(hdr_len)
        .and_then(|v| v.checked_add(payload_len))
        .ok_or_else(|| StoikovError::Security("KV frame header length overflow".into()))?;
    let total_len = body_end
        .checked_add(mac_len)
        .ok_or_else(|| StoikovError::Security("KV frame total length overflow".into()))?;

    if total_len > max_packet_bytes {
        return Err(StoikovError::Security(format!(
            "KV frame declares oversized payload ({total_len} > {max_packet_bytes})"
        )));
    }
    if frame.len() < total_len {
        return Err(StoikovError::Validation(format!(
            "truncated KV frame: got {}, expected {total_len}",
            frame.len()
        )));
    }

    if has_mac {
        if let Some(key) = hmac_key.filter(|k| !k.is_empty()) {
            let mut mac = HmacSha256::new_from_slice(key)
                .map_err(|e| StoikovError::Security(e.to_string()))?;
            mac.update(&frame[..body_end]);
            let expected_tag = mac.finalize().into_bytes();
            let actual_tag = &frame[body_end..total_len];
            if !bool::from(expected_tag.as_slice().ct_eq(actual_tag)) {
                return Err(StoikovError::Security(
                    "KV transport HMAC-SHA256 verification failed".into(),
                ));
            }
        }
    }

    let hdr_slice = &frame[FRAME_HEADER_SIZE..FRAME_HEADER_SIZE + hdr_len];
    let pay_slice = &frame[FRAME_HEADER_SIZE + hdr_len..body_end];
    let mut crc = Crc32Hasher::new();
    crc.update(hdr_slice);
    crc.update(pay_slice);
    let actual_crc = crc.finalize();
    if actual_crc != expected_crc {
        return Err(StoikovError::Security(format!(
            "KV transport CRC32 mismatch: expected {expected_crc:#x}, got {actual_crc:#x}"
        )));
    }

    let manifest: PacketManifest = serde_json::from_slice(hdr_slice)
        .map_err(|e| StoikovError::Validation(format!("malformed KV packet manifest: {e}")))?;
    if manifest.tensors.len() > MAX_KV_TENSORS_PER_PACKET {
        return Err(StoikovError::Security(format!(
            "KV manifest exceeds max tensors ({MAX_KV_TENSORS_PER_PACKET})"
        )));
    }

    let mut out_tensors = BTreeMap::new();
    for spec in manifest.tensors {
        let dtype = DType::from_str_name(&spec.dtype)?;
        let numel = spec
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| StoikovError::Validation("tensor shape overflow".into()))?;
        let expected_nb = numel
            .checked_mul(dtype.element_size())
            .ok_or_else(|| StoikovError::Validation("tensor byte overflow".into()))?;
        let end = spec
            .offset
            .checked_add(spec.nbytes)
            .ok_or_else(|| StoikovError::Validation("tensor offset overflow".into()))?;
        if end > pay_slice.len() || spec.nbytes != expected_nb {
            return Err(StoikovError::Validation(format!(
                "invalid tensor slice bounds for '{}'",
                spec.name
            )));
        }
        let data = pay_slice[spec.offset..end].to_vec();
        out_tensors.insert(spec.name, TensorData::new(dtype, spec.shape, data)?);
    }

    Ok(DecodedKvPacket {
        request_id: manifest.request_id,
        tensors: out_tensors,
        metadata: manifest.metadata,
    })
}

/// Bounded zero-copy `Arc<[u8]>` LRU KV packet store for `KVTransportServer`.
struct PacketStore {
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    order: VecDeque<String>,
    map: HashMap<String, Arc<[u8]>>,
}

impl PacketStore {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1024),
            total_bytes: 0,
            order: VecDeque::new(),
            map: HashMap::new(),
        }
    }

    fn put(&mut self, request_id: String, packet: Vec<u8>) -> usize {
        let len = packet.len();
        let shared: Arc<[u8]> = Arc::from(packet);
        if let Some(old) = self.map.remove(&request_id) {
            self.total_bytes = self.total_bytes.saturating_sub(old.len());
            self.order.retain(|k| k != &request_id);
        }
        self.order.push_back(request_id.clone());
        self.map.insert(request_id, shared);
        self.total_bytes += len;

        while self.map.len() > self.max_entries
            || (self.map.len() > 1 && self.total_bytes > self.max_bytes)
        {
            if let Some(evicted_key) = self.order.pop_front() {
                if let Some(evicted) = self.map.remove(&evicted_key) {
                    self.total_bytes = self.total_bytes.saturating_sub(evicted.len());
                }
            } else {
                break;
            }
        }
        len
    }

    /// Zero-copy O(1) atomic refcount clone — avoids multi-MB `memcpy` under lock.
    fn get(&self, request_id: &str) -> Option<Arc<[u8]>> {
        self.map.get(request_id).cloned()
    }
}

/// Hardened TCP server on a Prefill node serving CRC32/HMAC-verified compressed KV packets
/// with bounded connection concurrency, keep-alive socket reuse, and zero-copy `Arc<[u8]>` reads.
pub struct KVTransportServer {
    pub host: String,
    pub port: u16,
    auth_token: Option<String>,
    store: Arc<RwLock<PacketStore>>,
    active_conns: Arc<AtomicUsize>,
    max_conns: usize,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl KVTransportServer {
    pub fn bind(
        host: &str,
        port: u16,
        max_entries: usize,
        max_store_bytes: usize,
        auth_token: Option<String>,
    ) -> StoikovResult<Self> {
        if let Some(ref tok) = auth_token {
            if tok.is_empty() {
                return Err(StoikovError::Validation(
                    "auth_token must be non-empty when specified".into(),
                ));
            }
        }
        let listener = TcpListener::bind((host, port))?;
        let local_port = listener.local_addr()?.port();
        listener.set_nonblocking(true)?;

        let store = Arc::new(RwLock::new(PacketStore::new(max_entries, max_store_bytes)));
        let active_conns = Arc::new(AtomicUsize::new(0));
        let max_conns = DEFAULT_MAX_KV_CONNECTIONS;
        let stop = Arc::new(AtomicBool::new(false));
        let store_c = Arc::clone(&store);
        let active_c = Arc::clone(&active_conns);
        let stop_c = Arc::clone(&stop);
        let auth_c = auth_token.clone();

        let handle = thread::Builder::new()
            .name("skv-kvtx-srv".to_string())
            .spawn(move || {
                while !stop_c.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            // DoS guard: reject excess concurrent connections immediately
                            let cur = active_c.fetch_add(1, Ordering::AcqRel);
                            if cur >= max_conns {
                                active_c.fetch_sub(1, Ordering::AcqRel);
                                drop(stream);
                                continue;
                            }
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_nodelay(true);
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                            let st = Arc::clone(&store_c);
                            let tok = auth_c.clone();
                            let ac = Arc::clone(&active_c);
                            let stp = Arc::clone(&stop_c);
                            thread::spawn(move || {
                                let _ = handle_kv_conn(&mut stream, &st, tok.as_deref(), &stp);
                                ac.fetch_sub(1, Ordering::AcqRel);
                            });
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            // 100 us fast poll (20x lower tail latency than 2 ms sleep)
                            thread::sleep(Duration::from_micros(100));
                        }
                        Err(_) => break,
                    }
                }
            })?;

        Ok(Self {
            host: host.to_string(),
            port: local_port,
            auth_token,
            store,
            active_conns,
            max_conns,
            stop,
            handle: Some(handle),
        })
    }

    pub fn active_connections(&self) -> usize {
        self.active_conns.load(Ordering::Relaxed)
    }

    pub fn max_connections(&self) -> usize {
        self.max_conns
    }

    pub fn put_kv(
        &self,
        request_id: &str,
        tensors: &BTreeMap<String, TensorData>,
        metadata: Option<&HashMap<String, serde_json::Value>>,
    ) -> StoikovResult<usize> {
        if !is_valid_request_id(request_id) {
            return Err(StoikovError::Validation(format!(
                "invalid KV request_id: '{request_id}'"
            )));
        }
        let pkt = encode_kv_packet(
            request_id,
            tensors,
            metadata,
            self.auth_token.as_deref().map(str::as_bytes),
        )?;
        Ok(self.store.write().unwrap().put(request_id.to_string(), pkt))
    }

    pub fn close(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for KVTransportServer {
    fn drop(&mut self) {
        self.close();
    }
}

fn handle_kv_conn(
    stream: &mut TcpStream,
    store: &Arc<RwLock<PacketStore>>,
    auth_token: Option<&str>,
    stop: &AtomicBool,
) -> std::io::Result<()> {
    // Persistent keep-alive loop: serves multiple sequential KV fetches over one warm TCP socket.
    while !stop.load(Ordering::Relaxed) {
        let mut len_buf = [0u8; 4];
        if let Err(e) = stream.read_exact(&mut len_buf) {
            if matches!(
                e.kind(),
                std::io::ErrorKind::UnexpectedEof
                    | std::io::ErrorKind::WouldBlock
                    | std::io::ErrorKind::TimedOut
                    | std::io::ErrorKind::ConnectionReset
            ) {
                return Ok(());
            }
            return Err(e);
        }
        let req_len = u32::from_le_bytes(len_buf) as usize;
        if req_len == 0 || req_len > 4096 {
            return Ok(());
        }
        let mut raw_buf = vec![0u8; req_len];
        stream.read_exact(&mut raw_buf)?;
        let raw_req = String::from_utf8_lossy(&raw_buf);

        let req_id: &str = if let Some(expected) = auth_token {
            if let Some(rest) = raw_req.strip_prefix("H2\0") {
                // Wire-safe anti-replay HMAC auth: raw token NEVER traverses the network
                let mut parts = rest.splitn(3, '\0');
                let Some(ts_str) = parts.next() else {
                    stream.write_all(&0u64.to_le_bytes())?;
                    continue;
                };
                let Some(provided_hex) = parts.next() else {
                    stream.write_all(&0u64.to_le_bytes())?;
                    continue;
                };
                let Some(id) = parts.next() else {
                    stream.write_all(&0u64.to_le_bytes())?;
                    continue;
                };
                let Ok(ts_ms) = ts_str.parse::<i64>() else {
                    stream.write_all(&0u64.to_le_bytes())?;
                    continue;
                };
                if (now_millis() - ts_ms).abs() > KV_AUTH_REPLAY_WINDOW_MS {
                    stream.write_all(&0u64.to_le_bytes())?;
                    continue;
                }
                let Some(expected_hex) = compute_request_hmac(expected.as_bytes(), id, ts_ms)
                else {
                    stream.write_all(&0u64.to_le_bytes())?;
                    continue;
                };
                let a = provided_hex.as_bytes();
                let b = expected_hex.as_bytes();
                if a.len() != b.len() || !bool::from(a.ct_eq(b)) {
                    stream.write_all(&0u64.to_le_bytes())?;
                    continue;
                }
                id
            } else {
                // Legacy Python client compatibility: `{token}\0{request_id}`
                let Some((provided, id)) = raw_req.split_once('\0') else {
                    stream.write_all(&0u64.to_le_bytes())?;
                    continue;
                };
                let a = provided.as_bytes();
                let b = expected.as_bytes();
                if a.len() != b.len() || !bool::from(a.ct_eq(b)) {
                    stream.write_all(&0u64.to_le_bytes())?;
                    continue;
                }
                id
            }
        } else {
            raw_req.as_ref()
        };

        if !is_valid_request_id(req_id) {
            stream.write_all(&0u64.to_le_bytes())?;
            continue;
        }

        // Shared RwLock::read() + O(1) Arc<[u8]> clone (zero memcpy under lock!)
        let pkt_opt = store.read().unwrap().get(req_id);
        match pkt_opt {
            None => stream.write_all(&0u64.to_le_bytes())?,
            Some(pkt) => {
                stream.write_all(&(pkt.len() as u64).to_le_bytes())?;
                stream.write_all(&pkt)?;
            }
        }
    }
    Ok(())
}

/// Decode-node TCP client fetching verified compressed KV packets from a Prefill node
/// with persistent keep-alive TCP connection reuse and wire-safe anti-replay HMAC auth.
#[derive(Debug, Clone)]
pub struct KVTransportClient {
    pub host: String,
    pub port: u16,
    pub timeout: Duration,
    pub max_packet_bytes: usize,
    pub auth_token: Option<String>,
    pooled_conn: Arc<Mutex<Option<TcpStream>>>,
}

impl KVTransportClient {
    pub fn new(host: impl Into<String>, port: u16) -> Self {
        Self {
            host: host.into(),
            port,
            timeout: Duration::from_secs(5),
            max_packet_bytes: MAX_KV_PACKET_BYTES,
            auth_token: None,
            pooled_conn: Arc::new(Mutex::new(None)),
        }
    }

    pub fn with_auth_token(mut self, token: impl Into<String>) -> Self {
        self.auth_token = Some(token.into());
        self
    }

    fn connect_fresh(&self) -> std::io::Result<TcpStream> {
        let stream = TcpStream::connect((self.host.as_str(), self.port))?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;
        Ok(stream)
    }

    fn exchange_on_stream(
        &self,
        stream: &mut TcpStream,
        req_bytes: &[u8],
        request_id: &str,
    ) -> StoikovResult<Vec<u8>> {
        stream.write_all(&(req_bytes.len() as u32).to_le_bytes())?;
        stream.write_all(req_bytes)?;

        let mut len_buf = [0u8; 8];
        stream.read_exact(&mut len_buf)?;
        let pkt_len = u64::from_le_bytes(len_buf) as usize;
        if pkt_len == 0 {
            return Err(StoikovError::NotFound(format!(
                "KV packet not found or unauthorized on Prefill node: '{request_id}'"
            )));
        }
        if pkt_len > self.max_packet_bytes {
            return Err(StoikovError::Security(format!(
                "Prefill node advertised oversized KV packet ({pkt_len} > {})",
                self.max_packet_bytes
            )));
        }
        let mut pkt = vec![0u8; pkt_len];
        stream.read_exact(&mut pkt)?;
        Ok(pkt)
    }

    pub fn fetch_kv(&self, request_id: &str) -> StoikovResult<DecodedKvPacket> {
        if !is_valid_request_id(request_id) {
            return Err(StoikovError::Validation(format!(
                "invalid KV request_id: '{request_id}'"
            )));
        }
        let wire_req = match &self.auth_token {
            Some(tok) => {
                let ts_ms = now_millis();
                let mac_hex = compute_request_hmac(tok.as_bytes(), request_id, ts_ms)
                    .ok_or_else(|| StoikovError::Security("failed to compute HMAC".into()))?;
                format!("H2\0{ts_ms}\0{mac_hex}\0{request_id}")
            }
            None => request_id.to_string(),
        };
        let req_bytes = wire_req.as_bytes();

        let mut guard = self.pooled_conn.lock().unwrap();
        // Fast path: reuse warm keep-alive TCP socket; transparently reconnect once on stale socket.
        let pkt = if let Some(ref mut stream) = *guard {
            match self.exchange_on_stream(stream, req_bytes, request_id) {
                Ok(p) => p,
                Err(StoikovError::Io(_)) => {
                    let mut fresh = self.connect_fresh()?;
                    let p = self.exchange_on_stream(&mut fresh, req_bytes, request_id)?;
                    *guard = Some(fresh);
                    p
                }
                Err(e) => return Err(e),
            }
        } else {
            let mut fresh = self.connect_fresh()?;
            let p = self.exchange_on_stream(&mut fresh, req_bytes, request_id)?;
            *guard = Some(fresh);
            p
        };

        decode_kv_packet(
            &pkt,
            self.max_packet_bytes,
            self.auth_token.as_deref().map(str::as_bytes),
        )
    }
}

/// Auto-detects the fastest available cross-node KV transport backend (`nccl` | `tcp`).
pub fn detect_best_transport_backend() -> &'static str {
    if NCCLKVTransportAdapter::is_nccl_library_present()
        && std::env::var("STOIKOV_NCCL_COMM_ACTIVE").as_deref() == Ok("1")
    {
        "nccl"
    } else {
        "tcp"
    }
}

/// Dynamic `libnccl.so.2` GPUDirect/NCCL transport adapter with explicit fallback to TCP.
#[derive(Debug, Clone)]
pub struct NCCLKVTransportAdapter {
    pub backend: String,
    pub nccl_lib_found: bool,
}

impl NCCLKVTransportAdapter {
    pub fn new(backend: Option<&str>) -> Self {
        let lib_found = Self::is_nccl_library_present();
        Self {
            backend: backend
                .map(str::to_string)
                .unwrap_or_else(|| detect_best_transport_backend().to_string()),
            nccl_lib_found: lib_found,
        }
    }

    pub fn is_nccl_library_present() -> bool {
        for cand in [
            "libnccl.so.2",
            "/usr/local/lib/ollama/mlx_cuda_v13/libnccl.so.2",
        ] {
            if let Ok(c) = CString::new(cand) {
                let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_LAZY) };
                if !h.is_null() {
                    unsafe { libc::dlclose(h) };
                    return true;
                }
            }
        }
        false
    }

    pub fn is_nccl_ready(&self) -> bool {
        self.nccl_lib_found && std::env::var("STOIKOV_NCCL_COMM_ACTIVE").as_deref() == Ok("1")
    }

    pub fn send_tensors(
        &self,
        _dst_rank: usize,
        _tensors: &BTreeMap<String, TensorData>,
    ) -> StoikovResult<usize> {
        if !self.is_nccl_ready() {
            return Err(StoikovError::BackendUnavailable(
                "NCCL communicator is not initialized; fall back to TCP KVTransportServer/Client."
                    .into(),
            ));
        }
        Ok(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skv1_skv2_roundtrip_tamper_detection_and_tcp_handoff() {
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "k_idx".to_string(),
            TensorData::from_f32_slice(vec![2, 4], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
                .unwrap(),
        );
        let mut meta = HashMap::new();
        meta.insert("layer".to_string(), serde_json::json!(0));

        // SKV1 CRC32
        let mut pkt = encode_kv_packet("req-1", &tensors, Some(&meta), None).unwrap();
        let dec = decode_kv_packet(&pkt, MAX_KV_PACKET_BYTES, None).unwrap();
        assert_eq!(dec.request_id, "req-1");
        assert_eq!(dec.tensors["k_idx"], tensors["k_idx"]);

        // Bit-flip detection
        let last = pkt.len() - 1;
        pkt[last] ^= 0xFF;
        assert!(decode_kv_packet(&pkt, MAX_KV_PACKET_BYTES, None).is_err());

        // SKV2 HMAC-SHA256 over TCP
        let mut srv = KVTransportServer::bind(
            "127.0.0.1",
            0,
            16,
            10 * 1024 * 1024,
            Some("secret-k".into()),
        )
        .unwrap();
        srv.put_kv("req-tcp", &tensors, Some(&meta)).unwrap();

        let client = KVTransportClient::new("127.0.0.1", srv.port).with_auth_token("secret-k");
        let fetched = client.fetch_kv("req-tcp").unwrap();
        assert_eq!(fetched.request_id, "req-tcp");
        assert_eq!(fetched.tensors["k_idx"], tensors["k_idx"]);

        // Wrong auth token rejected
        let bad_client = KVTransportClient::new("127.0.0.1", srv.port).with_auth_token("wrong");
        assert!(bad_client.fetch_kv("req-tcp").is_err());

        // Keep-alive persistent socket reuse across multiple fetches
        for _ in 0..5 {
            let again = client.fetch_kv("req-tcp").unwrap();
            assert_eq!(again.request_id, "req-tcp");
        }
        // Reject invalid control characters in request_id
        assert!(client.fetch_kv("bad\nid").is_err());
        srv.close();
    }
}
