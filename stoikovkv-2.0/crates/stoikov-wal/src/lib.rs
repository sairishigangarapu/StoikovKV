//! Native Partitioned Append-Only WAL, Crash Recovery, Non-Blocking Event Producer,
//! Redpanda/Kafka Compatibility Adapter, and Incremental SLO Consumers (`stoikov-wal`).
//!
//! Preserves 100% behavioral & on-disk compatibility with `src/stoikov_kv/event_bus.py`:
//! - BLAKE2b 8-byte little-endian partition hashing (bit-exact with Python)
//! - Monotonic partition offsets, segment rotation & retention GC
//! - Torn-write / partial final-record detection & crash recovery
//! - Process-safe `flock` + atomic temp/fsync/rename consumer-group offset commits
//! - Explicit durability modes (`Buffered`, `Flush`, `Fsync`, `FsyncDir`)
//! - Non-blocking bounded ring-buffer producer (`emit_nowait` never stalls inference)
//! - Pluggable `EventBroker` with `RedpandaKafkaBroker` + automatic `LocalWALBroker` fallback
//! - `InferenceEconomicsConsumer` & `IncrementalWindowSLOConsumer` (O(delta) cursors + watermarks)

pub mod kafka_wire;

use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;
use fs2::FileExt;
use kafka_wire::KafkaWireClient;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use stoikov_core::{StoikovError, StoikovResult};

pub const TOPIC_REQUESTS: &str = "inference.requests";
pub const TOPIC_TELEMETRY: &str = "inference.telemetry";
pub const TOPIC_KV_STATE: &str = "inference.kv_state";
pub const TOPIC_POLICY: &str = "inference.policy";

/// Explicit WAL durability contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum DurabilityMode {
    /// Writes to OS page cache without explicit flush/sync.
    Buffered,
    /// Flushes userspace buffers to OS page cache (`BufWriter::flush`).
    #[default]
    Flush,
    /// Calls `fdatasync`/`fsync` on the partition segment after every batch append.
    Fsync,
    /// Calls `fsync` on both the partition segment and parent directory on rotation/append.
    FsyncDir,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceEvent {
    pub topic: String,
    pub engine: String,
    pub model_id: String,
    pub partition_key: String,
    pub payload: serde_json::Value,
    pub hardware: serde_json::Value,
    #[serde(default = "now_secs_f64")]
    pub timestamp: f64,
    #[serde(default)]
    pub partition: usize,
    #[serde(default = "default_neg_offset")]
    pub offset: i64,
    #[serde(default = "default_schema_version")]
    pub schema_version: String,
}

fn now_secs_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn default_neg_offset() -> i64 {
    -1
}

fn default_schema_version() -> String {
    "1.1".to_string()
}

impl InferenceEvent {
    pub fn to_json_line(&self) -> StoikovResult<String> {
        serde_json::to_string(self).map_err(|e| StoikovError::Serialization(e.to_string()))
    }

    pub fn from_json_line(line: &str) -> StoikovResult<Self> {
        serde_json::from_str(line).map_err(|e| StoikovError::Serialization(e.to_string()))
    }
}

/// Validates WAL topic names (`^[A-Za-z0-9._-]{1,64}$`, no `..`).
pub fn validate_topic_name(topic: &str) -> StoikovResult<()> {
    let t = topic.trim();
    if t.is_empty()
        || t.len() > 64
        || t.contains("..")
        || !t
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(StoikovError::Security(format!(
            "invalid WAL topic name: '{topic}'"
        )));
    }
    Ok(())
}

/// Bit-exact BLAKE2b 8-byte little-endian partition assignment matching Python `LocalWALBroker.partition_for_key`.
pub fn partition_for_key(partition_key: &str, num_partitions: usize) -> usize {
    let mut hasher = Blake2bVar::new(8).expect("valid 8-byte blake2b");
    hasher.update(partition_key.as_bytes());
    let mut digest = [0u8; 8];
    hasher
        .finalize_variable(&mut digest)
        .expect("blake2b finalize");
    let v = u64::from_le_bytes(digest);
    (v as usize) % num_partitions.max(1)
}

/// Pluggable transport-agnostic broker interface.
pub trait EventBroker: Send + Sync {
    fn append_batch(&self, events: &mut [InferenceEvent]) -> StoikovResult<usize>;
    fn consume(
        &self,
        topic: &str,
        partition: Option<usize>,
        from_offset: i64,
    ) -> StoikovResult<Vec<InferenceEvent>>;
    fn num_partitions(&self) -> usize;
    fn transport_mode(&self) -> &str;
}

type PartitionLockMap = HashMap<(String, usize), Arc<Mutex<()>>>;

struct OpenPartitionHandle {
    file: File,
    bytes_written: u64,
    path: PathBuf,
}

fn fsync_dir(dir: &Path) {
    if let Ok(df) = File::open(dir) {
        let _ = unsafe { libc::fsync(df.as_raw_fd()) };
    }
}

fn open_wal_append_secure(path: &Path) -> std::io::Result<File> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
}

/// Native partitioned append-only WAL with crash recovery, rotation, GC, persistent `O_NOFOLLOW`
/// file handles, and `flock` + parent-dir `fsync` offset commits.
pub struct LocalWALBroker {
    pub root_dir: PathBuf,
    pub num_partitions: usize,
    pub max_segment_bytes: u64,
    pub max_segments_per_partition: usize,
    pub durability: DurabilityMode,
    part_locks: Mutex<PartitionLockMap>,
    part_handles: Mutex<HashMap<(String, usize), OpenPartitionHandle>>,
    offsets: Mutex<HashMap<(String, usize), i64>>,
    meta_lock: Mutex<()>,
    consumer_offsets_path: PathBuf,
    consumer_offsets_lock_path: PathBuf,
}

impl LocalWALBroker {
    pub fn new(
        root_dir: impl AsRef<Path>,
        num_partitions: usize,
        max_segment_bytes: u64,
        max_segments_per_partition: usize,
        durability: DurabilityMode,
    ) -> StoikovResult<Self> {
        let root = root_dir.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        let _ = fs::set_permissions(&root, fs::Permissions::from_mode(0o700));
        let consumer_offsets_path = root.join("_consumer_offsets.json");
        let consumer_offsets_lock_path = root.join("_consumer_offsets.lock");
        let broker = Self {
            root_dir: root,
            num_partitions: num_partitions.max(1),
            max_segment_bytes: max_segment_bytes.max(512),
            max_segments_per_partition: max_segments_per_partition.max(1),
            durability,
            part_locks: Mutex::new(HashMap::new()),
            part_handles: Mutex::new(HashMap::new()),
            offsets: Mutex::new(HashMap::new()),
            meta_lock: Mutex::new(()),
            consumer_offsets_path,
            consumer_offsets_lock_path,
        };
        broker.scan_and_recover_existing_offsets()?;
        Ok(broker)
    }

    pub fn with_defaults(root_dir: impl AsRef<Path>) -> StoikovResult<Self> {
        Self::new(root_dir, 4, 16 * 1024 * 1024, 8, DurabilityMode::Flush)
    }

    fn topic_dir(&self, topic: &str) -> StoikovResult<PathBuf> {
        validate_topic_name(topic)?;
        let tdir = self.root_dir.join(topic.trim());
        fs::create_dir_all(&tdir)?;
        let _ = fs::set_permissions(&tdir, fs::Permissions::from_mode(0o700));
        Ok(tdir)
    }

    fn partition_path(&self, topic: &str, partition: usize) -> StoikovResult<PathBuf> {
        Ok(self
            .topic_dir(topic)?
            .join(format!("partition-{partition}.wal.jsonl")))
    }

    fn rotated_segments(&self, topic: &str, partition: usize) -> StoikovResult<Vec<PathBuf>> {
        let tdir = self.topic_dir(topic)?;
        let prefix = format!("partition-{partition}.seg-");
        let mut segs = Vec::new();
        for entry in fs::read_dir(tdir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with(&prefix) && name.ends_with(".wal.jsonl") {
                segs.push(entry.path());
            }
        }
        segs.sort();
        Ok(segs)
    }

    fn get_part_lock(&self, topic: &str, partition: usize) -> Arc<Mutex<()>> {
        let mut guard = self.part_locks.lock().unwrap();
        guard
            .entry((topic.to_string(), partition))
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }

    /// Scans all topic/partition WAL files on startup, reconstructing monotonic offsets and
    /// safely truncating torn/partial trailing lines left by a crash (`SIGKILL`).
    pub fn scan_and_recover_existing_offsets(&self) -> StoikovResult<usize> {
        let mut torn_records_repaired = 0usize;
        if !self.root_dir.exists() {
            return Ok(0);
        }
        let mut off_guard = self.offsets.lock().unwrap();

        for entry in fs::read_dir(&self.root_dir)? {
            let entry = entry?;
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let topic = entry.file_name().to_string_lossy().to_string();
            if topic.starts_with('_') {
                continue;
            }
            let mut part_files: HashMap<usize, Vec<PathBuf>> = HashMap::new();
            for fentry in fs::read_dir(&path)? {
                let fentry = fentry?;
                let fname = fentry.file_name().to_string_lossy().to_string();
                if fname.starts_with("partition-") && fname.ends_with(".wal.jsonl") {
                    if let Some(pid_str) = fname
                        .strip_prefix("partition-")
                        .and_then(|s| s.split('.').next())
                    {
                        if let Ok(pid) = pid_str.parse::<usize>() {
                            part_files.entry(pid).or_default().push(fentry.path());
                        }
                    }
                }
            }
            for (pid, mut files) in part_files {
                files.sort();
                let mut max_off = -1i64;
                let mut count = 0i64;
                for pfile in files {
                    let raw_bytes = fs::read(&pfile)?;
                    let mut valid_end_byte = 0usize;
                    let mut pos = 0usize;
                    let mut had_torn_tail = false;

                    while pos < raw_bytes.len() {
                        let nl = raw_bytes[pos..]
                            .iter()
                            .position(|&b| b == b'\n')
                            .map(|idx| pos + idx);
                        let (line_slice, next_pos) = match nl {
                            Some(end) => (&raw_bytes[pos..end], end + 1),
                            None => (&raw_bytes[pos..], raw_bytes.len()),
                        };
                        let trimmed = std::str::from_utf8(line_slice).unwrap_or("").trim();
                        if trimmed.is_empty() {
                            pos = next_pos;
                            valid_end_byte = next_pos;
                            continue;
                        }
                        match serde_json::from_str::<serde_json::Value>(trimmed) {
                            Ok(val) => {
                                count += 1;
                                if let Some(off) = val.get("offset").and_then(|v| v.as_i64()) {
                                    if off > max_off {
                                        max_off = off;
                                    }
                                }
                                valid_end_byte = next_pos;
                                pos = next_pos;
                            }
                            Err(_) if nl.is_none() || next_pos == raw_bytes.len() => {
                                // Torn final record from SIGKILL -> truncate back to last valid newline
                                had_torn_tail = true;
                                torn_records_repaired += 1;
                                break;
                            }
                            Err(_) => {
                                // Skip corrupted mid-file record safely
                                pos = next_pos;
                                valid_end_byte = next_pos;
                            }
                        }
                    }
                    if had_torn_tail {
                        let f = OpenOptions::new().write(true).open(&pfile)?;
                        f.set_len(valid_end_byte as u64)?;
                        f.sync_all()?;
                    }
                }
                off_guard.insert((topic.clone(), pid), count.max(max_off + 1));
            }
        }
        Ok(torn_records_repaired)
    }

    fn maybe_rotate_segment(
        &self,
        topic: &str,
        partition: usize,
        pfile: &Path,
    ) -> StoikovResult<()> {
        let meta = match fs::metadata(pfile) {
            Ok(m) => m,
            Err(_) => return Ok(()),
        };
        if meta.len() < self.max_segment_bytes {
            return Ok(());
        }
        let segs = self.rotated_segments(topic, partition)?;
        let next_seq = segs
            .last()
            .and_then(|p| p.file_name()?.to_str())
            .and_then(|n| n.split(".seg-").nth(1))
            .and_then(|s| s.split('.').next())
            .and_then(|num| num.parse::<usize>().ok())
            .map(|n| n + 1)
            .unwrap_or(segs.len() + 1);

        let archived = self
            .topic_dir(topic)?
            .join(format!("partition-{partition}.seg-{next_seq:06}.wal.jsonl"));
        fs::rename(pfile, &archived)?;

        let mut all_segs = self.rotated_segments(topic, partition)?;
        while all_segs.len() > self.max_segments_per_partition {
            let oldest = all_segs.remove(0);
            let _ = fs::remove_file(oldest);
        }
        if matches!(
            self.durability,
            DurabilityMode::Fsync | DurabilityMode::FsyncDir
        ) {
            if let Some(parent) = pfile.parent() {
                fsync_dir(parent);
            }
        }
        Ok(())
    }

    /// Process-safe consumer-group offset commit using `flock(LOCK_EX)` + atomic `O_NOFOLLOW`
    /// `0o600` temp/fsync/rename + parent-directory `fsync` for POSIX power-loss durability.
    pub fn commit_offset(
        &self,
        group_id: &str,
        topic: &str,
        partition: usize,
        offset: i64,
    ) -> StoikovResult<()> {
        let _guard = self.meta_lock.lock().unwrap();
        let lock_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&self.consumer_offsets_lock_path)?;
        lock_file.lock_exclusive()?;

        let res = (|| -> StoikovResult<()> {
            let mut state: HashMap<String, HashMap<String, i64>> =
                if self.consumer_offsets_path.exists() {
                    let raw = fs::read_to_string(&self.consumer_offsets_path)?;
                    serde_json::from_str(&raw).unwrap_or_default()
                } else {
                    HashMap::new()
                };
            state
                .entry(group_id.to_string())
                .or_default()
                .insert(format!("{topic}:{partition}"), offset);

            let tmp_path = self.root_dir.join(format!(
                ".offsets_{}_{}.tmp",
                std::process::id(),
                now_secs_f64().to_bits()
            ));
            let serialized = serde_json::to_vec_pretty(&state)
                .map_err(|e| StoikovError::Serialization(e.to_string()))?;
            let mut tf = OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&tmp_path)?;
            tf.write_all(&serialized)?;
            tf.sync_all()?;
            drop(tf);
            fs::rename(&tmp_path, &self.consumer_offsets_path)?;
            fsync_dir(&self.root_dir);
            Ok(())
        })();

        let _ = lock_file.unlock();
        res
    }

    pub fn get_committed_offset(
        &self,
        group_id: &str,
        topic: &str,
        partition: usize,
    ) -> StoikovResult<i64> {
        if !self.consumer_offsets_path.exists() {
            return Ok(0);
        }
        let lock_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&self.consumer_offsets_lock_path)?;
        lock_file.lock_shared()?;
        let res = (|| -> StoikovResult<i64> {
            if !self.consumer_offsets_path.exists() {
                return Ok(0);
            }
            let raw = fs::read_to_string(&self.consumer_offsets_path)?;
            let state: HashMap<String, HashMap<String, i64>> =
                serde_json::from_str(&raw).unwrap_or_default();
            Ok(*state
                .get(group_id)
                .and_then(|g| g.get(&format!("{topic}:{partition}")))
                .unwrap_or(&0))
        })();
        let _ = lock_file.unlock();
        res
    }
}

impl EventBroker for LocalWALBroker {
    fn append_batch(&self, events: &mut [InferenceEvent]) -> StoikovResult<usize> {
        let mut grouped: HashMap<(String, usize), Vec<usize>> = HashMap::new();
        for (idx, ev) in events.iter_mut().enumerate() {
            validate_topic_name(&ev.topic)?;
            let part = partition_for_key(&ev.partition_key, self.num_partitions);
            ev.partition = part;
            if let Some(bucket) = grouped.get_mut(&(ev.topic.clone(), part)) {
                bucket.push(idx);
            } else {
                grouped.insert((ev.topic.clone(), part), vec![idx]);
            }
        }

        let mut written = 0usize;
        let mut batch_buf: Vec<u8> = Vec::with_capacity(events.len().min(4096) * 256);
        for ((topic, part), indices) in grouped {
            let lock = self.get_part_lock(&topic, part);
            let _pguard = lock.lock().unwrap();
            let key = (topic.clone(), part);

            // Check cached persistent file handle first (avoids mkdir/chmod/stat/open/close syscalls!)
            let needs_rotate = {
                let handles = self.part_handles.lock().unwrap();
                handles
                    .get(&key)
                    .map(|h| h.bytes_written >= self.max_segment_bytes)
                    .unwrap_or(false)
            };
            if needs_rotate {
                let pfile = {
                    let mut handles = self.part_handles.lock().unwrap();
                    handles.remove(&key).map(|h| h.path)
                };
                if let Some(pf) = pfile {
                    self.maybe_rotate_segment(&topic, part, &pf)?;
                }
            }

            let mut next_offset = {
                let off_guard = self.offsets.lock().unwrap();
                *off_guard.get(&key).unwrap_or(&0)
            };

            batch_buf.clear();
            for &i in &indices {
                events[i].offset = next_offset;
                next_offset += 1;
                serde_json::to_writer(&mut batch_buf, &events[i])
                    .map_err(|e| StoikovError::Serialization(e.to_string()))?;
                batch_buf.push(b'\n');
            }

            // Ensure persistent O_NOFOLLOW + 0o600 handle exists
            let mut handles = self.part_handles.lock().unwrap();
            if !handles.contains_key(&key) {
                let pfile = self.partition_path(&topic, part)?;
                self.maybe_rotate_segment(&topic, part, &pfile)?;
                let existing_len = fs::metadata(&pfile).map(|m| m.len()).unwrap_or(0);
                let file = open_wal_append_secure(&pfile)?;
                handles.insert(
                    key.clone(),
                    OpenPartitionHandle {
                        file,
                        bytes_written: existing_len,
                        path: pfile,
                    },
                );
            }
            let h = handles.get_mut(&key).unwrap();
            h.file.write_all(&batch_buf)?;
            h.bytes_written += batch_buf.len() as u64;
            match self.durability {
                DurabilityMode::Buffered => {}
                DurabilityMode::Flush => h.file.flush()?,
                DurabilityMode::Fsync | DurabilityMode::FsyncDir => {
                    h.file.flush()?;
                    h.file.sync_all()?;
                }
            }
            drop(handles);

            self.offsets.lock().unwrap().insert(key, next_offset);
            written += indices.len();
        }
        Ok(written)
    }

    fn consume(
        &self,
        topic: &str,
        partition: Option<usize>,
        from_offset: i64,
    ) -> StoikovResult<Vec<InferenceEvent>> {
        validate_topic_name(topic)?;
        let parts: Vec<usize> = match partition {
            Some(p) => vec![p],
            None => (0..self.num_partitions).collect(),
        };
        let mut out = Vec::new();
        for part in parts {
            let mut files = self.rotated_segments(topic, part)?;
            let active = self.partition_path(topic, part)?;
            if active.exists() {
                files.push(active);
            }
            for pfile in files {
                let f = match File::open(&pfile) {
                    Ok(f) => f,
                    Err(_) => continue,
                };
                for line in BufReader::new(f).lines().map_while(Result::ok) {
                    let s = line.trim();
                    if s.is_empty() {
                        continue;
                    }
                    if let Ok(ev) = InferenceEvent::from_json_line(s) {
                        if ev.offset >= from_offset {
                            out.push(ev);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn num_partitions(&self) -> usize {
        self.num_partitions
    }

    fn transport_mode(&self) -> &str {
        "local_wal"
    }
}

/// Multi-node Redpanda / Kafka-API compatible broker with native pure-Rust Kafka binary
/// wire-protocol `ApiVersions` + `Produce` support and automatic `LocalWALBroker` fallback.
/// External broker outages never crash the inference runtime.
pub struct RedpandaKafkaBroker {
    pub bootstrap_servers: String,
    pub fallback: LocalWALBroker,
    client: Mutex<Option<KafkaWireClient>>,
    pub reachable: AtomicBool,
    pub remote_produced_events: AtomicU64,
    last_reconnect_ms: AtomicU64,
    reconnect_cooldown_ms: u64,
}

fn now_millis_u64() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl RedpandaKafkaBroker {
    pub fn new(
        bootstrap_servers: impl Into<String>,
        fallback_wal_dir: impl AsRef<Path>,
    ) -> StoikovResult<Self> {
        let bs = bootstrap_servers.into();
        let fallback = LocalWALBroker::with_defaults(fallback_wal_dir)?;
        let client_opt =
            KafkaWireClient::connect_probe(&bs, "stoikov-eventbus", Duration::from_millis(300))
                .ok();
        let ok = client_opt.is_some();
        Ok(Self {
            bootstrap_servers: bs,
            fallback,
            client: Mutex::new(client_opt),
            reachable: AtomicBool::new(ok),
            remote_produced_events: AtomicU64::new(0),
            last_reconnect_ms: AtomicU64::new(now_millis_u64()),
            reconnect_cooldown_ms: 10_000,
        })
    }

    /// Configures the automatic reconnect probe cooldown after an external broker outage.
    pub fn with_reconnect_cooldown_ms(mut self, cooldown_ms: u64) -> Self {
        self.reconnect_cooldown_ms = cooldown_ms.max(50);
        self
    }

    fn maybe_reconnect(&self, guard: &mut Option<KafkaWireClient>) {
        if guard.is_some() {
            return;
        }
        let now = now_millis_u64();
        let prev = self.last_reconnect_ms.load(Ordering::Relaxed);
        if now.saturating_sub(prev) < self.reconnect_cooldown_ms {
            return;
        }
        if self
            .last_reconnect_ms
            .compare_exchange(prev, now, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            if let Ok(cli) = KafkaWireClient::connect_probe(
                &self.bootstrap_servers,
                "stoikov-eventbus",
                Duration::from_millis(100),
            ) {
                *guard = Some(cli);
                self.reachable.store(true, Ordering::Relaxed);
            }
        }
    }
}

impl EventBroker for RedpandaKafkaBroker {
    fn append_batch(&self, events: &mut [InferenceEvent]) -> StoikovResult<usize> {
        // 1. Always mirror locally for instant OTel queries & crash-safe fallback durability
        let written = self.fallback.append_batch(events)?;

        // 2. Publish over native Kafka binary wire protocol grouped by (topic, partition)
        type KafkaRecordBatch = Vec<(Vec<u8>, Vec<u8>)>;
        let mut grouped: HashMap<(String, i32), KafkaRecordBatch> = HashMap::new();
        for ev in events.iter() {
            if let Ok(line) = ev.to_json_line() {
                grouped
                    .entry((ev.topic.clone(), ev.partition as i32))
                    .or_default()
                    .push((ev.partition_key.as_bytes().to_vec(), line.into_bytes()));
            }
        }

        let mut guard = self.client.lock().unwrap();
        self.maybe_reconnect(&mut guard);
        if let Some(ref client) = *guard {
            let mut failed = false;
            for ((topic, part), recs) in &grouped {
                let slices: Vec<(&[u8], &[u8])> = recs
                    .iter()
                    .map(|(k, v)| (k.as_slice(), v.as_slice()))
                    .collect();
                match client.produce_batch(topic, *part, &slices) {
                    Ok(_) => {
                        self.remote_produced_events
                            .fetch_add(recs.len() as u64, Ordering::Relaxed);
                    }
                    Err(_) => {
                        failed = true;
                        break;
                    }
                }
            }
            if failed {
                // External broker outage -> degrade cleanly to LocalWALBroker without crashing
                *guard = None;
                self.reachable.store(false, Ordering::Relaxed);
            }
        }
        Ok(written)
    }

    fn consume(
        &self,
        topic: &str,
        partition: Option<usize>,
        from_offset: i64,
    ) -> StoikovResult<Vec<InferenceEvent>> {
        self.fallback.consume(topic, partition, from_offset)
    }

    fn num_partitions(&self) -> usize {
        self.fallback.num_partitions()
    }

    fn transport_mode(&self) -> &str {
        if self.reachable.load(Ordering::Relaxed) {
            "redpanda_kafka"
        } else {
            "local_wal_fallback"
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ProducerStats {
    pub emitted_events: u64,
    pub flushed_events: u64,
    pub dropped_events: u64,
    pub queued_events: u64,
}

/// Zero-stall non-blocking hot-path producer with bounded ring buffer & background batch flusher.
pub struct NonBlockingEventProducer {
    broker: Arc<dyn EventBroker>,
    tx: SyncSender<InferenceEvent>,
    rx: Arc<Mutex<mpsc::Receiver<InferenceEvent>>>,
    max_batch_size: usize,
    emitted: Arc<AtomicU64>,
    flushed: Arc<AtomicU64>,
    dropped: Arc<AtomicU64>,
    queued: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl NonBlockingEventProducer {
    pub fn new(
        broker: Arc<dyn EventBroker>,
        max_buffer_size: usize,
        flush_interval_ms: u64,
        max_batch_size: usize,
        start_background: bool,
    ) -> Self {
        let (tx, rx) = mpsc::sync_channel(max_buffer_size.max(1));
        let rx_arc = Arc::new(Mutex::new(rx));
        let emitted = Arc::new(AtomicU64::new(0));
        let flushed = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(AtomicU64::new(0));
        let queued = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));

        let handle = if start_background {
            let b = Arc::clone(&broker);
            let r = Arc::clone(&rx_arc);
            let fl = Arc::clone(&flushed);
            let q = Arc::clone(&queued);
            let st = Arc::clone(&stop);
            let interval = Duration::from_millis(flush_interval_ms.max(10));
            let bs = max_batch_size.max(1);
            Some(
                thread::Builder::new()
                    .name("stoikov-wal-flusher".to_string())
                    .spawn(move || {
                        while !st.load(Ordering::Relaxed) {
                            let _ = flush_rx(&b, &r, bs, &fl, &q);
                            thread::sleep(interval);
                        }
                        while flush_rx(&b, &r, bs, &fl, &q).unwrap_or(0) > 0 {}
                    })
                    .expect("spawn WAL flusher thread"),
            )
        } else {
            None
        };

        Self {
            broker,
            tx,
            rx: rx_arc,
            max_batch_size: max_batch_size.max(1),
            emitted,
            flushed,
            dropped,
            queued,
            stop,
            handle,
        }
    }

    /// Never blocks the inference hot path; drops gracefully when the bounded buffer is full.
    pub fn emit_nowait(&self, event: InferenceEvent) -> bool {
        match self.tx.try_send(event) {
            Ok(()) => {
                self.emitted.fetch_add(1, Ordering::Relaxed);
                self.queued.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    pub fn flush(&self) -> StoikovResult<usize> {
        flush_rx(
            &self.broker,
            &self.rx,
            self.max_batch_size,
            &self.flushed,
            &self.queued,
        )
    }

    pub fn stats(&self) -> ProducerStats {
        ProducerStats {
            emitted_events: self.emitted.load(Ordering::Relaxed),
            flushed_events: self.flushed.load(Ordering::Relaxed),
            dropped_events: self.dropped.load(Ordering::Relaxed),
            queued_events: self.queued.load(Ordering::Relaxed),
        }
    }

    pub fn close(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        while self.flush().unwrap_or(0) > 0 {}
    }
}

impl Drop for NonBlockingEventProducer {
    fn drop(&mut self) {
        self.close();
    }
}

fn flush_rx(
    broker: &Arc<dyn EventBroker>,
    rx: &Arc<Mutex<mpsc::Receiver<InferenceEvent>>>,
    max_batch: usize,
    flushed: &AtomicU64,
    queued: &AtomicU64,
) -> StoikovResult<usize> {
    let mut batch = Vec::with_capacity(max_batch.min(512));
    {
        let guard = rx.lock().unwrap();
        while batch.len() < max_batch {
            match guard.try_recv() {
                Ok(ev) => batch.push(ev),
                Err(_) => break,
            }
        }
    }
    if batch.is_empty() {
        return Ok(0);
    }
    let n = batch.len() as u64;
    queued.fetch_sub(n.min(queued.load(Ordering::Relaxed)), Ordering::Relaxed);
    let written = broker.append_batch(&mut batch)?;
    flushed.fetch_add(written as u64, Ordering::Relaxed);
    Ok(written)
}

/// Linear-interpolation percentile matching `event_bus.py::_percentile`.
pub fn percentile(values: &[f64], pct: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut ordered = values.to_vec();
    ordered.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if ordered.len() == 1 {
        return ordered[0];
    }
    let rank = (pct / 100.0) * ((ordered.len() - 1) as f64);
    let lo = rank.floor() as usize;
    let hi = (lo + 1).min(ordered.len() - 1);
    let frac = rank - lo as f64;
    ordered[lo] + frac * (ordered[hi] - ordered[lo])
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineSLOReport {
    pub engine: String,
    pub model_id: String,
    pub power_state: String,
    pub device_name: String,
    pub num_requests: usize,
    pub total_output_tokens: u64,
    pub total_wall_s: f64,
    pub aggregate_output_tok_s: f64,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub ttft_p99_ms: f64,
    pub itl_p50_ms: f64,
    pub itl_p95_ms: f64,
    pub itl_p99_ms: f64,
    pub slo_ttft_ms: f64,
    pub slo_itl_ms: f64,
    pub goodput_pct: f64,
    pub mean_kv_savings_pct: f64,
    pub cost_per_1m_out_tokens_usd: BTreeMap<String, f64>,
}

pub fn default_gpu_hourly_rates() -> BTreeMap<String, f64> {
    let mut m = BTreeMap::new();
    m.insert("rtx_4060_equiv".to_string(), 0.30);
    m.insert("l40s_48gb".to_string(), 1.00);
    m.insert("a100_80gb".to_string(), 1.75);
    m.insert("h100_80gb".to_string(), 3.00);
    m
}

pub fn summarize_events_to_slo(
    events: &[InferenceEvent],
    ttft_slo_ms: f64,
    itl_slo_ms: f64,
    rates: &BTreeMap<String, f64>,
) -> Vec<EngineSLOReport> {
    let mut buckets: BTreeMap<(String, String, String), Vec<&InferenceEvent>> = BTreeMap::new();
    for ev in events {
        let pstate = ev
            .hardware
            .get("power_state")
            .and_then(|v| v.as_str())
            .unwrap_or("UNKNOWN")
            .to_string();
        buckets
            .entry((ev.engine.clone(), ev.model_id.clone(), pstate))
            .or_default()
            .push(ev);
    }

    let mut reports = Vec::with_capacity(buckets.len());
    for ((engine, model_id, power_state), evs) in buckets {
        let mut ttfts = Vec::with_capacity(evs.len());
        let mut itls = Vec::new();
        let mut kv_savings = Vec::new();
        let mut slo_ok = 0usize;
        let mut total_out_tokens = 0u64;
        let mut wall_sum = 0.0f64;
        let mut min_start = f64::INFINITY;
        let mut max_end = f64::NEG_INFINITY;
        let device_name = evs[0]
            .hardware
            .get("device_name")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();

        for ev in &evs {
            let p = &ev.payload;
            let ttft = p.get("ttft_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
            ttfts.push(ttft);

            let req_p95_itl = if let Some(arr) = p.get("itl_ms_list").and_then(|v| v.as_array()) {
                let list: Vec<f64> = arr.iter().filter_map(|x| x.as_f64()).collect();
                if !list.is_empty() {
                    let p95 = percentile(&list, 95.0);
                    itls.extend_from_slice(&list);
                    p95
                } else {
                    0.0
                }
            } else {
                let m = p.get("mean_itl_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
                if m > 0.0 {
                    itls.push(m);
                }
                m
            };

            if ttft <= ttft_slo_ms && req_p95_itl <= itl_slo_ms {
                slo_ok += 1;
            }
            if let Some(ks) = p.get("kv_savings_pct").and_then(|v| v.as_f64()) {
                kv_savings.push(ks);
            }
            total_out_tokens += p.get("output_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
            wall_sum += p.get("wall_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
            if let (Some(st), Some(en)) = (
                p.get("start_ts").and_then(|v| v.as_f64()),
                p.get("end_ts").and_then(|v| v.as_f64()),
            ) {
                min_start = min_start.min(st);
                max_end = max_end.max(en);
            }
        }

        let total_wall_s = if max_end > min_start && min_start.is_finite() {
            max_end - min_start
        } else {
            wall_sum.max(1e-6)
        };
        let agg_tok_s = total_out_tokens as f64 / total_wall_s.max(1e-6);
        let mut costs = BTreeMap::new();
        for (tier, &hourly) in rates {
            let c = if agg_tok_s > 0.0 {
                (((hourly / 3600.0) * (1_000_000.0 / agg_tok_s)) * 10000.0).round() / 10000.0
            } else {
                0.0
            };
            costs.insert(tier.clone(), c);
        }

        let mean_kv = if kv_savings.is_empty() {
            0.0
        } else {
            kv_savings.iter().sum::<f64>() / kv_savings.len() as f64
        };

        reports.push(EngineSLOReport {
            engine,
            model_id,
            power_state,
            device_name,
            num_requests: evs.len(),
            total_output_tokens: total_out_tokens,
            total_wall_s: (total_wall_s * 10000.0).round() / 10000.0,
            aggregate_output_tok_s: (agg_tok_s * 100.0).round() / 100.0,
            ttft_p50_ms: (percentile(&ttfts, 50.0) * 100.0).round() / 100.0,
            ttft_p95_ms: (percentile(&ttfts, 95.0) * 100.0).round() / 100.0,
            ttft_p99_ms: (percentile(&ttfts, 99.0) * 100.0).round() / 100.0,
            itl_p50_ms: (percentile(&itls, 50.0) * 100.0).round() / 100.0,
            itl_p95_ms: (percentile(&itls, 95.0) * 100.0).round() / 100.0,
            itl_p99_ms: (percentile(&itls, 99.0) * 100.0).round() / 100.0,
            slo_ttft_ms: ttft_slo_ms,
            slo_itl_ms: itl_slo_ms,
            goodput_pct: ((100.0 * slo_ok as f64 / evs.len().max(1) as f64) * 100.0).round()
                / 100.0,
            mean_kv_savings_pct: (mean_kv * 100.0).round() / 100.0,
            cost_per_1m_out_tokens_usd: costs,
        });
    }
    reports
}

/// Flink-style incremental rolling-window SLO consumer with per-partition cursors & watermarks.
pub struct IncrementalWindowSLOConsumer {
    broker: Arc<dyn EventBroker>,
    pub topic: String,
    pub window_size: usize,
    pub max_out_of_order_s: f64,
    pub ttft_slo_ms: f64,
    pub itl_slo_ms: f64,
    pub gpu_hourly_rates: BTreeMap<String, f64>,
    cursors: HashMap<usize, i64>,
    windows: BTreeMap<(String, String, String), VecDeque<InferenceEvent>>,
    pub watermark_ts: f64,
    pub late_events_dropped: u64,
    pub total_ingested: u64,
}

impl IncrementalWindowSLOConsumer {
    pub fn new(
        broker: Arc<dyn EventBroker>,
        topic: impl Into<String>,
        window_size: usize,
        max_out_of_order_s: f64,
        ttft_slo_ms: f64,
        itl_slo_ms: f64,
    ) -> Self {
        Self {
            broker,
            topic: topic.into(),
            window_size: window_size.max(16),
            max_out_of_order_s: max_out_of_order_s.max(0.0),
            ttft_slo_ms,
            itl_slo_ms,
            gpu_hourly_rates: default_gpu_hourly_rates(),
            cursors: HashMap::new(),
            windows: BTreeMap::new(),
            watermark_ts: 0.0,
            late_events_dropped: 0,
            total_ingested: 0,
        }
    }

    pub fn poll_delta(&mut self) -> StoikovResult<usize> {
        let mut added = 0usize;
        for part in 0..self.broker.num_partitions() {
            let mut cur = *self.cursors.get(&part).unwrap_or(&0);
            let evs = self.broker.consume(&self.topic, Some(part), cur)?;
            for ev in evs {
                if ev.offset >= cur {
                    cur = ev.offset + 1;
                }
                if self.watermark_ts > 0.0
                    && ev.timestamp < (self.watermark_ts - self.max_out_of_order_s)
                {
                    self.late_events_dropped += 1;
                    continue;
                }
                if ev.timestamp > self.watermark_ts {
                    self.watermark_ts = ev.timestamp;
                }
                let pstate = ev
                    .hardware
                    .get("power_state")
                    .and_then(|v| v.as_str())
                    .unwrap_or("UNKNOWN")
                    .to_string();
                let key = (ev.engine.clone(), ev.model_id.clone(), pstate);
                let win = self
                    .windows
                    .entry(key)
                    .or_insert_with(|| VecDeque::with_capacity(self.window_size));
                if win.len() == self.window_size {
                    win.pop_front();
                }
                win.push_back(ev);
                added += 1;
                self.total_ingested += 1;
            }
            self.cursors.insert(part, cur);
        }
        Ok(added)
    }

    pub fn summarize(&mut self) -> StoikovResult<Vec<EngineSLOReport>> {
        self.poll_delta()?;
        let all: Vec<InferenceEvent> = self
            .windows
            .values()
            .flat_map(|w| w.iter().cloned())
            .collect();
        Ok(summarize_events_to_slo(
            &all,
            self.ttft_slo_ms,
            self.itl_slo_ms,
            &self.gpu_hourly_rates,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn wal_rotation_torn_write_recovery_flock_commits_and_slo_replay() {
        let dir = tempdir().unwrap();
        let broker =
            Arc::new(LocalWALBroker::new(dir.path(), 4, 1024, 4, DurabilityMode::Fsync).unwrap());

        let producer = NonBlockingEventProducer::new(broker.clone(), 64, 50, 16, false);
        for i in 0..30 {
            let ev = InferenceEvent {
                topic: TOPIC_REQUESTS.to_string(),
                engine: "stoikov_kv".to_string(),
                model_id: "Qwen2.5-7B".to_string(),
                partition_key: format!("node-1:req-{}", i % 4),
                payload: serde_json::json!({
                    "request_id": format!("r-{i}"),
                    "ttft_ms": 50.0 + i as f64,
                    "mean_itl_ms": 10.0,
                    "output_tokens": 64,
                    "wall_s": 0.6,
                    "kv_savings_pct": 80.0,
                }),
                hardware: serde_json::json!({
                    "node_id": "node-1",
                    "power_state": "AC",
                    "device_name": "RTX 4060",
                }),
                timestamp: 1000.0 + i as f64,
                partition: 0,
                offset: -1,
                schema_version: "1.1".to_string(),
            };
            assert!(producer.emit_nowait(ev));
        }
        while producer.flush().unwrap() > 0 {}
        assert_eq!(producer.stats().flushed_events, 30);

        // Simulate SIGKILL torn trailing record in partition 0
        let p0 = dir
            .path()
            .join(TOPIC_REQUESTS)
            .join("partition-0.wal.jsonl");
        if p0.exists() {
            let mut f = OpenOptions::new().append(true).open(&p0).unwrap();
            f.write_all(b"{\"topic\":\"inference.requests\",\"broken_json")
                .unwrap();
            f.sync_all().unwrap();
        }

        // Restart recovery repairs torn tail and preserves monotonic offsets
        let broker2 =
            Arc::new(LocalWALBroker::new(dir.path(), 4, 1024, 4, DurabilityMode::Fsync).unwrap());
        let recovered = broker2.consume(TOPIC_REQUESTS, None, 0).unwrap();
        assert!(!recovered.is_empty());

        // Consumer group flock commit roundtrip
        broker2
            .commit_offset("grp-a", TOPIC_REQUESTS, 0, 12)
            .unwrap();
        assert_eq!(
            broker2
                .get_committed_offset("grp-a", TOPIC_REQUESTS, 0)
                .unwrap(),
            12
        );

        // Incremental SLO consumer replay equivalence
        let mut inc = IncrementalWindowSLOConsumer::new(
            broker2.clone(),
            TOPIC_REQUESTS,
            256,
            30.0,
            500.0,
            50.0,
        );
        let rep = inc.summarize().unwrap();
        assert_eq!(rep.len(), 1);
        assert_eq!(rep[0].goodput_pct, 100.0);
    }

    #[test]
    fn redpanda_kafka_wire_protocol_produce_and_outage_fallback() {
        use std::io::Read;
        use std::net::TcpListener;

        // Spawn a minimal Kafka binary wire-protocol responder handling 1 ApiVersions + 1 Produce
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv_handle = thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut lbuf = [0u8; 4];
                stream.read_exact(&mut lbuf).unwrap();
                let rlen = i32::from_be_bytes(lbuf) as usize;
                let mut req = vec![0u8; rlen];
                stream.read_exact(&mut req).unwrap();
                let api_key = i16::from_be_bytes([req[0], req[1]]);
                let corr_id = i32::from_be_bytes([req[4], req[5], req[6], req[7]]);

                if api_key == 18 {
                    // ApiVersionsResponse: corr_id(4) + err(2) + arr_len(4)
                    let mut body = Vec::new();
                    body.extend_from_slice(&corr_id.to_be_bytes());
                    body.extend_from_slice(&0i16.to_be_bytes());
                    body.extend_from_slice(&0i32.to_be_bytes());
                    stream
                        .write_all(&(body.len() as i32).to_be_bytes())
                        .unwrap();
                    stream.write_all(&body).unwrap();
                } else if api_key == 0 {
                    // ProduceResponse v0: corr_id(4) + 1 topic + topic + 1 part + part(0) + err(0) + base_offset(42)
                    let mut body = Vec::new();
                    body.extend_from_slice(&corr_id.to_be_bytes());
                    body.extend_from_slice(&1i32.to_be_bytes());
                    let topic = TOPIC_REQUESTS.as_bytes();
                    body.extend_from_slice(&(topic.len() as i16).to_be_bytes());
                    body.extend_from_slice(topic);
                    body.extend_from_slice(&1i32.to_be_bytes());
                    body.extend_from_slice(&0i32.to_be_bytes());
                    body.extend_from_slice(&0i16.to_be_bytes());
                    body.extend_from_slice(&42i64.to_be_bytes());
                    stream
                        .write_all(&(body.len() as i32).to_be_bytes())
                        .unwrap();
                    stream.write_all(&body).unwrap();
                }
            }
        });

        let dir = tempdir().unwrap();
        let broker =
            RedpandaKafkaBroker::new(format!("127.0.0.1:{port}"), dir.path().join("wal")).unwrap();
        assert_eq!(broker.transport_mode(), "redpanda_kafka");

        let mut evs = vec![InferenceEvent {
            topic: TOPIC_REQUESTS.to_string(),
            engine: "stoikov_kv".to_string(),
            model_id: "Qwen2.5-7B".to_string(),
            partition_key: "k0".to_string(),
            payload: serde_json::json!({"ttft_ms": 12.0, "output_tokens": 16}),
            hardware: serde_json::json!({"node_id": "n1", "power_state": "AC"}),
            timestamp: 1000.0,
            partition: 0,
            offset: -1,
            schema_version: "1.1".to_string(),
        }];
        assert_eq!(broker.append_batch(&mut evs).unwrap(), 1);
        assert_eq!(broker.remote_produced_events.load(Ordering::Relaxed), 1);
        srv_handle.join().unwrap();

        // Broker is now closed -> next append_batch must seamlessly degrade to LocalWALBroker
        let mut evs2 = evs.clone();
        assert_eq!(broker.append_batch(&mut evs2).unwrap(), 1);
        assert_eq!(broker.transport_mode(), "local_wal_fallback");
    }
}
