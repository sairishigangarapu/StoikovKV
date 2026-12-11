//! Multi-Hardware Probe, OpenTelemetry Cluster Snapshot (`stoikov.otel.v1`),
//! Prometheus / OpenMetrics Exposition, and Poisson Bursty Trace Generator (`stoikov-observability`).
//!
//! 100% schema-compatible with `frontend/src/lib/otelApi.ts` (`ClusterOverviewBar`,
//! `NodeFleetGrid`, `InferenceSLOCharts`, `TraceSpanTable`).

use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use stoikov_core::StoikovResult;
use stoikov_wal::{
    default_gpu_hourly_rates, summarize_events_to_slo, EngineSLOReport, EventBroker,
    InferenceEvent, ProducerStats, TOPIC_REQUESTS, TOPIC_TELEMETRY,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GPUDeviceSnapshot {
    pub index: usize,
    pub name: String,
    pub backend: String,
    pub arch: String,
    pub vram_total_mb: f64,
    pub vram_used_mb: f64,
    pub utilization_pct: f64,
    pub temperature_c: Option<f64>,
    pub power_draw_w: Option<f64>,
    #[serde(default)]
    pub power_limit_w: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SystemSnapshot {
    pub cpu_model: String,
    pub cpu_utilization_pct: f64,
    pub cpu_temperature_c: Option<f64>,
    pub ram_used_mb: f64,
    pub ram_total_mb: f64,
    pub swap_used_mb: f64,
    pub swap_total_mb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareSnapshot {
    pub backend: String,
    pub device_name: String,
    pub arch: String,
    pub vram_total_mb: f64,
    pub vram_used_mb: f64,
    pub power_draw_w: Option<f64>,
    pub power_state: String,
    pub node_id: String,
    pub host_arch: String,
    pub gpus: Vec<GPUDeviceSnapshot>,
    #[serde(default)]
    pub system: SystemSnapshot,
    pub captured_at: f64,
}

/// Detects AC vs BATTERY power state from Linux `/sys/class/power_supply`.
pub fn detect_power_state() -> String {
    let dir = Path::new("/sys/class/power_supply");
    if !dir.exists() {
        return "UNKNOWN".to_string();
    }
    let mut ac_online_vals = Vec::new();
    let mut has_battery = false;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_uppercase();
            let ptype = fs::read_to_string(entry.path().join("type"))
                .unwrap_or_default()
                .trim()
                .to_uppercase();
            if ptype == "BATTERY" || name.starts_with("BAT") {
                has_battery = true;
            }
            if ptype == "MAINS" || name.starts_with("AC") || name.starts_with("ADP") {
                if let Ok(val) = fs::read_to_string(entry.path().join("online")) {
                    match val.trim() {
                        "1" => ac_online_vals.push(1),
                        "0" => ac_online_vals.push(0),
                        _ => {}
                    }
                }
            }
        }
    }
    if !ac_online_vals.is_empty() {
        if ac_online_vals.contains(&1) {
            "AC".to_string()
        } else {
            "BATTERY".to_string()
        }
    } else if !has_battery {
        "AC".to_string()
    } else {
        "UNKNOWN".to_string()
    }
}

/// Probes Linux host CPU model, utilization %, package temperature (°C), RAM, and Swap.
pub fn probe_system_snapshot() -> SystemSnapshot {
    let mut cpu_model = std::env::consts::ARCH.to_string();
    let mut num_cpus = 1usize;
    if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
        let mut count = 0usize;
        for line in cpuinfo.lines() {
            if line.starts_with("processor") {
                count += 1;
            } else if cpu_model == std::env::consts::ARCH && line.starts_with("model name") {
                if let Some((_, val)) = line.split_once(':') {
                    cpu_model = val.trim().to_string();
                }
            }
        }
        if count > 0 {
            num_cpus = count;
        }
    }

    // Approximate instant CPU utilization % from 1-minute loadavg normalized by logical cores
    let cpu_utilization_pct = fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok())
        .map(|l1| ((l1 / num_cpus as f64) * 100.0).clamp(0.0, 100.0))
        .map(|v| (v * 10.0).round() / 10.0)
        .unwrap_or(0.0);

    // RAM and Swap from /proc/meminfo
    let (mut mem_total_kb, mut mem_avail_kb, mut swap_total_kb, mut swap_free_kb) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    if let Ok(meminfo) = fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            let mut parts = line.split_whitespace();
            let Some(k) = parts.next() else { continue };
            let Some(v) = parts.next().and_then(|s| s.parse::<f64>().ok()) else {
                continue;
            };
            match k {
                "MemTotal:" => mem_total_kb = v,
                "MemAvailable:" => mem_avail_kb = v,
                "SwapTotal:" => swap_total_kb = v,
                "SwapFree:" => swap_free_kb = v,
                _ => {}
            }
        }
    }
    let ram_total_mb = (mem_total_kb / 1024.0 * 10.0).round() / 10.0;
    let ram_used_mb = ((mem_total_kb - mem_avail_kb).max(0.0) / 1024.0 * 10.0).round() / 10.0;
    let swap_total_mb = (swap_total_kb / 1024.0 * 10.0).round() / 10.0;
    let swap_used_mb = ((swap_total_kb - swap_free_kb).max(0.0) / 1024.0 * 10.0).round() / 10.0;

    // CPU package temperature from /sys/class/thermal and /sys/class/hwmon
    let mut cpu_temp: Option<f64> = None;
    if let Ok(entries) = fs::read_dir("/sys/class/thermal") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if !name.starts_with("thermal_zone") {
                continue;
            }
            let ztype = fs::read_to_string(entry.path().join("type"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            let is_cpu = ztype.contains("pkg")
                || ztype.contains("cpu")
                || ztype.contains("core")
                || ztype.contains("k10temp")
                || ztype.contains("tctl")
                || ztype.contains("acpi");
            if let Ok(raw) = fs::read_to_string(entry.path().join("temp")) {
                if let Ok(mc) = raw.trim().parse::<f64>() {
                    let c = if mc > 1000.0 { mc / 1000.0 } else { mc };
                    if c > 5.0 && c < 125.0 && (is_cpu || cpu_temp.is_none()) {
                        cpu_temp = Some(cpu_temp.map_or(c, |prev| prev.max(c)));
                    }
                }
            }
        }
    }
    if cpu_temp.is_none() {
        if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
            for entry in entries.flatten() {
                let hname = fs::read_to_string(entry.path().join("name"))
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase();
                if hname.contains("coretemp")
                    || hname.contains("k10temp")
                    || hname.contains("zenpower")
                {
                    if let Ok(raw) = fs::read_to_string(entry.path().join("temp1_input")) {
                        if let Ok(mc) = raw.trim().parse::<f64>() {
                            let c = if mc > 1000.0 { mc / 1000.0 } else { mc };
                            if c > 5.0 && c < 125.0 {
                                cpu_temp = Some(c);
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    SystemSnapshot {
        cpu_model,
        cpu_utilization_pct,
        cpu_temperature_c: cpu_temp.map(|t| (t * 10.0).round() / 10.0),
        ram_used_mb,
        ram_total_mb,
        swap_used_mb,
        swap_total_mb,
    }
}

fn probe_nvidia_smi() -> Vec<GPUDeviceSnapshot> {
    let out = match Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw,power.limit",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).to_string(),
        _ => return Vec::new(),
    };
    let mut gpus = Vec::new();
    for line in out.lines() {
        let p: Vec<&str> = line.split(',').map(str::trim).collect();
        if p.len() < 7 {
            continue;
        }
        let Ok(index) = p[0].parse::<usize>() else {
            continue;
        };
        let Ok(v_tot) = p[2].parse::<f64>() else {
            continue;
        };
        let Ok(v_used) = p[3].parse::<f64>() else {
            continue;
        };
        let util = p[4].parse::<f64>().unwrap_or(0.0);
        let temp = p[5].parse::<f64>().ok();
        let pwr = p[6].parse::<f64>().ok().filter(|&w| w > 0.0 && w < 1000.0);
        let pwr_lim = p
            .get(7)
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|&w| w > 0.0 && w < 1500.0);
        gpus.push(GPUDeviceSnapshot {
            index,
            name: p[1].to_string(),
            backend: "cuda".to_string(),
            arch: "cuda".to_string(),
            vram_total_mb: (v_tot * 100.0).round() / 100.0,
            vram_used_mb: (v_used * 100.0).round() / 100.0,
            utilization_pct: (util * 10.0).round() / 10.0,
            temperature_c: temp.map(|t| (t * 10.0).round() / 10.0),
            power_draw_w: pwr.map(|w| (w * 100.0).round() / 100.0),
            power_limit_w: pwr_lim.map(|w| (w * 100.0).round() / 100.0),
        });
    }
    gpus
}

fn probe_aws_neuron() -> Vec<GPUDeviceSnapshot> {
    if std::env::var("NEURON_RT_VISIBLE_CORES").is_err() && !Path::new("/dev/neuron0").exists() {
        return Vec::new();
    }
    vec![GPUDeviceSnapshot {
        index: 0,
        name: "AWS Neuron Core".to_string(),
        backend: "neuron".to_string(),
        arch: "neuron".to_string(),
        vram_total_mb: 16384.0,
        vram_used_mb: 0.0,
        utilization_pct: 0.0,
        temperature_c: None,
        power_draw_w: None,
        power_limit_w: None,
    }]
}

/// Cached multi-hardware probe with single-flight refresh so hot paths never spawn subprocesses.
#[derive(Clone)]
pub struct HardwareProbe {
    refresh_interval: Duration,
    node_id: String,
    cache: Arc<Mutex<Option<(Instant, HardwareSnapshot)>>>,
}

impl HardwareProbe {
    pub fn new(refresh_interval_s: f64, node_id: Option<String>) -> Self {
        let nid = node_id
            .or_else(|| std::env::var("STOIKOV_NODE_ID").ok())
            .or_else(|| std::env::var("HOSTNAME").ok())
            .unwrap_or_else(|| "stoikov-local-node".to_string());
        Self {
            refresh_interval: Duration::from_secs_f64(refresh_interval_s.max(0.25)),
            node_id: nid,
            cache: Arc::new(Mutex::new(None)),
        }
    }

    pub fn snapshot(&self, force_refresh: bool) -> HardwareSnapshot {
        let mut guard = self.cache.lock().unwrap();
        if !force_refresh {
            if let Some((ts, ref snap)) = *guard {
                if ts.elapsed() < self.refresh_interval {
                    return snap.clone();
                }
            }
        }
        let snap = Self::capture(&self.node_id);
        *guard = Some((Instant::now(), snap.clone()));
        snap
    }

    fn capture(node_id: &str) -> HardwareSnapshot {
        let power_state = detect_power_state();
        let mut gpus = probe_nvidia_smi();
        if gpus.is_empty() {
            gpus = probe_aws_neuron();
        }
        let (backend, device_name, arch, vram_total, vram_used, power_draw) = if !gpus.is_empty() {
            let b = gpus[0].backend.clone();
            let n = gpus[0].name.clone();
            let a = gpus[0].arch.clone();
            let vt: f64 = gpus.iter().map(|g| g.vram_total_mb).sum();
            let vu: f64 = gpus.iter().map(|g| g.vram_used_mb).sum();
            let pwrs: Vec<f64> = gpus.iter().filter_map(|g| g.power_draw_w).collect();
            let p = if pwrs.is_empty() {
                None
            } else {
                Some((pwrs.iter().sum::<f64>() * 100.0).round() / 100.0)
            };
            (
                b,
                n,
                a,
                (vt * 100.0).round() / 100.0,
                (vu * 100.0).round() / 100.0,
                p,
            )
        } else {
            (
                "cpu".to_string(),
                "cpu".to_string(),
                std::env::consts::ARCH.to_string(),
                0.0,
                0.0,
                None,
            )
        };
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        HardwareSnapshot {
            backend,
            device_name,
            arch,
            vram_total_mb: vram_total,
            vram_used_mb: vram_used,
            power_draw_w: power_draw,
            power_state,
            node_id: node_id.to_string(),
            host_arch: std::env::consts::ARCH.to_string(),
            gpus,
            system: probe_system_snapshot(),
            captured_at: now,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OTelNode {
    pub node_id: String,
    pub status: String,
    pub backend: String,
    pub arch: String,
    pub power_state: String,
    pub last_seen_age_s: f64,
    pub gpus: Vec<GPUDeviceSnapshot>,
    pub engines: Vec<String>,
    pub models: Vec<String>,
    pub request_count: u64,
    pub total_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OTelTraceSpan {
    pub trace_id: String,
    pub span_id: String,
    pub request_id: String,
    pub node_id: String,
    pub engine: String,
    pub model_id: String,
    pub power_state: String,
    pub ttft_ms: f64,
    pub mean_itl_ms: f64,
    pub output_tokens: u64,
    pub kv_savings_pct: f64,
    pub slo_met: bool,
    pub partition: usize,
    pub offset: i64,
    pub timestamp: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterSummary {
    pub total_nodes: usize,
    pub total_gpus: usize,
    pub vram_total_mb: f64,
    pub vram_used_mb: f64,
    pub total_requests: usize,
    pub total_output_tokens: u64,
    pub slo_ttft_ms: f64,
    pub slo_itl_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrokerSnapshotInfo {
    pub mode: String,
    pub wal_dir: String,
    pub producer_stats: ProducerStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OTelClusterSnapshot {
    pub otel_schema: String,
    pub timestamp: f64,
    pub cluster_summary: ClusterSummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub broker: Option<BrokerSnapshotInfo>,
    pub nodes: Vec<OTelNode>,
    pub slo_reports: Vec<EngineSLOReport>,
    pub recent_traces: Vec<OTelTraceSpan>,
}

/// Builds the exact `stoikov.otel.v1` JSON snapshot consumed by the Next.js dashboard.
pub fn build_otel_cluster_snapshot(
    broker: &dyn EventBroker,
    local_probe: Option<&HardwareProbe>,
    ttft_slo_ms: f64,
    itl_slo_ms: f64,
    max_recent_traces: usize,
) -> StoikovResult<OTelClusterSnapshot> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);

    struct NodeAcc {
        backend: String,
        arch: String,
        power_state: String,
        last_seen_ts: f64,
        gpus: Vec<GPUDeviceSnapshot>,
        engines: BTreeSet<String>,
        models: BTreeSet<String>,
        request_count: u64,
        total_tokens: u64,
    }
    let mut nodes_map: BTreeMap<String, NodeAcc> = BTreeMap::new();

    let upsert = |map: &mut BTreeMap<String, NodeAcc>,
                  hw: &serde_json::Value,
                  ts: f64,
                  engine: &str,
                  model_id: &str| {
        let nid = hw
            .get("node_id")
            .and_then(|v| v.as_str())
            .unwrap_or("local-node")
            .to_string();
        let gpus: Vec<GPUDeviceSnapshot> = hw
            .get("gpus")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .filter(|g: &Vec<GPUDeviceSnapshot>| !g.is_empty())
            .unwrap_or_else(|| {
                vec![GPUDeviceSnapshot {
                    index: 0,
                    name: hw
                        .get("device_name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("unknown")
                        .to_string(),
                    backend: hw
                        .get("backend")
                        .and_then(|v| v.as_str())
                        .unwrap_or("cpu")
                        .to_string(),
                    arch: hw
                        .get("arch")
                        .and_then(|v| v.as_str())
                        .unwrap_or("unknown")
                        .to_string(),
                    vram_total_mb: hw
                        .get("vram_total_mb")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0),
                    vram_used_mb: hw
                        .get("vram_used_mb")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0),
                    utilization_pct: 0.0,
                    temperature_c: None,
                    power_draw_w: hw.get("power_draw_w").and_then(|v| v.as_f64()),
                    power_limit_w: None,
                }]
            });
        let entry = map.entry(nid).or_insert_with(|| NodeAcc {
            backend: hw
                .get("backend")
                .and_then(|v| v.as_str())
                .unwrap_or("cpu")
                .to_string(),
            arch: hw
                .get("arch")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string(),
            power_state: hw
                .get("power_state")
                .and_then(|v| v.as_str())
                .unwrap_or("UNKNOWN")
                .to_string(),
            last_seen_ts: ts,
            gpus: gpus.clone(),
            engines: BTreeSet::new(),
            models: BTreeSet::new(),
            request_count: 0,
            total_tokens: 0,
        });
        if ts >= entry.last_seen_ts {
            entry.last_seen_ts = ts;
            if let Some(ps) = hw.get("power_state").and_then(|v| v.as_str()) {
                entry.power_state = ps.to_string();
            }
            entry.gpus = gpus;
        }
        if !engine.is_empty() {
            entry.engines.insert(engine.to_string());
        }
        if !model_id.is_empty() && model_id != "local-host" {
            entry.models.insert(model_id.to_string());
        }
    };

    if let Some(probe) = local_probe {
        let snap = serde_json::to_value(probe.snapshot(false)).unwrap_or_default();
        upsert(&mut nodes_map, &snap, now, "stoikov_kv", "local-host");
    }

    if let Ok(tel_events) = broker.consume(TOPIC_TELEMETRY, None, 0) {
        for ev in tel_events {
            upsert(
                &mut nodes_map,
                &ev.hardware,
                ev.timestamp,
                &ev.engine,
                &ev.model_id,
            );
        }
    }

    let mut req_events: Vec<InferenceEvent> =
        broker.consume(TOPIC_REQUESTS, None, 0).unwrap_or_default();
    for ev in &req_events {
        upsert(
            &mut nodes_map,
            &ev.hardware,
            ev.timestamp,
            &ev.engine,
            &ev.model_id,
        );
        let nid = ev
            .hardware
            .get("node_id")
            .and_then(|v| v.as_str())
            .unwrap_or("local-node");
        if let Some(n) = nodes_map.get_mut(nid) {
            n.request_count += 1;
            n.total_tokens += ev
                .payload
                .get("output_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
        }
    }

    let mut nodes_out = Vec::with_capacity(nodes_map.len());
    for (nid, acc) in nodes_map {
        let age_s = (now - acc.last_seen_ts).max(0.0);
        let status = if age_s < 120.0 {
            "healthy"
        } else if age_s < 3600.0 {
            "idle"
        } else {
            "historical"
        };
        nodes_out.push(OTelNode {
            node_id: nid,
            status: status.to_string(),
            backend: acc.backend,
            arch: acc.arch,
            power_state: acc.power_state,
            last_seen_age_s: (age_s * 10.0).round() / 10.0,
            gpus: acc.gpus,
            engines: acc.engines.into_iter().collect(),
            models: acc.models.into_iter().collect(),
            request_count: acc.request_count,
            total_tokens: acc.total_tokens,
        });
    }

    req_events.sort_by(|a, b| {
        b.timestamp
            .partial_cmp(&a.timestamp)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut recent_traces = Vec::new();
    for ev in req_events.iter().take(max_recent_traces) {
        let ttft = ev
            .payload
            .get("ttft_ms")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let itl = ev
            .payload
            .get("mean_itl_ms")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let rid = ev
            .payload
            .get("request_id")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| format!("off-{}-{}", ev.partition, ev.offset));
        let mut h = Sha256::new();
        h.update(rid.as_bytes());
        let digest = hex::encode(h.finalize());
        let trace_id = digest[..32].to_string();
        let span_id = digest[..16].to_string();
        recent_traces.push(OTelTraceSpan {
            trace_id,
            span_id,
            request_id: rid,
            node_id: ev
                .hardware
                .get("node_id")
                .and_then(|v| v.as_str())
                .unwrap_or("local-node")
                .to_string(),
            engine: ev.engine.clone(),
            model_id: ev.model_id.clone(),
            power_state: ev
                .hardware
                .get("power_state")
                .and_then(|v| v.as_str())
                .unwrap_or("UNKNOWN")
                .to_string(),
            ttft_ms: (ttft * 100.0).round() / 100.0,
            mean_itl_ms: (itl * 100.0).round() / 100.0,
            output_tokens: ev
                .payload
                .get("output_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            kv_savings_pct: (ev
                .payload
                .get("kv_savings_pct")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0)
                * 100.0)
                .round()
                / 100.0,
            slo_met: ttft <= ttft_slo_ms && itl <= itl_slo_ms,
            partition: ev.partition,
            offset: ev.offset,
            timestamp: ev.timestamp,
        });
    }

    let rates = default_gpu_hourly_rates();
    let slo_reports = summarize_events_to_slo(&req_events, ttft_slo_ms, itl_slo_ms, &rates);

    let total_gpus: usize = nodes_out.iter().map(|n| n.gpus.len()).sum();
    let vram_total: f64 = nodes_out
        .iter()
        .flat_map(|n| &n.gpus)
        .map(|g| g.vram_total_mb)
        .sum();
    let vram_used: f64 = nodes_out
        .iter()
        .flat_map(|n| &n.gpus)
        .map(|g| g.vram_used_mb)
        .sum();
    let total_out_tokens: u64 = req_events
        .iter()
        .map(|e| {
            e.payload
                .get("output_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
        })
        .sum();

    Ok(OTelClusterSnapshot {
        otel_schema: "stoikov.otel.v1".to_string(),
        timestamp: now,
        cluster_summary: ClusterSummary {
            total_nodes: nodes_out.len(),
            total_gpus,
            vram_total_mb: (vram_total * 100.0).round() / 100.0,
            vram_used_mb: (vram_used * 100.0).round() / 100.0,
            total_requests: req_events.len(),
            total_output_tokens: total_out_tokens,
            slo_ttft_ms: ttft_slo_ms,
            slo_itl_ms: itl_slo_ms,
        },
        broker: None,
        nodes: nodes_out,
        slo_reports,
        recent_traces,
    })
}

/// Escapes Prometheus / OpenMetrics label values per exposition spec.
pub fn escape_prom_label(val: &str) -> String {
    val.replace('\\', "\\\\")
        .replace('\n', "\\n")
        .replace('"', "\\\"")
}

type GpuMetricSpec = (
    &'static str,
    &'static str,
    fn(&GPUDeviceSnapshot) -> Option<f64>,
);
type SloMetricSpec = (&'static str, &'static str, fn(&EngineSLOReport) -> f64);

/// Renders an `OTelClusterSnapshot` in strict Prometheus / OpenMetrics text format.
pub fn export_prometheus_metrics(snapshot: &OTelClusterSnapshot) -> String {
    let mut lines = Vec::new();
    let gpu_specs: [GpuMetricSpec; 6] = [
        (
            "stoikov_gpu_vram_used_megabytes",
            "GPU VRAM currently allocated in MiB",
            |g| Some(g.vram_used_mb),
        ),
        (
            "stoikov_gpu_vram_total_megabytes",
            "Total GPU VRAM capacity in MiB",
            |g| Some(g.vram_total_mb),
        ),
        (
            "stoikov_gpu_utilization_percent",
            "GPU compute utilization percentage",
            |g| Some(g.utilization_pct),
        ),
        ("stoikov_gpu_power_watts", "GPU power draw in watts", |g| {
            g.power_draw_w
        }),
        (
            "stoikov_gpu_power_limit_watts",
            "GPU configured power limit in watts",
            |g| g.power_limit_w,
        ),
        (
            "stoikov_gpu_temperature_celsius",
            "GPU core temperature in degrees Celsius",
            |g| g.temperature_c,
        ),
    ];

    for (name, help, extractor) in gpu_specs {
        let mut samples = Vec::new();
        for node in &snapshot.nodes {
            for g in &node.gpus {
                if let Some(val) = extractor(g) {
                    samples.push(format!(
                        "{name}{{node=\"{}\",gpu=\"{}\",name=\"{}\",backend=\"{}\",power_state=\"{}\"}} {val}",
                        escape_prom_label(&node.node_id),
                        g.index,
                        escape_prom_label(&g.name),
                        escape_prom_label(&g.backend),
                        escape_prom_label(&node.power_state)
                    ));
                }
            }
        }
        if !samples.is_empty() {
            lines.push(format!("# HELP {name} {help}"));
            lines.push(format!("# TYPE {name} gauge"));
            lines.extend(samples);
        }
    }

    let slo_specs: [SloMetricSpec; 5] = [
        (
            "stoikov_inference_ttft_p95_ms",
            "95th percentile TTFT in milliseconds",
            |r| r.ttft_p95_ms,
        ),
        (
            "stoikov_inference_itl_p95_ms",
            "95th percentile ITL in milliseconds",
            |r| r.itl_p95_ms,
        ),
        (
            "stoikov_inference_output_tokens_per_sec",
            "Aggregate output decode throughput in tokens/sec",
            |r| r.aggregate_output_tok_s,
        ),
        (
            "stoikov_inference_kv_savings_percent",
            "Mean KV-cache memory savings percentage",
            |r| r.mean_kv_savings_pct,
        ),
        (
            "stoikov_inference_goodput_percent",
            "SLO-compliant request goodput percentage",
            |r| r.goodput_pct,
        ),
    ];

    for (name, help, extractor) in slo_specs {
        if !snapshot.slo_reports.is_empty() {
            lines.push(format!("# HELP {name} {help}"));
            lines.push(format!("# TYPE {name} gauge"));
            for r in &snapshot.slo_reports {
                lines.push(format!(
                    "{name}{{engine=\"{}\",model=\"{}\",power_state=\"{}\"}} {}",
                    escape_prom_label(&r.engine),
                    escape_prom_label(&r.model_id),
                    escape_prom_label(&r.power_state),
                    extractor(r)
                ));
            }
        }
    }

    // Live host CPU, CPU temperature, RAM, and Swap metrics (inspired by local telemetry HUD)
    let sys = probe_system_snapshot();
    let host_label = snapshot
        .nodes
        .first()
        .map(|n| n.node_id.as_str())
        .unwrap_or("stoikov-local-node");
    let host_esc = escape_prom_label(host_label);
    let cpu_esc = escape_prom_label(&sys.cpu_model);

    lines.push(
        "# HELP stoikov_system_cpu_utilization_percent Host CPU utilization percentage".into(),
    );
    lines.push("# TYPE stoikov_system_cpu_utilization_percent gauge".into());
    lines.push(format!(
        "stoikov_system_cpu_utilization_percent{{node=\"{host_esc}\",cpu=\"{cpu_esc}\"}} {}",
        sys.cpu_utilization_pct
    ));
    if let Some(ct) = sys.cpu_temperature_c {
        lines.push("# HELP stoikov_system_cpu_temperature_celsius Host CPU package temperature in degrees Celsius".into());
        lines.push("# TYPE stoikov_system_cpu_temperature_celsius gauge".into());
        lines.push(format!(
            "stoikov_system_cpu_temperature_celsius{{node=\"{host_esc}\",cpu=\"{cpu_esc}\"}} {ct}"
        ));
    }
    lines.push("# HELP stoikov_system_ram_used_megabytes Host RAM currently used in MiB".into());
    lines.push("# TYPE stoikov_system_ram_used_megabytes gauge".into());
    lines.push(format!(
        "stoikov_system_ram_used_megabytes{{node=\"{host_esc}\"}} {}",
        sys.ram_used_mb
    ));
    lines.push("# HELP stoikov_system_ram_total_megabytes Total host RAM capacity in MiB".into());
    lines.push("# TYPE stoikov_system_ram_total_megabytes gauge".into());
    lines.push(format!(
        "stoikov_system_ram_total_megabytes{{node=\"{host_esc}\"}} {}",
        sys.ram_total_mb
    ));
    lines.push("# HELP stoikov_system_swap_used_megabytes Host swap currently used in MiB".into());
    lines.push("# TYPE stoikov_system_swap_used_megabytes gauge".into());
    lines.push(format!(
        "stoikov_system_swap_used_megabytes{{node=\"{host_esc}\"}} {}",
        sys.swap_used_mb
    ));
    lines.push("# HELP stoikov_system_swap_total_megabytes Total host swap capacity in MiB".into());
    lines.push("# TYPE stoikov_system_swap_total_megabytes gauge".into());
    lines.push(format!(
        "stoikov_system_swap_total_megabytes{{node=\"{host_esc}\"}} {}",
        sys.swap_total_mb
    ));
    lines.push(
        "# HELP stoikov_inference_output_tokens_total Total output tokens generated across cluster"
            .into(),
    );
    lines.push("# TYPE stoikov_inference_output_tokens_total counter".into());
    lines.push(format!(
        "stoikov_inference_output_tokens_total{{node=\"{host_esc}\"}} {}",
        snapshot.cluster_summary.total_output_tokens
    ));

    if let Some(ref b) = snapshot.broker {
        let mode = escape_prom_label(&b.mode);
        lines.push("# HELP stoikov_event_bus_producer_dropped_total Events dropped by non-blocking producer under backpressure".into());
        lines.push("# TYPE stoikov_event_bus_producer_dropped_total counter".into());
        lines.push(format!(
            "stoikov_event_bus_producer_dropped_total{{mode=\"{mode}\"}} {}",
            b.producer_stats.dropped_events
        ));
        lines.push("# HELP stoikov_event_bus_producer_queue_depth Current queued events awaiting background WAL flush".into());
        lines.push("# TYPE stoikov_event_bus_producer_queue_depth gauge".into());
        lines.push(format!(
            "stoikov_event_bus_producer_queue_depth{{mode=\"{mode}\"}} {}",
            b.producer_stats.queued_events
        ));
    }

    lines.join("\n") + "\n"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceRequest {
    pub request_id: String,
    pub arrival_offset_s: f64,
    pub prompt: String,
    pub max_new_tokens: usize,
}

/// Deterministic Poisson + periodic-burst trace generator.
pub fn generate_poisson_bursty_trace(
    prompts: &[String],
    num_requests: usize,
    mean_rps: f64,
    burst_factor: f64,
    burst_every: usize,
    max_new_tokens: usize,
    seed: u64,
) -> Vec<TraceRequest> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut t = 0.0f64;
    let rate = mean_rps.max(0.05);
    let mut trace = Vec::with_capacity(num_requests);
    for idx in 0..num_requests {
        if idx > 0 {
            let eff_rate = if idx % burst_every.max(1) == 0 {
                rate * burst_factor
            } else {
                rate
            };
            let u: f64 = rng.gen::<f64>().clamp(1e-12, 1.0 - 1e-12);
            t += -u.ln() / eff_rate;
        }
        trace.push(TraceRequest {
            request_id: format!("req-{idx:04}"),
            arrival_offset_s: (t * 10000.0).round() / 10000.0,
            prompt: prompts[idx % prompts.len().max(1)].clone(),
            max_new_tokens,
        });
    }
    trace
}
