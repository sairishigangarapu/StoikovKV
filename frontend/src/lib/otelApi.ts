export interface OTelGPU {
  index: number;
  name: string;
  backend: string;
  arch: string;
  vram_total_mb: number;
  vram_used_mb: number;
  utilization_pct: number;
  temperature_c: number | null;
  power_draw_w: number | null;
}

export interface OTelNode {
  node_id: string;
  status: 'healthy' | 'idle' | 'historical' | string;
  backend: string;
  arch: string;
  power_state: 'AC' | 'BATTERY' | 'UNKNOWN' | string;
  last_seen_age_s: number;
  gpus: OTelGPU[];
  engines: string[];
  models: string[];
  request_count: number;
  total_tokens: number;
}

export interface EngineSLOReport {
  engine: string;
  model_id: string;
  power_state: string;
  device_name: string;
  num_requests: number;
  total_output_tokens: number;
  total_wall_s: number;
  aggregate_output_tok_s: number;
  ttft_p50_ms: number;
  ttft_p95_ms: number;
  ttft_p99_ms: number;
  itl_p50_ms: number;
  itl_p95_ms: number;
  itl_p99_ms: number;
  slo_ttft_ms: number;
  slo_itl_ms: number;
  goodput_pct: number;
  mean_kv_savings_pct: number;
  cost_per_1m_out_tokens_usd: Record<string, number>;
}

export interface OTelTraceSpan {
  trace_id: string;
  span_id: string;
  request_id: string;
  node_id: string;
  engine: string;
  model_id: string;
  power_state: string;
  ttft_ms: number;
  mean_itl_ms: number;
  output_tokens: number;
  kv_savings_pct: number;
  slo_met: boolean;
  partition: number;
  offset: number;
  timestamp: number;
}

export interface OTelClusterSnapshot {
  otel_schema: string;
  timestamp: number;
  cluster_summary: {
    total_nodes: number;
    total_gpus: number;
    vram_total_mb: number;
    vram_used_mb: number;
    total_requests: number;
    total_output_tokens: number;
    slo_ttft_ms: number;
    slo_itl_ms: number;
  };
  broker?: {
    mode: string;
    wal_dir: string;
    producer_stats: {
      emitted_events: number;
      flushed_events: number;
      dropped_events: number;
      queued_events: number;
    };
  };
  nodes: OTelNode[];
  slo_reports: EngineSLOReport[];
  recent_traces: OTelTraceSpan[];
}

export async function fetchOTelCluster(
  ttftSloMs = 1000,
  itlSloMs = 60,
  maxTraces = 40
): Promise<OTelClusterSnapshot> {
  const qs = new URLSearchParams({
    ttft_slo_ms: String(ttftSloMs),
    itl_slo_ms: String(itlSloMs),
    max_traces: String(maxTraces),
  });
  const res = await fetch(`/api/v1/otel/cluster?${qs.toString()}`, { cache: 'no-store' });
  if (!res.ok) {
    throw new Error(`OTel API error ${res.status}`);
  }
  return res.json();
}

export async function fetchPrometheusMetrics(ttftSloMs = 1000, itlSloMs = 60): Promise<string> {
  const qs = new URLSearchParams({
    ttft_slo_ms: String(ttftSloMs),
    itl_slo_ms: String(itlSloMs),
  });
  const res = await fetch(`/api/v1/otel/metrics?${qs.toString()}`, { cache: 'no-store' });
  if (!res.ok) {
    throw new Error(`Prometheus API error ${res.status}`);
  }
  return res.text();
}

export async function ingestSimulatedMultiNodeBatch(): Promise<void> {
  const now = Date.now() / 1000;
  const payload = {
    events: [
      {
        topic: 'inference.requests',
        engine: 'vllm_fp8@cluster',
        model_id: 'Qwen/Qwen2.5-7B-Instruct',
        payload: {
          request_id: `h100-${Math.floor(now * 100)}`,
          ttft_ms: 88.4,
          mean_itl_ms: 11.2,
          output_tokens: 128,
          wall_s: 1.52,
          kv_savings_pct: 50.0,
        },
        hardware: {
          node_id: 'gpu-node-us-east-h100',
          backend: 'cuda',
          device_name: 'NVIDIA H100-SXM5-80GB',
          arch: 'sm_90',
          vram_total_mb: 163840,
          vram_used_mb: 108544,
          power_draw_w: 615.0,
          power_state: 'AC',
          gpus: [
            {
              index: 0,
              name: 'NVIDIA H100-SXM5-80GB',
              backend: 'cuda',
              arch: 'sm_90',
              vram_total_mb: 81920,
              vram_used_mb: 56320,
              utilization_pct: 84.0,
              temperature_c: 66.0,
              power_draw_w: 312.0,
            },
            {
              index: 1,
              name: 'NVIDIA H100-SXM5-80GB',
              backend: 'cuda',
              arch: 'sm_90',
              vram_total_mb: 81920,
              vram_used_mb: 52224,
              utilization_pct: 78.0,
              temperature_c: 64.0,
              power_draw_w: 303.0,
            },
          ],
        },
      },
      {
        topic: 'inference.requests',
        engine: 'stoikov_kv@cluster',
        model_id: 'Qwen/Qwen2.5-7B-Instruct',
        payload: {
          request_id: `mi300x-${Math.floor(now * 100)}`,
          ttft_ms: 64.2,
          mean_itl_ms: 9.8,
          output_tokens: 128,
          wall_s: 1.31,
          kv_savings_pct: 81.6,
        },
        hardware: {
          node_id: 'gpu-node-eu-west-mi300x',
          backend: 'rocm',
          device_name: 'AMD Instinct MI300X',
          arch: 'gfx942',
          vram_total_mb: 196608,
          vram_used_mb: 58368,
          power_draw_w: 428.0,
          power_state: 'AC',
          gpus: [
            {
              index: 0,
              name: 'AMD Instinct MI300X',
              backend: 'rocm',
              arch: 'gfx942',
              vram_total_mb: 196608,
              vram_used_mb: 58368,
              utilization_pct: 71.0,
              temperature_c: 59.0,
              power_draw_w: 428.0,
            },
          ],
        },
      },
    ],
  };

  const res = await fetch('/api/v1/otel/ingest', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(`Ingest error ${res.status}`);
  }
}
