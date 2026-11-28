export interface GenerateRequest {
  prompt: string;
  session_id?: string;
  max_new_tokens?: number;
  temperature?: number;
  top_k?: number;
  top_p?: number;
  policy_mode?: 'hybrid' | 'full_fp16' | 'standalone_h2o' | 'standalone_lexico';
  use_matryoshka?: boolean;
  draft_atoms?: number;
  verify_atoms?: number;
  gamma_spec?: number;
}

export interface GenerateResponse {
  session_id: string;
  type: 'start' | 'token' | 'done' | 'error';
  token?: number;
  text?: string;
  metrics?: Record<string, any>;
  message?: string;
}

export interface CompareSpeedResult {
  session_id: string;
  model: string;
  model_type: string;
  completion_tokens: number;
  baseline_full_fp16: {
    tokens_per_sec: number;
    ms_per_token: number;
    kv_bytes: number;
  };
  stoikov_kv_matryoshka: {
    tokens_per_sec: number;
    ms_per_token: number;
    kv_bytes: number;
    memory_savings_pct: number;
    acceptance_rate: number;
  };
  speedup_x: number;
  latency_reduction_pct: number;
  generated_code: string;
  metrics?: Record<string, any>;
}

export async function* streamGenerate(request: GenerateRequest): AsyncGenerator<GenerateResponse> {
  const response = await fetch('/api/v1/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
  });

  if (!response.ok) {
    throw new Error(`Generation failed: ${response.status}`);
  }

  const reader = response.body?.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  if (reader) {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      if (buffer.length > 1048576) {
        throw new Error('SSE stream buffer limit exceeded');
      }
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (line.startsWith('data: ')) {
          try {
            yield JSON.parse(line.slice(6));
          } catch {}
        }
      }
    }
  }
}

export async function runSpeedComparison(params: {
  prompt?: string;
  session_id?: string;
  max_new_tokens?: number;
  gamma_spec?: number;
  draft_atoms?: number;
  verify_atoms?: number;
}): Promise<CompareSpeedResult> {
  const res = await fetch('/api/v1/compare', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) {
    throw new Error(`Speed comparison failed: HTTP ${res.status}`);
  }
  return res.json();
}

export async function getMetrics(sessionId: string) {
  const res = await fetch(`/api/v1/metrics?session_id=${encodeURIComponent(sessionId)}`);
  return res.json();
}

export async function healthCheck() {
  const res = await fetch('/api/v1/health');
  return res.json();
}
