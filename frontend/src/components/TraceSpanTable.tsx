'use client';

import React from 'react';
import { CheckCircle2, XCircle } from 'lucide-react';
import type { OTelTraceSpan } from '../lib/otelApi';

interface Props {
  traces: OTelTraceSpan[];
}

export function TraceSpanTable({ traces }: Props) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/80 overflow-hidden">
      <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
        <div>
          <h3 className="text-sm font-semibold text-slate-200">
            Distributed OpenTelemetry Trace Spans (Live WAL Stream)
          </h3>
          <p className="text-xs text-slate-400">
            Most recent spans across all nodes, partitions, and inference engines
          </p>
        </div>
        <span className="text-xs font-mono text-slate-400">{traces.length} spans</span>
      </div>

      <div className="overflow-x-auto max-h-[380px]">
        <table className="w-full text-left text-xs font-mono">
          <thead className="sticky top-0 bg-slate-950 text-slate-400 border-b border-slate-800">
            <tr>
              <th className="px-3 py-2">SLO</th>
              <th className="px-3 py-2">Trace ID</th>
              <th className="px-3 py-2">Node</th>
              <th className="px-3 py-2">Engine</th>
              <th className="px-3 py-2">Power</th>
              <th className="px-3 py-2 text-right">TTFT</th>
              <th className="px-3 py-2 text-right">Mean ITL</th>
              <th className="px-3 py-2 text-right">Tokens</th>
              <th className="px-3 py-2 text-right">KV Saved</th>
              <th className="px-3 py-2 text-right">Part:Off</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60">
            {traces.map((t) => (
              <tr key={`${t.trace_id}-${t.offset}`} className="hover:bg-slate-800/40">
                <td className="px-3 py-2">
                  {t.slo_met ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                  ) : (
                    <XCircle className="w-4 h-4 text-rose-400" />
                  )}
                </td>
                <td className="px-3 py-2 text-slate-400">{t.trace_id.slice(0, 12)}</td>
                <td className="px-3 py-2 text-slate-200">{t.node_id}</td>
                <td className="px-3 py-2 text-cyan-300">{t.engine}</td>
                <td className="px-3 py-2">
                  <span
                    className={`px-1.5 py-0.5 rounded text-[10px] ${
                      t.power_state === 'AC'
                        ? 'bg-sky-500/15 text-sky-300'
                        : 'bg-amber-500/15 text-amber-300'
                    }`}
                  >
                    {t.power_state}
                  </span>
                </td>
                <td className="px-3 py-2 text-right text-slate-200">{t.ttft_ms.toFixed(1)} ms</td>
                <td className="px-3 py-2 text-right text-slate-200">{t.mean_itl_ms.toFixed(1)} ms</td>
                <td className="px-3 py-2 text-right text-slate-300">{t.output_tokens}</td>
                <td className="px-3 py-2 text-right text-emerald-300">{t.kv_savings_pct.toFixed(1)}%</td>
                <td className="px-3 py-2 text-right text-slate-500">
                  p{t.partition}:{t.offset}
                </td>
              </tr>
            ))}
            {!traces.length && (
              <tr>
                <td colSpan={10} className="px-4 py-8 text-center text-slate-500">
                  No trace spans recorded yet.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
