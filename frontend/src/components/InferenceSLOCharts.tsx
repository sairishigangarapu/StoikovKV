'use client';

import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { EngineSLOReport } from '../lib/otelApi';

interface Props {
  reports: EngineSLOReport[];
}

const GPU_PRICE_TIERS = [
  { key: 'rtx_4060_equiv', label: 'RTX 4060 ($0.30/hr)' },
  { key: 'l40s_48gb', label: 'L40S 48GB ($1.00/hr)' },
  { key: 'a100_80gb', label: 'A100 80GB ($1.75/hr)' },
  { key: 'h100_80gb', label: 'H100 80GB ($3.00/hr)' },
];

export function InferenceSLOCharts({ reports }: Props) {
  const [priceTier, setPriceTier] = useState<string>('rtx_4060_equiv');

  const chartData = reports.map((r) => ({
    label: `${r.engine} (${r.power_state})`,
    tok_s: r.aggregate_output_tok_s,
    kv_saved: r.mean_kv_savings_pct,
    ttft_p95: r.ttft_p95_ms,
    itl_p95: r.itl_p95_ms,
  }));

  return (
    <div className="space-y-4">
      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
          <h3 className="text-sm font-semibold text-slate-200 mb-3">
            Output Throughput (tok/s) &amp; KV Memory Savings (%)
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 16, left: 0, bottom: 32 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="label"
                  tick={{ fill: '#94a3b8', fontSize: 10 }}
                  angle={-20}
                  textAnchor="end"
                  interval={0}
                />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="tok_s" name="Output tok/s" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="kv_saved" name="KV Saved (%)" fill="#34d399" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
          <h3 className="text-sm font-semibold text-slate-200 mb-3">
            Tail Latency Comparison — TTFT p95 (ms)
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 16, left: 0, bottom: 32 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="label"
                  tick={{ fill: '#94a3b8', fontSize: 10 }}
                  angle={-20}
                  textAnchor="end"
                  interval={0}
                />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="ttft_p95" name="TTFT p95 (ms)" fill="#f59e0b" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* SLO & FinOps Table */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/80 overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-200">
              Engine SLO, Goodput &amp; Unit Economics (AC vs. Battery Separated)
            </h3>
            <p className="text-xs text-slate-400">
              Aggregated from partitioned Kafka-style WAL topics across all reporting nodes
            </p>
          </div>
          <select
            value={priceTier}
            onChange={(e) => setPriceTier(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs font-mono text-slate-200"
          >
            {GPU_PRICE_TIERS.map((t) => (
              <option key={t.key} value={t.key}>
                {t.label}
              </option>
            ))}
          </select>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="bg-slate-950/70 text-slate-400 border-b border-slate-800">
              <tr>
                <th className="px-4 py-2.5">Power</th>
                <th className="px-4 py-2.5">Engine</th>
                <th className="px-4 py-2.5">Model</th>
                <th className="px-4 py-2.5 text-right">Reqs</th>
                <th className="px-4 py-2.5 text-right">tok/s</th>
                <th className="px-4 py-2.5 text-right">TTFT p50/p95/p99</th>
                <th className="px-4 py-2.5 text-right">ITL p50/p95/p99</th>
                <th className="px-4 py-2.5 text-right">Goodput</th>
                <th className="px-4 py-2.5 text-right">KV Saved</th>
                <th className="px-4 py-2.5 text-right">$/1M Tok</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {reports.map((r) => (
                <tr key={`${r.engine}-${r.model_id}-${r.power_state}`} className="hover:bg-slate-800/40">
                  <td className="px-4 py-2.5">
                    <span
                      className={`px-1.5 py-0.5 rounded text-[10px] ${
                        r.power_state === 'AC'
                          ? 'bg-sky-500/15 text-sky-300'
                          : 'bg-amber-500/15 text-amber-300'
                      }`}
                    >
                      {r.power_state}
                    </span>
                  </td>
                  <td className="px-4 py-2.5 text-cyan-300 font-semibold">{r.engine}</td>
                  <td className="px-4 py-2.5 text-slate-300">{r.model_id}</td>
                  <td className="px-4 py-2.5 text-right text-slate-300">{r.num_requests}</td>
                  <td className="px-4 py-2.5 text-right text-sky-300 font-semibold">
                    {r.aggregate_output_tok_s.toFixed(1)}
                  </td>
                  <td className="px-4 py-2.5 text-right text-slate-200">
                    {r.ttft_p50_ms.toFixed(0)} / {r.ttft_p95_ms.toFixed(0)} / {r.ttft_p99_ms.toFixed(0)} ms
                  </td>
                  <td className="px-4 py-2.5 text-right text-slate-200">
                    {r.itl_p50_ms.toFixed(1)} / {r.itl_p95_ms.toFixed(1)} / {r.itl_p99_ms.toFixed(1)} ms
                  </td>
                  <td className="px-4 py-2.5 text-right">
                    <span className={r.goodput_pct >= 90 ? 'text-emerald-400' : 'text-amber-300'}>
                      {r.goodput_pct.toFixed(1)}%
                    </span>
                  </td>
                  <td className="px-4 py-2.5 text-right text-emerald-300">
                    {r.mean_kv_savings_pct.toFixed(1)}%
                  </td>
                  <td className="px-4 py-2.5 text-right text-violet-300 font-semibold">
                    ${(r.cost_per_1m_out_tokens_usd[priceTier] ?? 0).toFixed(3)}
                  </td>
                </tr>
              ))}
              {!reports.length && (
                <tr>
                  <td colSpan={10} className="px-4 py-8 text-center text-slate-500">
                    No inference request events match the current power-state filter.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
