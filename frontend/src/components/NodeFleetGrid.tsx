'use client';

import React from 'react';
import { BatteryCharging, Cpu, Flame, Plug, Server, Zap } from 'lucide-react';
import type { OTelNode } from '../lib/otelApi';

interface Props {
  nodes: OTelNode[];
}

const BACKEND_STYLE: Record<string, string> = {
  cuda: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  rocm: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  mps: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
  xpu: 'bg-indigo-500/15 text-indigo-300 border-indigo-500/30',
  neuron: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  cpu: 'bg-slate-500/15 text-slate-300 border-slate-500/30',
};

export function NodeFleetGrid({ nodes }: Props) {
  if (!nodes.length) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-8 text-center text-sm text-slate-400">
        No nodes have reported telemetry yet. Start an inference worker or click &ldquo;Ingest Multi-Node Demo&rdquo;.
      </div>
    );
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 xl:grid-cols-3 gap-4">
      {nodes.map((node) => {
        const badgeCls = BACKEND_STYLE[node.backend] ?? BACKEND_STYLE.cpu;
        const statusDot =
          node.status === 'healthy'
            ? 'bg-emerald-400'
            : node.status === 'idle'
            ? 'bg-amber-400'
            : 'bg-slate-500';

        return (
          <div
            key={node.node_id}
            className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 flex flex-col gap-3"
          >
            {/* Node Header */}
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className={`h-2.5 w-2.5 rounded-full ${statusDot}`} />
                  <Server className="w-4 h-4 text-slate-400 shrink-0" />
                  <h3 className="font-mono text-sm font-semibold text-slate-100 truncate">
                    {node.node_id}
                  </h3>
                </div>
                <div className="mt-1 flex flex-wrap items-center gap-1.5 text-xs">
                  <span className={`px-2 py-0.5 rounded border font-mono uppercase ${badgeCls}`}>
                    {node.backend} · {node.arch}
                  </span>
                  <span
                    className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border font-mono ${
                      node.power_state === 'AC'
                        ? 'bg-sky-500/10 text-sky-300 border-sky-500/30'
                        : node.power_state === 'BATTERY'
                        ? 'bg-amber-500/15 text-amber-300 border-amber-500/30'
                        : 'bg-slate-700/40 text-slate-400 border-slate-700'
                    }`}
                  >
                    {node.power_state === 'AC' ? (
                      <Plug className="w-3 h-3" />
                    ) : (
                      <BatteryCharging className="w-3 h-3" />
                    )}
                    {node.power_state}
                  </span>
                </div>
              </div>
              <div className="text-right text-xs text-slate-400 shrink-0">
                <div>{node.request_count} reqs</div>
                <div className="text-slate-500">{node.total_tokens.toLocaleString()} tok</div>
              </div>
            </div>

            {/* Per-GPU Telemetry */}
            <div className="space-y-2">
              {node.gpus.map((gpu) => {
                const vramPct =
                  gpu.vram_total_mb > 0
                    ? Math.min(100, (gpu.vram_used_mb / gpu.vram_total_mb) * 100)
                    : 0;
                return (
                  <div
                    key={`${node.node_id}-gpu-${gpu.index}`}
                    className="rounded-lg border border-slate-800/90 bg-slate-950/60 p-2.5"
                  >
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-mono text-slate-200 flex items-center gap-1.5 truncate">
                        <Cpu className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                        GPU {gpu.index}: {gpu.name}
                      </span>
                      <span className="font-mono text-slate-300 shrink-0">
                        {(gpu.vram_used_mb / 1024).toFixed(1)}/{(gpu.vram_total_mb / 1024).toFixed(1)} GiB
                      </span>
                    </div>
                    <div className="mt-1.5 h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                      <div
                        className={`h-full rounded-full ${
                          vramPct > 85 ? 'bg-rose-500' : vramPct > 65 ? 'bg-amber-400' : 'bg-emerald-400'
                        }`}
                        style={{ width: `${vramPct.toFixed(1)}%` }}
                      />
                    </div>
                    <div className="mt-1.5 flex items-center justify-between text-[11px] font-mono text-slate-400">
                      <span>Util: {gpu.utilization_pct.toFixed(0)}%</span>
                      <span className="inline-flex items-center gap-1">
                        <Flame className="w-3 h-3 text-orange-400" />
                        {gpu.temperature_c != null ? `${gpu.temperature_c}°C` : '—'}
                      </span>
                      <span className="inline-flex items-center gap-1">
                        <Zap className="w-3 h-3 text-yellow-400" />
                        {gpu.power_draw_w != null ? `${gpu.power_draw_w}W` : '—'}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Engines & Models */}
            <div className="pt-2 border-t border-slate-800/80 flex flex-wrap gap-1.5 text-[11px]">
              {node.engines.map((eng) => (
                <span
                  key={eng}
                  className="px-2 py-0.5 rounded bg-slate-800 text-cyan-300 font-mono"
                >
                  {eng}
                </span>
              ))}
              {node.models.map((m) => (
                <span
                  key={m}
                  className="px-2 py-0.5 rounded bg-slate-800/60 text-slate-300 font-mono truncate max-w-[200px]"
                >
                  {m}
                </span>
              ))}
            </div>
          </div>
        );
      })}
    </div>
  );
}
