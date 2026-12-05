'use client';

import React from 'react';
import { Activity, Cpu, Database, Layers, Server } from 'lucide-react';
import type { OTelClusterSnapshot } from '../lib/otelApi';

interface Props {
  snapshot: OTelClusterSnapshot;
}

export function ClusterOverviewBar({ snapshot }: Props) {
  const { cluster_summary: s, broker } = snapshot;
  const vramPct = s.vram_total_mb > 0 ? Math.min(100, (s.vram_used_mb / s.vram_total_mb) * 100) : 0;

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
      <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>Active Nodes</span>
          <Server className="w-4 h-4 text-sky-400" />
        </div>
        <div className="mt-2 text-2xl font-semibold text-slate-100">{s.total_nodes}</div>
        <div className="mt-1 text-xs text-slate-500">Multi-arch fleet</div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>Accelerators (GPUs)</span>
          <Cpu className="w-4 h-4 text-emerald-400" />
        </div>
        <div className="mt-2 text-2xl font-semibold text-slate-100">{s.total_gpus}</div>
        <div className="mt-1 text-xs text-slate-500">CUDA / ROCm / MPS / XPU</div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>Cluster VRAM</span>
          <Database className="w-4 h-4 text-violet-400" />
        </div>
        <div className="mt-2 text-xl font-semibold text-slate-100">
          {(s.vram_used_mb / 1024).toFixed(1)} / {(s.vram_total_mb / 1024).toFixed(1)} GiB
        </div>
        <div className="mt-2 h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
          <div
            className="h-full rounded-full bg-gradient-to-r from-violet-500 to-sky-400 transition-all"
            style={{ width: `${vramPct.toFixed(1)}%` }}
          />
        </div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>Traced Requests</span>
          <Activity className="w-4 h-4 text-amber-400" />
        </div>
        <div className="mt-2 text-2xl font-semibold text-slate-100">
          {s.total_requests.toLocaleString()}
        </div>
        <div className="mt-1 text-xs text-slate-500">
          {s.total_output_tokens.toLocaleString()} out tokens
        </div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>Event Bus Transport</span>
          <Layers className="w-4 h-4 text-cyan-400" />
        </div>
        <div className="mt-2 text-sm font-mono font-semibold text-cyan-300 truncate">
          {broker?.mode ?? 'local_wal'}
        </div>
        <div className="mt-1 text-xs text-slate-500">
          Dropped: {broker?.producer_stats?.dropped_events ?? 0} | Zero-JVM
        </div>
      </div>
    </div>
  );
}
