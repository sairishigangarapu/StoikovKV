'use client';

import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  FileCode2,
  Pause,
  Play,
  PlusCircle,
  RefreshCw,
  Server,
} from 'lucide-react';
import { ClusterOverviewBar } from '../components/ClusterOverviewBar';
import { InferenceSLOCharts } from '../components/InferenceSLOCharts';
import { NodeFleetGrid } from '../components/NodeFleetGrid';
import { TraceSpanTable } from '../components/TraceSpanTable';
import {
  fetchOTelCluster,
  fetchPrometheusMetrics,
  ingestSimulatedMultiNodeBatch,
  type OTelClusterSnapshot,
} from '../lib/otelApi';

export default function OTelDashboardPage() {
  const [snapshot, setSnapshot] = useState<OTelClusterSnapshot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [autoRefresh, setAutoRefresh] = useState<boolean>(true);
  const [powerFilter, setPowerFilter] = useState<'ALL' | 'AC' | 'BATTERY'>('ALL');
  const [ttftSloMs, setTtftSloMs] = useState<number>(1000);
  const [itlSloMs, setItlSloMs] = useState<number>(60);
  const [promText, setPromText] = useState<string | null>(null);
  const [ingesting, setIngesting] = useState<boolean>(false);

  const loadData = useCallback(async () => {
    try {
      const data = await fetchOTelCluster(ttftSloMs, itlSloMs, 50);
      setSnapshot(data);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load OTel cluster snapshot');
    } finally {
      setLoading(false);
    }
  }, [ttftSloMs, itlSloMs]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  useEffect(() => {
    if (!autoRefresh) return;
    const id = setInterval(loadData, 2500);
    return () => clearInterval(id);
  }, [autoRefresh, loadData]);

  const handleSimulateNodes = async () => {
    setIngesting(true);
    try {
      await ingestSimulatedMultiNodeBatch();
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to ingest multi-node batch');
    } finally {
      setIngesting(false);
    }
  };

  const handleShowProm = async () => {
    if (promText !== null) {
      setPromText(null);
      return;
    }
    try {
      const txt = await fetchPrometheusMetrics(ttftSloMs, itlSloMs);
      setPromText(txt);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load Prometheus metrics');
    }
  };

  const filteredReports = useMemo(() => {
    if (!snapshot) return [];
    if (powerFilter === 'ALL') return snapshot.slo_reports;
    return snapshot.slo_reports.filter((r) => r.power_state === powerFilter);
  }, [snapshot, powerFilter]);

  const filteredTraces = useMemo(() => {
    if (!snapshot) return [];
    if (powerFilter === 'ALL') return snapshot.recent_traces;
    return snapshot.recent_traces.filter((t) => t.power_state === powerFilter);
  }, [snapshot, powerFilter]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Control Plane Header */}
      <header className="sticky top-0 z-20 border-b border-slate-800/90 bg-slate-950/90 backdrop-blur">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="h-9 w-9 rounded-lg bg-gradient-to-br from-sky-500 to-emerald-400 flex items-center justify-center text-slate-950 font-bold">
              <Activity className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-slate-100 flex items-center gap-2">
                StoikovKV OpenTelemetry Control Plane
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                  ZERO-JVM WAL / OTLP
                </span>
              </h1>
              <p className="text-xs text-slate-400">
                Multi-node GPU fleet, KV-cache economics, SLO goodput &amp; distributed inference traces
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Power State Filter */}
            <div className="inline-flex rounded-lg border border-slate-800 bg-slate-900 p-0.5 text-xs font-mono">
              {(['ALL', 'AC', 'BATTERY'] as const).map((mode) => (
                <button
                  key={mode}
                  onClick={() => setPowerFilter(mode)}
                  className={`px-2.5 py-1 rounded-md transition ${
                    powerFilter === mode
                      ? 'bg-sky-500/20 text-sky-300'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {mode}
                </button>
              ))}
            </div>

            <button
              onClick={handleSimulateNodes}
              disabled={ingesting}
              className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-50"
            >
              <PlusCircle className="w-3.5 h-3.5" />
              {ingesting ? 'Ingesting…' : 'Ingest Multi-Node Demo'}
            </button>

            <button
              onClick={handleShowProm}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-mono text-slate-300 hover:bg-slate-800"
            >
              <FileCode2 className="w-3.5 h-3.5" />
              /metrics
            </button>

            <button
              onClick={() => setAutoRefresh((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
              title="Toggle 2.5s auto-polling"
            >
              {autoRefresh ? <Pause className="w-3.5 h-3.5 text-emerald-400" /> : <Play className="w-3.5 h-3.5 text-amber-400" />}
              {autoRefresh ? 'Live' : 'Paused'}
            </button>

            <button
              onClick={loadData}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 p-1.5 text-slate-300 hover:bg-slate-800"
              title="Refresh now"
            >
              <RefreshCw className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 py-6 space-y-6">
        {error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
            <strong>Telemetry API unreachable:</strong> {error}. Make sure the FastAPI server is running on port 8000 (`python3 scripts/serve.py`).
          </div>
        )}

        {/* SLO Threshold Controls */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-3 flex flex-wrap items-center gap-6 text-xs">
          <div className="flex items-center gap-2 font-mono text-slate-300">
            <span>TTFT SLO:</span>
            <input
              type="number"
              min={50}
              max={20000}
              step={50}
              value={ttftSloMs}
              onChange={(e) => setTtftSloMs(Number(e.target.value) || 1000)}
              className="w-24 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-sky-300"
            />
            <span className="text-slate-500">ms</span>
          </div>
          <div className="flex items-center gap-2 font-mono text-slate-300">
            <span>ITL SLO:</span>
            <input
              type="number"
              min={5}
              max={1000}
              step={5}
              value={itlSloMs}
              onChange={(e) => setItlSloMs(Number(e.target.value) || 60)}
              className="w-20 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-emerald-300"
            />
            <span className="text-slate-500">ms/tok</span>
          </div>
          <div className="ml-auto text-slate-500 font-mono">
            Schema: {snapshot?.otel_schema ?? 'stoikov.otel.v1'}
          </div>
        </div>

        {promText !== null && (
          <div className="rounded-xl border border-slate-700 bg-slate-950 p-4">
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-mono font-semibold text-cyan-300">
                Prometheus / OpenMetrics Exposition (/api/v1/otel/metrics)
              </span>
              <button
                onClick={() => setPromText(null)}
                className="text-xs text-slate-400 hover:text-slate-200"
              >
                Close
              </button>
            </div>
            <pre className="text-[11px] font-mono text-slate-300 overflow-x-auto max-h-64 whitespace-pre">
              {promText}
            </pre>
          </div>
        )}

        {loading && !snapshot ? (
          <div className="py-20 text-center text-sm text-slate-400">
            Connecting to OpenTelemetry event bus…
          </div>
        ) : snapshot ? (
          <>
            <ClusterOverviewBar snapshot={snapshot} />

            <section className="space-y-3">
              <div className="flex items-center gap-2">
                <Server className="w-4 h-4 text-sky-400" />
                <h2 className="text-sm font-semibold text-slate-200">
                  Node &amp; Accelerator Fleet ({snapshot.nodes.length} nodes · {snapshot.cluster_summary.total_gpus} GPUs)
                </h2>
              </div>
              <NodeFleetGrid nodes={snapshot.nodes} />
            </section>

            <section className="space-y-3">
              <InferenceSLOCharts reports={filteredReports} />
            </section>

            <section className="space-y-3">
              <TraceSpanTable traces={filteredTraces} />
            </section>
          </>
        ) : null}
      </main>
    </div>
  );
}
