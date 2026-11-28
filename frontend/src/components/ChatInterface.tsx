'use client';

import { useState, useEffect, useRef } from 'react';
import { Send, Loader2, Zap, Brain, Sparkles, Compass, Gauge, Flame } from 'lucide-react';
import { CompareSpeedResult, runSpeedComparison } from '../lib/api';

interface MessagePerf {
  tokensPerSec?: number;
  msPerToken?: number;
  memorySavingsPct?: number;
  acceptanceRate?: number;
  policyMode?: string;
  useMatryoshka?: boolean;
}

interface ChatItem {
  role: string;
  content: string;
  perf?: MessagePerf;
}

interface ChatInterfaceProps {
  sessionId: string;
  onSessionChange: (id: string) => void;
  useMatryoshka: boolean;
  onMatryoshkaChange: (val: boolean) => void;
  draftAtoms: number;
  onDraftAtomsChange: (val: number) => void;
  verifyAtoms: number;
  onVerifyAtomsChange: (val: number) => void;
  gammaSpec: number;
  onGammaSpecChange: (val: number) => void;
}

export function ChatInterface({
  sessionId,
  onSessionChange,
  useMatryoshka,
  onMatryoshkaChange,
  draftAtoms,
  onDraftAtomsChange,
  verifyAtoms,
  onVerifyAtomsChange,
  gammaSpec,
  onGammaSpecChange,
}: ChatInterfaceProps) {
  const [messages, setMessages] = useState<ChatItem[]>([]);
  const [input, setInput] = useState('');
  const [policyMode, setPolicyMode] = useState<'hybrid' | 'full_fp16'>('hybrid');
  const [isGenerating, setIsGenerating] = useState(false);
  const [isRacing, setIsRacing] = useState(false);
  const [raceResult, setRaceResult] = useState<CompareSpeedResult | null>(null);
  const [liveStatusAnnouncement, setLiveStatusAnnouncement] = useState('');
  const [currentToken, setCurrentToken] = useState('');
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, currentToken, raceResult]);

  const starterPrompts = [
    {
      title: 'Inkling-2-Mini Fast Python Ring Buffer (2.5× Speedup)',
      desc: 'Generate AtomicMPMCRingBuffer with 6-layer pre-loop draft + 48-layer parallel verify',
      prompt: 'Prompt: Write a comprehensive high-performance Python class implementing a multi-producer multi-consumer ring buffer with atomic sequence numbers.\nAnswer:\n',
    },
    {
      title: 'Needle-in-a-Haystack Passkey',
      desc: 'Test 100% retrieval protection on anchor KV heads',
      prompt: 'System prompt: Maintain factual anchors.\n\nContext log:\nSystem report alpha: The secret passkey is 94812. All replica nodes are healthy and running on port 8443.\n\nQuestion: What is the secret passkey?',
    },
    {
      title: 'HMM Context Topic Drift',
      desc: 'Observe β decay switch from 0.99 to 0.65 across abrupt regime shifts',
      prompt: 'First discuss the CSS layout specifications for flexbox and grid alignment. Then abruptly transition to explaining distributed consensus algorithms in Raft.',
    },
  ];

  const handleSpeedRace = async () => {
    if (isGenerating || isRacing) return;
    setIsRacing(true);
    const racePrompt =
      input.trim() ||
      'Prompt: Write a comprehensive high-performance Python class implementing a multi-producer multi-consumer ring buffer with atomic sequence numbers.\nAnswer:\n';
    try {
      const res = await runSpeedComparison({
        prompt: racePrompt,
        session_id: sessionId || undefined,
        max_new_tokens: 160,
        gamma_spec: gammaSpec,
        draft_atoms: draftAtoms,
        verify_atoms: verifyAtoms,
      });
      setRaceResult(res);
      if (res.session_id) onSessionChange(res.session_id);
      setMessages(prev => [
        ...prev,
        { role: 'user', content: `[⚡ Speed Race · 160 tokens] ${racePrompt}` },
        {
          role: 'assistant',
          content: res.generated_code,
          perf: {
            tokensPerSec: res.stoikov_kv_matryoshka.tokens_per_sec,
            msPerToken: res.stoikov_kv_matryoshka.ms_per_token,
            memorySavingsPct: res.stoikov_kv_matryoshka.memory_savings_pct,
            acceptanceRate: res.stoikov_kv_matryoshka.acceptance_rate,
            policyMode: 'hybrid',
            useMatryoshka: true,
          },
        },
      ]);
      setLiveStatusAnnouncement(
        `Benchmark complete: StoikovKV generated at ${res.stoikov_kv_matryoshka.tokens_per_sec} tokens per second versus ${res.baseline_full_fp16.tokens_per_sec} tokens per second in Full FP16, achieving a ${res.speedup_x}x speedup.`
      );
    } catch (err) {
      setMessages(prev => [
        ...prev,
        { role: 'assistant', content: `⚠️ Speed comparison failed: ${String(err)}` },
      ]);
    } finally {
      setIsRacing(false);
    }
  };

  const handleSubmit = async (e?: React.FormEvent, directPrompt?: string) => {
    if (e) e.preventDefault();
    const promptToSend = directPrompt || input;
    if (!promptToSend.trim() || isGenerating || isRacing) return;

    const userMessage: ChatItem = { role: 'user', content: promptToSend };
    setMessages(prev => [...prev, userMessage]);
    if (!directPrompt) setInput('');
    setIsGenerating(true);
    setCurrentToken('');
    let assembledResponse = '';

    const effectiveMatryoshka = policyMode === 'full_fp16' ? false : useMatryoshka;
    const body = {
      prompt: promptToSend,
      session_id: sessionId || undefined,
      max_new_tokens: 160,
      temperature: 0.0,
      policy_mode: policyMode,
      use_matryoshka: effectiveMatryoshka,
      draft_atoms: draftAtoms,
      verify_atoms: verifyAtoms,
      gamma_spec: gammaSpec,
    };

    try {
      const response = await fetch('/api/v1/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });

      if (!response.ok) throw new Error(`HTTP ${response.status} - Generation failed`);

      const reader = response.body?.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      if (reader) {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          if (buffer.length > 1048576) {
            throw new Error('Stream buffer limit exceeded');
          }
          const lines = buffer.split('\n');
          buffer = lines.pop() || '';

          for (const line of lines) {
            if (line.startsWith('data: ')) {
              try {
                const data = JSON.parse(line.slice(6));
                if (data.type === 'token') {
                  assembledResponse += data.text || '';
                  setCurrentToken(assembledResponse);
                } else if (data.type === 'done') {
                  const m = data.metrics || {};
                  const memRatio = typeof m.memory_ratio_vs_fp16 === 'number' ? m.memory_ratio_vs_fp16 : undefined;
                  const perf: MessagePerf = {
                    tokensPerSec: m.tokens_per_sec,
                    msPerToken: m.ms_per_token,
                    memorySavingsPct: memRatio !== undefined ? Math.max(0, (1 - memRatio) * 100) : undefined,
                    acceptanceRate: m.acceptance_rate,
                    policyMode: m.policy_mode || policyMode,
                    useMatryoshka: m.use_matryoshka ?? effectiveMatryoshka,
                  };
                  setMessages(prev => [...prev, { role: 'assistant', content: assembledResponse, perf }]);
                  setCurrentToken('');
                  setIsGenerating(false);
                  if (data.session_id) onSessionChange(data.session_id);
                  if (perf.tokensPerSec) {
                    setLiveStatusAnnouncement(
                      `Generation complete at ${perf.tokensPerSec} tokens per second.`
                    );
                  }
                } else if (data.type === 'start' && data.session_id) {
                  onSessionChange(data.session_id);
                } else if (data.type === 'error') {
                  setMessages(prev => [...prev, { role: 'assistant', content: `⚠️ Backend error: ${data.message}` }]);
                  setCurrentToken('');
                  setIsGenerating(false);
                }
              } catch {}
            }
          }
        }
      }
    } catch (err) {
      setMessages(prev => [
        ...prev,
        { role: 'assistant', content: `⚠️ Request failed: ${String(err)}. Check that the backend is running.` },
      ]);
    } finally {
      setCurrentToken('');
      setIsGenerating(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  return (
    <div className="flex flex-col h-full min-h-0 bg-bg">
      {/* Screen-reader polite announcer strictly for completed benchmark/generation outcomes */}
      <div className="sr-only" aria-live="polite" aria-atomic="true">
        {liveStatusAnnouncement}
      </div>

      {/* Top Controls Toolbar */}
      <div className="px-5 py-3 border-b border-border bg-card/60 backdrop-blur flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          {/* Policy Mode Selector */}
          <div className="flex items-center gap-1.5 text-xs font-mono">
            <label htmlFor="stoikov-policy-select" className="text-gray-400 text-[11px]">
              Cache:
            </label>
            <select
              id="stoikov-policy-select"
              value={policyMode}
              onChange={(e) => setPolicyMode(e.target.value as 'hybrid' | 'full_fp16')}
              className="min-h-7 bg-bg border border-border rounded-lg px-2 py-1 text-xs text-emerald-300 font-semibold focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400 focus-visible:outline-offset-2"
            >
              <option value="hybrid">StoikovKV Hybrid</option>
              <option value="full_fp16">Full FP16 Baseline</option>
            </select>
          </div>

          {/* Speculative Decoding Toggle */}
          <label
            htmlFor="stoikov-matryoshka-toggle"
            className={`flex items-center gap-2 text-xs min-h-7 font-semibold cursor-pointer bg-bg/80 hover:bg-bg border border-border px-3 py-1.5 rounded-lg transition select-none ${
              policyMode === 'full_fp16' ? 'opacity-50 pointer-events-none' : ''
            }`}
          >
            <input
              id="stoikov-matryoshka-toggle"
              type="checkbox"
              checked={policyMode !== 'full_fp16' && useMatryoshka}
              onChange={(e) => onMatryoshkaChange(e.target.checked)}
              disabled={policyMode === 'full_fp16'}
              className="w-3.5 h-3.5 accent-primary rounded cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400 focus-visible:outline-offset-2"
            />
            <Zap
              aria-hidden="true"
              className={`w-3.5 h-3.5 ${useMatryoshka && policyMode !== 'full_fp16' ? 'text-amber-400 fill-amber-400' : 'text-gray-400'}`}
            />
            <span className={useMatryoshka && policyMode !== 'full_fp16' ? 'text-white' : 'text-gray-300'}>
              Matryoshka Speculative
            </span>
          </label>

          {useMatryoshka && policyMode !== 'full_fp16' && (
            <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
              <label htmlFor="stoikov-draft-atoms" className="text-gray-400 text-[11px]">
                Draft m:
              </label>
              <select
                id="stoikov-draft-atoms"
                value={draftAtoms}
                onChange={(e) => onDraftAtomsChange(Number(e.target.value))}
                className="min-h-7 bg-bg border border-border rounded px-2 py-1 text-xs text-sky-300 font-semibold focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400 focus-visible:outline-offset-2"
              >
                <option value={2}>2 atoms</option>
                <option value={4}>4 atoms (optimal)</option>
                <option value={8}>8 atoms</option>
              </select>

              <label htmlFor="stoikov-verify-atoms" className="text-gray-400 text-[11px] ml-1">
                Verify s:
              </label>
              <select
                id="stoikov-verify-atoms"
                value={verifyAtoms}
                onChange={(e) => onVerifyAtomsChange(Number(e.target.value))}
                className="min-h-7 bg-bg border border-border rounded px-2 py-1 text-xs text-emerald-300 font-semibold focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400 focus-visible:outline-offset-2"
              >
                <option value={8}>8 atoms</option>
                <option value={12}>12 atoms</option>
                <option value={16}>16 atoms (full)</option>
              </select>

              <label htmlFor="stoikov-gamma-spec" className="text-gray-400 text-[11px] ml-1">
                Lookahead γ:
              </label>
              <select
                id="stoikov-gamma-spec"
                value={gammaSpec}
                onChange={(e) => onGammaSpecChange(Number(e.target.value))}
                className="min-h-7 bg-bg border border-border rounded px-2 py-1 text-xs text-amber-300 font-semibold focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400 focus-visible:outline-offset-2"
              >
                <option value={2}>2 tokens</option>
                <option value={4}>4 tokens</option>
                <option value={6}>6 tokens (optimal)</option>
                <option value={8}>8 tokens</option>
              </select>
            </div>
          )}
        </div>

        {/* Speed Race Button + Session Badge */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleSpeedRace}
            disabled={isGenerating || isRacing}
            className="min-h-8 inline-flex items-center gap-1.5 text-xs font-semibold bg-gradient-to-r from-amber-500/20 to-emerald-500/20 hover:from-amber-500/30 hover:to-emerald-500/30 border border-emerald-400/50 text-emerald-200 px-3 py-1.5 rounded-lg transition disabled:opacity-50 focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400 focus-visible:outline-offset-2"
            title="Run live GPU benchmark comparing Full FP16 vs StoikovKV + Looped Matryoshka"
          >
            {isRacing ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin text-amber-300" aria-hidden="true" />
            ) : (
              <Flame className="w-3.5 h-3.5 text-amber-400" aria-hidden="true" />
            )}
            <span>{isRacing ? 'Racing GPU…' : 'Race FP16 vs StoikovKV'}</span>
          </button>

          <div className="flex items-center gap-2 text-[11px] min-h-7 font-mono text-gray-400 bg-bg/60 px-2.5 py-1 rounded border border-border">
            <span>Session:</span>
            <span className="text-emerald-400 font-bold">{sessionId ? sessionId.slice(0, 10) : 'auto-generate'}</span>
          </div>
        </div>
      </div>

      {/* Live Head-to-Head Speedup Scoreboard Banner */}
      {raceResult && (
        <div className="mx-5 mt-3 p-3.5 rounded-xl bg-gradient-to-r from-emerald-950/60 via-slate-900/90 to-sky-950/60 border border-emerald-500/40 shadow-md">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
            <div className="flex items-center gap-2">
              <Gauge className="w-4 h-4 text-emerald-400" aria-hidden="true" />
              <span className="text-xs font-bold text-white tracking-tight">
                Live GPU Speedup Proof · {raceResult.model.split('/').pop()} ({raceResult.completion_tokens} code tokens)
              </span>
            </div>
            <div className="flex items-center gap-2 font-mono text-xs">
              <span className="min-h-6 inline-flex items-center px-2.5 py-0.5 rounded-full bg-emerald-500/25 border border-emerald-400/50 text-emerald-200 font-bold">
                {raceResult.speedup_x.toFixed(2)}× FASTER
              </span>
              <span className="min-h-6 inline-flex items-center px-2.5 py-0.5 rounded-full bg-sky-500/20 border border-sky-400/40 text-sky-200 font-semibold">
                −{raceResult.latency_reduction_pct.toFixed(1)}% Latency
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs font-mono">
            <div className="bg-bg/80 border border-border rounded-lg p-2.5 flex items-center justify-between">
              <div>
                <div className="text-[10px] uppercase text-gray-400 font-sans font-semibold">Full FP16 Baseline (48L Greedy)</div>
                <div className="text-sm font-bold text-slate-200 mt-0.5">
                  {raceResult.baseline_full_fp16.tokens_per_sec.toFixed(2)} tok/s
                </div>
              </div>
              <div className="text-right text-[11px] text-gray-400">
                <div>{raceResult.baseline_full_fp16.ms_per_token.toFixed(2)} ms/tok</div>
                <div>{(raceResult.baseline_full_fp16.kv_bytes / 1048576).toFixed(2)} MB KV</div>
              </div>
            </div>

            <div className="bg-emerald-950/30 border border-emerald-500/40 rounded-lg p-2.5 flex items-center justify-between">
              <div>
                <div className="text-[10px] uppercase text-emerald-300 font-sans font-semibold">
                  StoikovKV + Pre-Loop Matryoshka (γ={gammaSpec})
                </div>
                <div className="text-sm font-bold text-emerald-300 mt-0.5">
                  {raceResult.stoikov_kv_matryoshka.tokens_per_sec.toFixed(2)} tok/s
                </div>
              </div>
              <div className="text-right text-[11px] text-emerald-200/90">
                <div>
                  {raceResult.stoikov_kv_matryoshka.ms_per_token.toFixed(2)} ms/tok · α=
                  {(raceResult.stoikov_kv_matryoshka.acceptance_rate * 100).toFixed(0)}%
                </div>
                <div>
                  {(raceResult.stoikov_kv_matryoshka.kv_bytes / 1048576).toFixed(2)} MB (−
                  {raceResult.stoikov_kv_matryoshka.memory_savings_pct.toFixed(1)}% KV)
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Messages Scroll Area */}
      <div className="flex-1 overflow-y-auto overflow-x-hidden p-5 space-y-4">
        {messages.length === 0 ? (
          <div className="max-w-xl mx-auto my-auto pt-6 pb-4 text-center space-y-6">
            <div className="inline-flex items-center justify-center w-14 h-14 rounded-2xl bg-gradient-to-br from-emerald-500/20 to-sky-500/20 border border-emerald-500/30 text-emerald-400 shadow-lg">
              <Brain className="w-8 h-8" aria-hidden="true" />
            </div>

            <div className="space-y-2">
              <h2 className="text-xl font-bold text-white tracking-tight">
                StoikovKV × Inkling-2-Mini Engine
              </h2>
              <p className="text-xs text-gray-300 max-w-md mx-auto leading-relaxed">
                48-pass looped GQA accelerated via <span className="text-emerald-400 font-semibold">6-layer contiguous pre-loop drafting</span>,
                parallel 48-layer verification, and adaptive 3-tier KV compression. Click{' '}
                <span className="text-amber-300 font-semibold">Race FP16 vs StoikovKV</span> above to verify live GPU speedup.
              </p>
            </div>

            {/* Starter Prompt Cards */}
            <div className="text-left space-y-2.5 pt-2">
              <div className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider px-1 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-amber-400" aria-hidden="true" /> Quick Demonstration Prompts
              </div>
              <div className="grid grid-cols-1 gap-2">
                {starterPrompts.map((card, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => handleSubmit(undefined, card.prompt)}
                    className="p-3 bg-card/60 hover:bg-card border border-border/80 hover:border-primary/50 rounded-xl transition text-left group flex items-start justify-between gap-3 shadow-sm focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400 focus-visible:outline-offset-2"
                  >
                    <div>
                      <div className="text-xs font-semibold text-white group-hover:text-primary transition">
                        {card.title}
                      </div>
                      <div className="text-[11px] text-gray-400 mt-0.5">{card.desc}</div>
                    </div>
                    <Compass
                      aria-hidden="true"
                      className="w-4 h-4 text-gray-500 group-hover:text-primary transition flex-shrink-0 mt-0.5"
                    />
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          messages.map((msg, i) => (
            <div key={i} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
              <div
                className={`max-w-[85%] px-4 py-3 rounded-2xl shadow-sm leading-relaxed ${
                  msg.role === 'user'
                    ? 'bg-gradient-to-r from-emerald-600 to-teal-700 text-white rounded-br-sm'
                    : 'bg-card border border-border text-slate-100 rounded-bl-sm'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2 mb-1">
                  <span className="text-[10px] uppercase font-bold tracking-wider opacity-70">
                    {msg.role === 'user' ? 'User' : 'StoikovKV Engine'}
                  </span>
                  {msg.perf?.tokensPerSec !== undefined && (
                    <span className="min-h-5 inline-flex items-center gap-1.5 text-[10px] font-mono px-2 py-0.5 rounded-full bg-emerald-500/15 border border-emerald-500/30 text-emerald-300">
                      <span>{msg.perf.tokensPerSec.toFixed(1)} tok/s</span>
                      {msg.perf.msPerToken !== undefined && <span>· {msg.perf.msPerToken.toFixed(2)} ms/tok</span>}
                      {msg.perf.memorySavingsPct !== undefined && msg.perf.memorySavingsPct > 0 && (
                        <span>· −{msg.perf.memorySavingsPct.toFixed(1)}% KV</span>
                      )}
                      {msg.perf.useMatryoshka && msg.perf.acceptanceRate !== undefined && (
                        <span>· α={(msg.perf.acceptanceRate * 100).toFixed(0)}%</span>
                      )}
                    </span>
                  )}
                </div>
                <p className="text-sm font-mono whitespace-pre-wrap break-words [overflow-wrap:anywhere]">{msg.content}</p>
              </div>
            </div>
          ))
        )}

        {/* Live Streaming Token Preview */}
        {isGenerating && (
          <div className="flex justify-start">
            <div className="bg-card border border-border text-slate-100 rounded-2xl rounded-bl-sm px-4 py-3 max-w-[85%] shadow-sm">
              <div className="text-[10px] uppercase font-bold tracking-wider text-emerald-400 mb-1 flex items-center gap-1.5">
                <Loader2 className="w-3 h-3 animate-spin" aria-hidden="true" /> Streaming response...
              </div>
              <p className="text-sm font-mono whitespace-pre-wrap break-words [overflow-wrap:anywhere]">
                {currentToken}
                <span className="inline-block w-2 h-4 bg-primary ml-1 animate-pulse align-middle" />
              </p>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Input Box Footer */}
      <form onSubmit={(e) => handleSubmit(e)} className="p-4 border-t border-border bg-card/60 backdrop-blur">
        <div className="flex items-end gap-2 bg-bg border border-border/80 focus-within:border-primary/80 rounded-xl p-2 transition shadow-inner">
          <label htmlFor="stoikov-prompt-input" className="sr-only">
            Prompt input
          </label>
          <textarea
            id="stoikov-prompt-input"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={
              isGenerating || isRacing
                ? 'Running GPU inference...'
                : 'Type a code or reasoning prompt (Enter to send, Shift+Enter for newline)...'
            }
            disabled={isGenerating || isRacing}
            className="flex-1 bg-transparent px-2 py-1.5 text-sm text-white placeholder-gray-500 resize-none min-h-[44px] max-h-[140px] focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400/70 rounded"
            rows={1}
          />
          <button
            type="submit"
            disabled={!input.trim() || isGenerating || isRacing}
            aria-label="Send prompt"
            className="min-h-10 min-w-10 inline-flex items-center justify-center bg-primary hover:bg-emerald-600 disabled:opacity-40 disabled:cursor-not-allowed text-white p-2.5 rounded-lg transition flex-shrink-0 shadow-sm focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-300 focus-visible:outline-offset-2"
            title="Send prompt"
          >
            {isGenerating ? (
              <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
            ) : (
              <Send className="w-4 h-4" aria-hidden="true" />
            )}
          </button>
        </div>
      </form>
    </div>
  );
}
