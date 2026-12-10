import React from 'react';
import { Pause, Play, RotateCcw, SkipBack, SkipForward } from 'lucide-react';
import { TokenCandidate } from '../nmt/types';

interface DecoderStepDeckProps {
  sourceTokens: string[];
  targetTokens: string[];
  activeRowWeights: number[];
  stepCandidates: TokenCandidate[][];
  decoderHiddenNorms: number[][];
  activeStep: number;
  isPlaying: boolean;
  onStepChange: (step: number) => void;
  onTogglePlay: () => void;
  onReset: () => void;
}

export const DecoderStepDeck: React.FC<DecoderStepDeckProps> = ({
  sourceTokens,
  targetTokens,
  activeRowWeights,
  stepCandidates,
  decoderHiddenNorms,
  activeStep,
  isPlaying,
  onStepChange,
  onTogglePlay,
  onReset,
}) => {
  const totalSteps = targetTokens.length;
  if (totalSteps === 0) return null;

  const currentTok = targetTokens[activeStep] ?? '';
  const candidates = stepCandidates[activeStep] ?? [];
  const normL1 = decoderHiddenNorms[0]?.[activeStep] ?? 0;
  const normL2 = decoderHiddenNorms[1]?.[activeStep] ?? 0;

  return (
    <section className="border border-slate-200 bg-white">
      {/* Playback Transport Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 px-5 py-3.5">
        <div className="flex items-center gap-3">
          <h3 className="text-sm font-semibold text-slate-900">
            Autoregressive Decoding Step
          </h3>
          <span className="text-slate-300" aria-hidden="true">
            ·
          </span>
          <span className="font-mono text-xs tabular-nums text-slate-600">
            t = {activeStep + 1} / {totalSteps}
          </span>
          <span className="text-slate-300" aria-hidden="true">
            ·
          </span>
          <span className="font-mono text-xs text-slate-900">
            Emitted: <strong className="text-[#2563EB]">{currentTok}</strong>
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onReset}
            className="inline-flex h-9 items-center gap-1.5 border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
            title="Reset to first token"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>Reset</span>
          </button>
          <button
            type="button"
            onClick={() => onStepChange(Math.max(0, activeStep - 1))}
            disabled={activeStep === 0}
            className="inline-flex h-9 w-9 items-center justify-center border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 disabled:opacity-40 transition-colors"
            aria-label="Previous decoding step"
          >
            <SkipBack className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onTogglePlay}
            className="inline-flex h-9 items-center gap-1.5 bg-[#2563EB] px-3.5 text-xs font-medium text-white hover:bg-[#1D4ED8] transition-colors whitespace-nowrap shrink-0"
          >
            {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            <span>{isPlaying ? 'Pause' : 'Play'}</span>
          </button>
          <button
            type="button"
            onClick={() => onStepChange(Math.min(totalSteps - 1, activeStep + 1))}
            disabled={activeStep >= totalSteps - 1}
            className="inline-flex h-9 w-9 items-center justify-center border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 disabled:opacity-40 transition-colors"
            aria-label="Next decoding step"
          >
            <SkipForward className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Step Scrubber Bar */}
      <div className="border-b border-slate-100 bg-slate-50/70 px-5 py-2.5">
        <div className="flex items-center gap-3">
          <span className="font-mono text-[11px] text-slate-500 whitespace-nowrap">
            Timeline
          </span>
          <input
            type="range"
            min={0}
            max={Math.max(0, totalSteps - 1)}
            value={activeStep}
            onChange={(e) => onStepChange(Number(e.target.value))}
            className="h-1.5 flex-1 cursor-pointer accent-[#2563EB]"
            aria-label="Scrub decoding time step"
          />
          <span className="font-mono text-[11px] tabular-nums text-slate-500 whitespace-nowrap">
            ‖h¹‖={normL1.toFixed(2)} · ‖h²‖={normL2.toFixed(2)}
          </span>
        </div>
      </div>

      {/* Dual Diagnostic Readout Grid */}
      <div className="grid grid-cols-1 divide-y divide-slate-200 lg:grid-cols-2 lg:divide-x lg:divide-y-0">
        {/* Left: Source Attention Distribution at Step t */}
        <div className="p-5">
          <div className="mb-3 flex items-baseline justify-between">
            <h4 className="text-xs font-semibold text-slate-900">
              Source Attention Distribution α(t={activeStep}, s)
            </h4>
            <span className="font-mono text-[11px] tabular-nums text-slate-500">
              Σ α = {activeRowWeights.reduce((a, b) => a + b, 0).toFixed(2)}
            </span>
          </div>
          <div className="space-y-2">
            {sourceTokens.map((tok, s) => {
              const w = activeRowWeights[s] ?? 0;
              const pct = Math.min(100, w * 100);
              return (
                <div key={`dist-${s}`} className="grid grid-cols-[96px_1fr_52px] items-center gap-3">
                  <span className="truncate text-right font-mono text-xs text-slate-700">
                    {tok}
                  </span>
                  <div className="h-2.5 w-full bg-slate-100">
                    <div
                      className="h-full bg-[#2563EB] transition-all duration-150"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <span className="text-right font-mono text-xs tabular-nums text-slate-600">
                    {(w * 100).toFixed(1)}%
                  </span>
                </div>
              );
            })}
          </div>
        </div>

        {/* Right: Top-5 Candidate Next-Token Softmax Probabilities */}
        <div className="p-5">
          <div className="mb-3 flex items-baseline justify-between">
            <h4 className="text-xs font-semibold text-slate-900">
              Top-5 Decoder Output Candidates P(y_t | y_&lt;t, x)
            </h4>
            <span className="font-mono text-[11px] text-slate-500">
              French Vocab Softmax
            </span>
          </div>

          <div className="space-y-2.5">
            {candidates.map((cand, idx) => {
              const isChosen = cand.token === currentTok;
              const pct = Math.min(100, cand.probability * 100);
              return (
                <div key={`cand-${idx}`} className="flex flex-col gap-1">
                  <div className="flex items-center justify-between font-mono text-xs">
                    <span className={isChosen ? 'font-semibold text-[#2563EB]' : 'text-slate-700'}>
                      {idx + 1}. {cand.token}
                      {isChosen ? ' (selected)' : ''}
                    </span>
                    <span className="tabular-nums text-slate-600">
                      {(cand.probability * 100).toFixed(1)}% · z={cand.logit.toFixed(2)}
                    </span>
                  </div>
                  <div className="h-2 w-full bg-slate-100">
                    <div
                      className={`h-full transition-all duration-150 ${
                        isChosen ? 'bg-[#2563EB]' : 'bg-slate-400'
                      }`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <p className="mt-4 text-xs leading-relaxed text-slate-500">
            At step <span className="font-mono text-slate-700">t={activeStep}</span>, the 2-layer GRU
            decoder fuses its recurrent hidden state with the multi-head context vector{' '}
            <span className="font-mono text-slate-700">c_t</span> to score every token in the French
            vocabulary.
          </p>
        </div>
      </div>
    </section>
  );
};
