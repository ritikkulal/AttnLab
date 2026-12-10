import React from 'react';
import { ArrowUpRight } from 'lucide-react';
import { TranslationResult } from '../nmt/types';
import { getAttentionCellColors, HeatmapPalette } from '../utils/colorScales';

interface MultiHeadGridProps {
  result: TranslationResult | null;
  headDescriptions: Array<{ layer: number; head: number; name: string; focus: string }>;
  palette: HeatmapPalette;
  onInspectHead: (layer: 0 | 1, head: 0 | 1 | 2 | 3) => void;
}

export const MultiHeadGrid: React.FC<MultiHeadGridProps> = ({
  result,
  headDescriptions,
  palette,
  onInspectHead,
}) => {
  if (!result) {
    return (
      <div className="border border-slate-200 bg-white p-10 text-center text-sm text-slate-500">
        Run a translation first to inspect all 8 attention heads across both decoder layers.
      </div>
    );
  }

  const layers: Array<0 | 1> = [0, 1];
  const heads: Array<0 | 1 | 2 | 3> = [0, 1, 2, 3];

  return (
    <div className="space-y-8">
      {/* Header Summary */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-5">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Multi-Head Cross-Attention Comparison
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Compare all 8 heads across Decoder Layer 1 and Layer 2 for{' '}
            <span className="font-mono text-slate-900">&ldquo;{result.sourceSentence}&rdquo;</span>
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs font-mono tabular-nums text-slate-500">
          <span>Scoring: {result.scoringMode === 'bahdanau' ? 'Bahdanau Additive' : 'Luong Scaled-Dot'}</span>
          <span aria-hidden="true">·</span>
          <span>τ = {result.temperature.toFixed(2)}</span>
          <span aria-hidden="true">·</span>
          <span>
            {result.targetTokens.length} × {result.sourceTokens.length} matrix
          </span>
        </div>
      </div>

      {/* Layer Sections */}
      {layers.map((layerIdx) => (
        <section key={`layer-sec-${layerIdx}`} className="space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-base font-semibold text-slate-900">
              Decoder Layer {layerIdx + 1}{' '}
              <span className="font-normal text-slate-500">
                — {layerIdx === 0 ? 'Surface Lexical & Local Agreement' : 'Syntactic Reordering & Boundary Semantics'}
              </span>
            </h2>
            <span className="text-xs text-slate-500">
              Click any head to open full-resolution probe
            </span>
          </div>

          <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 xl:grid-cols-4">
            {heads.map((headIdx) => {
              const matrix = result.attention[layerIdx]?.[headIdx] ?? [];
              const desc = headDescriptions.find(
                (d) => d.layer === layerIdx && d.head === headIdx
              );
              const metrics = result.headMetrics.find(
                (m) => m.layer === layerIdx && m.head === headIdx
              );

              return (
                <button
                  key={`mini-${layerIdx}-${headIdx}`}
                  type="button"
                  onClick={() => onInspectHead(layerIdx, headIdx)}
                  className="group flex flex-col border border-slate-200 bg-white p-4 text-left transition-colors hover:border-[#2563EB] focus-visible:outline-2 focus-visible:outline-[#2563EB]"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="text-xs font-semibold text-slate-900 group-hover:text-[#2563EB] transition-colors">
                        {desc?.name ?? `L${layerIdx + 1} · Head ${headIdx + 1}`}
                      </div>
                      <p className="mt-1 line-clamp-2 text-xs leading-relaxed text-slate-500">
                        {desc?.focus}
                      </p>
                    </div>
                    <ArrowUpRight className="h-4 w-4 shrink-0 text-slate-400 group-hover:text-[#2563EB] transition-colors" />
                  </div>

                  {/* Miniature Heatmap */}
                  <div className="my-4 flex flex-1 items-center justify-center border border-slate-100 bg-slate-50/50 p-3">
                    <div
                      className="grid gap-[1px]"
                      style={{
                        gridTemplateColumns: `repeat(${result.sourceTokens.length}, minmax(0, 1fr))`,
                        width: '100%',
                        maxWidth: '220px',
                      }}
                    >
                      {matrix.flatMap((row, t) =>
                        row.map((w, s) => {
                          const { bg } = getAttentionCellColors(w, palette);
                          return (
                            <div
                              key={`m-${t}-${s}`}
                              className="aspect-square w-full"
                              style={{ backgroundColor: bg }}
                              title={`y[${t}] ${result.targetTokens[t]} ← x[${s}] ${result.sourceTokens[s]}: ${w.toFixed(3)}`}
                            />
                          );
                        })
                      )}
                    </div>
                  </div>

                  {/* Quantitative Head Metrics (Unboxed Tabular Numerals) */}
                  {metrics && (
                    <div className="grid grid-cols-3 gap-2 border-t border-slate-100 pt-3 font-mono text-[11px] tabular-nums">
                      <div>
                        <div className="text-slate-400">Entropy</div>
                        <div className="font-semibold text-slate-900">{metrics.entropy.toFixed(2)} b</div>
                      </div>
                      <div>
                        <div className="text-slate-400">Peak α</div>
                        <div className="font-semibold text-slate-900">
                          {(metrics.peakConfidence * 100).toFixed(0)}%
                        </div>
                      </div>
                      <div>
                        <div className="text-slate-400">Diag</div>
                        <div className="font-semibold text-slate-900">
                          {(metrics.diagonalScore * 100).toFixed(0)}%
                        </div>
                      </div>
                    </div>
                  )}
                </button>
              );
            })}
          </div>
        </section>
      ))}
    </div>
  );
};
