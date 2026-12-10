import React from 'react';
import { getAttentionCellColors, getPaletteGradientCss, HeatmapPalette } from '../utils/colorScales';

interface AttentionHeatmapProps {
  sourceTokens: string[];
  targetTokens: string[];
  matrix: number[][];
  energyMatrix: number[][];
  palette: HeatmapPalette;
  showValues: boolean;
  highlightPeaks: boolean;
  activeStep: number;
  hoveredCell: { t: number; s: number } | null;
  onHoverCell: (cell: { t: number; s: number } | null) => void;
  onSelectStep: (t: number) => void;
}

export const AttentionHeatmap: React.FC<AttentionHeatmapProps> = ({
  sourceTokens,
  targetTokens,
  matrix,
  energyMatrix,
  palette,
  showValues,
  highlightPeaks,
  activeStep,
  hoveredCell,
  onHoverCell,
  onSelectStep,
}) => {
  if (!matrix.length || !sourceTokens.length) {
    return (
      <div className="flex h-72 items-center justify-center border border-slate-200 bg-white text-sm text-slate-500">
        Enter an English sentence and click Translate to compute attention weights.
      </div>
    );
  }

  // Compute argmax source index per target row for peak alignment callouts
  const rowPeaks = matrix.map((row) => {
    let bestIdx = 0;
    let bestVal = -1;
    for (let s = 0; s < row.length; s++) {
      if (row[s] > bestVal) {
        bestVal = row[s];
        bestIdx = s;
      }
    }
    return bestIdx;
  });

  const inspectedT = hoveredCell ? hoveredCell.t : activeStep;
  const inspectedS = hoveredCell ? hoveredCell.s : rowPeaks[activeStep] ?? 0;
  const inspectedWeight = matrix[inspectedT]?.[inspectedS] ?? 0;
  const inspectedEnergy = energyMatrix[inspectedT]?.[inspectedS] ?? 0;

  // Compute responsive cell size so wide sentences never overflow horizontally
  const cellSize = sourceTokens.length > 13 ? 40 : sourceTokens.length > 9 ? 46 : 52;

  return (
    <div className="flex flex-col gap-4">
      {/* Coordinate Readout & Colorbar Ribbon */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-3 text-xs">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono tabular-nums text-slate-700">
          <span className="text-slate-500">Probe</span>
          <span className="font-semibold text-slate-900">
            y[{inspectedT}] &ldquo;{targetTokens[inspectedT]}&rdquo; ← x[{inspectedS}] &ldquo;
            {sourceTokens[inspectedS]}&rdquo;
          </span>
          <span className="text-slate-300" aria-hidden="true">
            ·
          </span>
          <span>
            α = <strong className="text-[#2563EB]">{inspectedWeight.toFixed(4)}</strong>
          </span>
          <span className="text-slate-300" aria-hidden="true">
            ·
          </span>
          <span className="text-slate-600">e = {inspectedEnergy.toFixed(2)}</span>
        </div>

        {/* Scientific Color Scale Legend */}
        <div className="flex items-center gap-2.5 font-mono text-[11px] tabular-nums text-slate-500">
          <span>0.00</span>
          <div
            className="h-2.5 w-32 border border-slate-200"
            style={{ background: getPaletteGradientCss(palette) }}
            aria-label="Attention weight color scale from 0.00 to 1.00"
          />
          <span>0.50</span>
          <span className="text-slate-900 font-medium">1.00</span>
        </div>
      </div>

      {/* Discrete Matrix Grid */}
      <div className="overflow-x-auto pb-2">
        <div className="inline-block min-w-full">
          {/* Source Axis Header Row */}
          <div className="flex items-end" style={{ paddingLeft: '112px' }}>
            {sourceTokens.map((tok, s) => {
              const isColFocused = hoveredCell?.s === s || (!hoveredCell && rowPeaks[activeStep] === s);
              return (
                <div
                  key={`src-${s}`}
                  className="relative flex flex-col items-center justify-end shrink-0"
                  style={{ width: `${cellSize}px`, height: '78px' }}
                >
                  <span
                    className={`origin-bottom-left -rotate-45 translate-x-2.5 whitespace-nowrap font-mono text-xs transition-colors ${
                      isColFocused ? 'font-semibold text-[#2563EB]' : 'text-slate-600'
                    }`}
                    title={`Source index ${s}: ${tok}`}
                  >
                    {tok}
                  </span>
                  <span className="mt-1 font-mono text-[10px] tabular-nums text-slate-400">{s}</span>
                </div>
              );
            })}
          </div>

          {/* Target Rows */}
          <div
            className="mt-1 flex flex-col gap-[2px] cursor-crosshair"
            onMouseLeave={() => onHoverCell(null)}
          >
            {targetTokens.map((tgtTok, t) => {
              const isActiveRow = t === activeStep;
              const isHoverRow = hoveredCell?.t === t;
              return (
                <div key={`row-${t}`} className="flex items-center">
                  {/* Target Token Y-Axis Label */}
                  <button
                    type="button"
                    onClick={() => onSelectStep(t)}
                    className={`flex w-[108px] shrink-0 items-center justify-end gap-2 pr-3 text-right font-mono text-xs transition-colors focus-visible:outline-2 focus-visible:outline-[#2563EB] ${
                      isActiveRow
                        ? 'font-semibold text-[#2563EB]'
                        : isHoverRow
                        ? 'font-medium text-slate-900'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                    style={{ height: `${cellSize - 6}px` }}
                    title={`Inspect decoding step t=${t} (${tgtTok})`}
                  >
                    <span className="truncate">{tgtTok}</span>
                    <span className="w-4 text-[10px] tabular-nums text-slate-400">{t}</span>
                  </button>

                  {/* Attention Weight Cells */}
                  <div className="flex gap-[2px]">
                    {sourceTokens.map((srcTok, s) => {
                      const weight = matrix[t]?.[s] ?? 0;
                      const { bg, text } = getAttentionCellColors(weight, palette);
                      const isPeak = highlightPeaks && rowPeaks[t] === s;
                      const isCrosshair = hoveredCell?.t === t || hoveredCell?.s === s;
                      const isExactHover = hoveredCell?.t === t && hoveredCell?.s === s;

                      return (
                        <button
                          key={`cell-${t}-${s}`}
                          type="button"
                          onMouseEnter={() => onHoverCell({ t, s })}
                          onFocus={() => onHoverCell({ t, s })}
                          onClick={() => onSelectStep(t)}
                          style={{
                            width: `${cellSize - 2}px`,
                            height: `${cellSize - 6}px`,
                            backgroundColor: bg,
                            color: text,
                          }}
                          className={`relative flex items-center justify-center font-mono text-[11px] tabular-nums transition-opacity duration-100 focus-visible:outline-2 focus-visible:outline-[#2563EB] ${
                            isExactHover
                              ? 'z-10 ring-2 ring-slate-900'
                              : isPeak
                              ? 'ring-1 ring-inset ring-slate-900/50'
                              : isActiveRow
                              ? 'ring-1 ring-inset ring-[#2563EB]/30'
                              : ''
                          } ${hoveredCell && !isCrosshair ? 'opacity-80' : 'opacity-100'}`}
                          aria-label={`Target ${tgtTok} attending to source ${srcTok}: weight ${weight.toFixed(3)}`}
                        >
                          {showValues ? weight.toFixed(2) : ''}
                        </button>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      <div className="flex items-center justify-between text-xs text-slate-500">
        <span>Rows: French decoder outputs (y_t) · Columns: English encoder states (h_s)</span>
        <span>Click any row or cell to lock step t</span>
      </div>
    </div>
  );
};
