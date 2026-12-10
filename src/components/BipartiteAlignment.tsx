import React, { useState } from 'react';

interface BipartiteAlignmentProps {
  sourceTokens: string[];
  targetTokens: string[];
  matrix: number[][];
  activeStep: number;
  onSelectStep: (t: number) => void;
}

export const BipartiteAlignment: React.FC<BipartiteAlignmentProps> = ({
  sourceTokens,
  targetTokens,
  matrix,
  activeStep,
  onSelectStep,
}) => {
  const [hoveredSource, setHoveredSource] = useState<number | null>(null);
  const [hoveredTarget, setHoveredTarget] = useState<number | null>(null);

  if (!matrix.length || !sourceTokens.length) return null;

  const rowHeight = 34;
  const maxLen = Math.max(sourceTokens.length, targetTokens.length);
  const svgHeight = Math.max(240, maxLen * rowHeight + 36);
  const svgWidth = 640;
  const leftX = 165;
  const rightX = 475;

  const getY = (idx: number, total: number) => {
    const span = (total - 1) * rowHeight;
    const topOffset = (svgHeight - span) / 2;
    return topOffset + idx * rowHeight;
  };

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-between border-b border-slate-200 pb-3 text-xs text-slate-500">
        <span>Bipartite Token Flow · Curve opacity and width scale with attention weight α(t, s)</span>
        <span className="font-mono tabular-nums text-slate-600">
          {hoveredTarget !== null
            ? `Filtering y[${hoveredTarget}] "${targetTokens[hoveredTarget]}"`
            : hoveredSource !== null
            ? `Filtering x[${hoveredSource}] "${sourceTokens[hoveredSource]}"`
            : `Active step t = ${activeStep}`}
        </span>
      </div>

      <div className="overflow-x-auto">
        <svg
          viewBox={`0 0 ${svgWidth} ${svgHeight}`}
          className="mx-auto w-full max-w-[680px] select-none"
          role="img"
          aria-label="Bipartite attention alignment graph between source English tokens and target French tokens"
        >
          {/* Column Titles */}
          <text x={leftX - 8} y={16} textAnchor="end" className="fill-slate-400 font-mono text-[11px]">
            English Source (x_s)
          </text>
          <text x={rightX + 8} y={16} textAnchor="start" className="fill-slate-400 font-mono text-[11px]">
            French Target (y_t)
          </text>

          {/* Weighted Bezier Attention Arcs */}
          {targetTokens.map((_, t) =>
            sourceTokens.map((__, s) => {
              const w = matrix[t]?.[s] ?? 0;
              if (w < 0.04) return null;

              const isFocused =
                hoveredTarget !== null
                  ? hoveredTarget === t
                  : hoveredSource !== null
                  ? hoveredSource === s
                  : activeStep === t;

              const dimFactor =
                hoveredTarget !== null || hoveredSource !== null
                  ? isFocused
                    ? 1
                    : 0.08
                  : isFocused
                  ? 1
                  : 0.3;

              const y1 = getY(s, sourceTokens.length);
              const y2 = getY(t, targetTokens.length);
              const cx1 = leftX + (rightX - leftX) * 0.42;
              const cx2 = leftX + (rightX - leftX) * 0.58;

              return (
                <path
                  key={`arc-${t}-${s}`}
                  d={`M ${leftX} ${y1} C ${cx1} ${y1}, ${cx2} ${y2}, ${rightX} ${y2}`}
                  fill="none"
                  stroke={isFocused ? '#2563EB' : '#64748B'}
                  strokeWidth={Math.max(1, w * 5.2)}
                  strokeOpacity={Math.min(0.95, Math.max(0.06, w * dimFactor * 1.15))}
                  className="transition-opacity duration-150"
                />
              );
            })
          )}

          {/* Source Token Nodes */}
          {sourceTokens.map((tok, s) => {
            const y = getY(s, sourceTokens.length);
            const activeWeight =
              hoveredTarget !== null
                ? matrix[hoveredTarget]?.[s] ?? 0
                : matrix[activeStep]?.[s] ?? 0;
            const isHot = hoveredSource === s || activeWeight > 0.28;

            return (
              <g
                key={`src-node-${s}`}
                onMouseEnter={() => setHoveredSource(s)}
                onMouseLeave={() => setHoveredSource(null)}
                className="cursor-pointer"
              >
                <circle
                  cx={leftX}
                  cy={y}
                  r={isHot ? 4.5 : 3}
                  fill={isHot ? '#2563EB' : '#94A3B8'}
                />
                <text
                  x={leftX - 12}
                  y={y + 4}
                  textAnchor="end"
                  className={`font-mono text-xs ${
                    isHot ? 'fill-slate-900 font-semibold' : 'fill-slate-600'
                  }`}
                >
                  {tok}
                </text>
                {activeWeight >= 0.08 && (
                  <text
                    x={leftX - 132}
                    y={y + 3.5}
                    textAnchor="end"
                    className="fill-[#2563EB] font-mono text-[10px] tabular-nums"
                  >
                    {activeWeight.toFixed(2)}
                  </text>
                )}
              </g>
            );
          })}

          {/* Target Token Nodes */}
          {targetTokens.map((tok, t) => {
            const y = getY(t, targetTokens.length);
            const isSelected = t === activeStep || hoveredTarget === t;
            return (
              <g
                key={`tgt-node-${t}`}
                onMouseEnter={() => setHoveredTarget(t)}
                onMouseLeave={() => setHoveredTarget(null)}
                onClick={() => onSelectStep(t)}
                className="cursor-pointer"
              >
                <circle
                  cx={rightX}
                  cy={y}
                  r={isSelected ? 4.5 : 3}
                  fill={isSelected ? '#2563EB' : '#94A3B8'}
                />
                <text
                  x={rightX + 12}
                  y={y + 4}
                  textAnchor="start"
                  className={`font-mono text-xs ${
                    isSelected ? 'fill-[#2563EB] font-semibold' : 'fill-slate-700'
                  }`}
                >
                  {tok}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
};
