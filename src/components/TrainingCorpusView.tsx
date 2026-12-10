import React, { useEffect, useState } from 'react';
import { ChevronLeft, ChevronRight, Search, SlidersHorizontal } from 'lucide-react';
import { EpochMetric, FineTuneResult, ModelConfig, SentencePair } from '../nmt/types';

interface CorpusResponse {
  totalCorpusSize: number;
  filteredTotal: number;
  page: number;
  limit: number;
  totalPages: number;
  categoryCounts: Record<string, number>;
  items: SentencePair[];
}

interface TrainingCorpusViewProps {
  config: ModelConfig | null;
  trainingHistory: EpochMetric[];
  onLoadSentence: (sentence: string) => void;
  onFineTuneApplied: (res: FineTuneResult) => void;
}

const CATEGORY_LABELS: Record<string, string> = {
  all: 'All Categories',
  simple_clause: 'Simple Clause',
  adjective_inversion: 'Adjective Inversion',
  split_negation: 'Split Negation',
  question_form: 'Question Form',
  clitic_pronoun: 'Clitic Pronoun',
  prepositional: 'Prepositional Phrase',
  temporal_adverb: 'Temporal Adverb',
  compound_sentence: 'Compound Sentence',
};

export const TrainingCorpusView: React.FC<TrainingCorpusViewProps> = ({
  config,
  trainingHistory,
  onLoadSentence,
  onFineTuneApplied,
}) => {
  const [hoveredEpoch, setHoveredEpoch] = useState<number | null>(null);

  // Corpus browser state
  const [query, setQuery] = useState('');
  const [splitFilter, setSplitFilter] = useState<'all' | 'train' | 'val' | 'test'>('all');
  const [categoryFilter, setCategoryFilter] = useState('all');
  const [page, setPage] = useState(1);
  const [corpusData, setCorpusData] = useState<CorpusResponse | null>(null);
  const [loadingCorpus, setLoadingCorpus] = useState(false);

  // Interactive online fine-tuning state
  const [ftSource, setFtSource] = useState('The student reads the blue book in the library.');
  const [ftTarget, setFtTarget] = useState("L'étudiant lit le livre bleu dans la bibliothèque.");
  const [ftSteps, setFtSteps] = useState(5);
  const [ftLoading, setFtLoading] = useState(false);
  const [ftResult, setFtResult] = useState<FineTuneResult | null>(null);
  const [ftError, setFtError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoadingCorpus(true);
    const params = new URLSearchParams({
      q: query,
      split: splitFilter,
      category: categoryFilter,
      page: String(page),
      limit: '15',
    });

    fetch(`/api/corpus?${params.toString()}`)
      .then((r) => r.json())
      .then((data: CorpusResponse) => {
        if (active) setCorpusData(data);
      })
      .catch(() => {
        // handled silently via null check
      })
      .finally(() => {
        if (active) setLoadingCorpus(false);
      });

    return () => {
      active = false;
    };
  }, [query, splitFilter, categoryFilter, page]);

  const handleFineTune = async (e: React.FormEvent) => {
    e.preventDefault();
    setFtLoading(true);
    setFtError(null);
    try {
      const res = await fetch('/api/model/finetune', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source: ftSource, target: ftTarget, steps: ftSteps }),
      });
      const data = await res.json();
      if (!res.ok) {
        setFtError(data.error ?? 'Fine-tuning failed.');
      } else {
        setFtResult(data as FineTuneResult);
        onFineTuneApplied(data as FineTuneResult);
      }
    } catch {
      setFtError('Network error while contacting fine-tuning endpoint.');
    } finally {
      setFtLoading(false);
    }
  };

  const finalEpoch = trainingHistory[trainingHistory.length - 1];
  const activeMetric =
    hoveredEpoch !== null
      ? trainingHistory.find((m) => m.epoch === hoveredEpoch) ?? finalEpoch
      : finalEpoch;

  // SVG chart helper dimensions
  const chartW = 540;
  const chartH = 210;
  const padL = 44;
  const padR = 16;
  const padT = 16;
  const padB = 30;
  const innerW = chartW - padL - padR;
  const innerH = chartH - padT - padB;

  const maxLoss = Math.max(1.2, ...trainingHistory.map((m) => Math.max(m.trainLoss, m.valLoss))) * 1.08;
  const minLoss = Math.max(0, Math.min(...trainingHistory.map((m) => Math.min(m.trainLoss, m.valLoss))) * 0.85);

  const getX = (idx: number) =>
    padL + (trainingHistory.length > 1 ? (idx / (trainingHistory.length - 1)) * innerW : innerW / 2);

  const getLossY = (v: number) =>
    padT + innerH - ((v - minLoss) / Math.max(0.05, maxLoss - minLoss)) * innerH;

  const getBleuY = (v: number) => padT + innerH - Math.min(1, Math.max(0, v)) * innerH;

  const trainLossPath = trainingHistory
    .map((m, i) => `${i === 0 ? 'M' : 'L'} ${getX(i).toFixed(1)} ${getLossY(m.trainLoss).toFixed(1)}`)
    .join(' ');
  const valLossPath = trainingHistory
    .map((m, i) => `${i === 0 ? 'M' : 'L'} ${getX(i).toFixed(1)} ${getLossY(m.valLoss).toFixed(1)}`)
    .join(' ');
  const bleuPath = trainingHistory
    .map((m, i) => `${i === 0 ? 'M' : 'L'} ${getX(i).toFixed(1)} ${getBleuY(m.bleu4).toFixed(1)}`)
    .join(' ');
  const entropyMax = Math.max(0.6, ...trainingHistory.map((m) => m.avgAttentionEntropy));
  const entropyPath = trainingHistory
    .map(
      (m, i) =>
        `${i === 0 ? 'M' : 'L'} ${getX(i).toFixed(1)} ${(
          padT +
          innerH -
          (m.avgAttentionEntropy / entropyMax) * innerH
        ).toFixed(1)}`
    )
    .join(' ');

  return (
    <div className="space-y-8">
      {/* Section Header */}
      <div className="border-b border-slate-200 pb-5">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
          Model Training & Parallel Corpus
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          Empirical training progression and full searchable access to the{' '}
          {config?.corpusSize.toLocaleString() ?? '12,500'}-pair English–French training dataset.
        </p>
      </div>

      {/* 4-Column Architectural KPI Strip */}
      {config && finalEpoch && (
        <div className="grid grid-cols-2 gap-px border border-slate-200 bg-slate-200 lg:grid-cols-4">
          <div className="bg-white p-5">
            <div className="text-xs font-medium text-slate-500">Parallel Corpus Size</div>
            <div className="mt-1.5 flex items-baseline">
              <span className="font-mono text-2xl font-semibold tabular-nums text-slate-900">
                {config.corpusSize.toLocaleString()}
              </span>
              <span className="ml-1.5 font-mono text-xs text-slate-400">pairs</span>
            </div>
            <div className="mt-1 font-mono text-[11px] tabular-nums text-slate-500">
              {config.trainSize.toLocaleString()} train · {config.valSize.toLocaleString()} val ·{' '}
              {config.testSize.toLocaleString()} test
            </div>
          </div>

          <div className="bg-white p-5">
            <div className="text-xs font-medium text-slate-500">Neural Parameters</div>
            <div className="mt-1.5 flex items-baseline">
              <span className="font-mono text-2xl font-semibold tabular-nums text-slate-900">
                {config.totalParameters.toLocaleString()}
              </span>
              <span className="ml-1.5 font-mono text-xs text-slate-400">weights</span>
            </div>
            <div className="mt-1 font-mono text-[11px] tabular-nums text-slate-500">
              {config.encoderLayers}L Bi-GRU · {config.decoderLayers}L GRU · {config.numHeads} heads/layer
            </div>
          </div>

          <div className="bg-white p-5">
            <div className="text-xs font-medium text-slate-500">Validation Loss & Perplexity</div>
            <div className="mt-1.5 flex items-baseline">
              <span className="font-mono text-2xl font-semibold tabular-nums text-slate-900">
                {finalEpoch.valLoss.toFixed(3)}
              </span>
              <span className="ml-1.5 font-mono text-xs text-slate-400">
                ppl {finalEpoch.perplexity.toFixed(2)}
              </span>
            </div>
            <div className="mt-1 font-mono text-[11px] tabular-nums text-slate-500">
              EN vocab {config.srcVocabSize} · FR vocab {config.tgtVocabSize}
            </div>
          </div>

          <div className="bg-white p-5">
            <div className="text-xs font-medium text-slate-500">Held-Out BLEU-4 Score</div>
            <div className="mt-1.5 flex items-baseline">
              <span className="font-mono text-2xl font-semibold tabular-nums text-[#2563EB]">
                {(finalEpoch.bleu4 * 100).toFixed(1)}
              </span>
              <span className="ml-1.5 font-mono text-xs text-slate-400">/ 100</span>
            </div>
            <div className="mt-1 font-mono text-[11px] tabular-nums text-slate-500">
              Final attn entropy {finalEpoch.avgAttentionEntropy.toFixed(3)} nats
            </div>
          </div>
        </div>
      )}

      {/* Dual Empirical Training Curves */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Chart 1: Cross-Entropy Loss */}
        <div className="border border-slate-200 bg-white p-5">
          <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Cross-Entropy Loss Convergence
              </h2>
              <p className="text-xs text-slate-500">
                Solid: Training NLL · Dashed: Validation NLL
              </p>
            </div>
            {activeMetric && (
              <div className="font-mono text-xs tabular-nums text-slate-700">
                Ep {activeMetric.epoch}: trn {activeMetric.trainLoss.toFixed(3)} · val{' '}
                {activeMetric.valLoss.toFixed(3)}
              </div>
            )}
          </div>

          <svg
            viewBox={`0 0 ${chartW} ${chartH}`}
            className="w-full select-none"
            onMouseLeave={() => setHoveredEpoch(null)}
          >
            {/* Horizontal Gridlines */}
            {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
              const y = padT + frac * innerH;
              const val = maxLoss - frac * (maxLoss - minLoss);
              return (
                <g key={`gl-${frac}`}>
                  <line x1={padL} y1={y} x2={chartW - padR} y2={y} stroke="#E2E8F0" strokeWidth={1} />
                  <text
                    x={padL - 8}
                    y={y + 3.5}
                    textAnchor="end"
                    className="fill-slate-400 font-mono text-[10px] tabular-nums"
                  >
                    {val.toFixed(2)}
                  </text>
                </g>
              );
            })}

            {/* Paths */}
            <path d={trainLossPath} fill="none" stroke="#2563EB" strokeWidth={2} />
            <path
              d={valLossPath}
              fill="none"
              stroke="#0F172A"
              strokeWidth={2}
              strokeDasharray="5 4"
            />

            {/* Interactive Hover Vertical Guides & Points */}
            {trainingHistory.map((m, i) => {
              const x = getX(i);
              const isHover = hoveredEpoch === m.epoch;
              return (
                <g key={`pt-loss-${m.epoch}`}>
                  {isHover && (
                    <line
                      x1={x}
                      y1={padT}
                      x2={x}
                      y2={chartH - padB}
                      stroke="#94A3B8"
                      strokeWidth={1}
                      strokeDasharray="2 2"
                    />
                  )}
                  <circle
                    cx={x}
                    cy={getLossY(m.trainLoss)}
                    r={isHover ? 4.5 : 2.5}
                    fill="#2563EB"
                  />
                  <circle
                    cx={x}
                    cy={getLossY(m.valLoss)}
                    r={isHover ? 4.5 : 2.5}
                    fill="#0F172A"
                  />
                  <text
                    x={x}
                    y={chartH - 10}
                    textAnchor="middle"
                    className="fill-slate-400 font-mono text-[10px] tabular-nums"
                  >
                    {m.epoch}
                  </text>
                  <rect
                    x={x - innerW / (trainingHistory.length * 2)}
                    y={padT}
                    width={innerW / Math.max(1, trainingHistory.length)}
                    height={innerH}
                    fill="transparent"
                    className="cursor-crosshair"
                    onMouseEnter={() => setHoveredEpoch(m.epoch)}
                  />
                </g>
              );
            })}
          </svg>
        </div>

        {/* Chart 2: Validation BLEU-4 & Attention Entropy */}
        <div className="border border-slate-200 bg-white p-5">
          <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Validation BLEU-4 & Attention Entropy
              </h2>
              <p className="text-xs text-slate-500">
                Solid: BLEU-4 · Dashed: Mean Attention Entropy (sharpening)
              </p>
            </div>
            {activeMetric && (
              <div className="font-mono text-xs tabular-nums text-slate-700">
                Ep {activeMetric.epoch}: BLEU {(activeMetric.bleu4 * 100).toFixed(1)} · H{' '}
                {activeMetric.avgAttentionEntropy.toFixed(3)}
              </div>
            )}
          </div>

          <svg
            viewBox={`0 0 ${chartW} ${chartH}`}
            className="w-full select-none"
            onMouseLeave={() => setHoveredEpoch(null)}
          >
            {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
              const y = padT + frac * innerH;
              const pct = Math.round((1 - frac) * 100);
              return (
                <g key={`gb-${frac}`}>
                  <line x1={padL} y1={y} x2={chartW - padR} y2={y} stroke="#E2E8F0" strokeWidth={1} />
                  <text
                    x={padL - 8}
                    y={y + 3.5}
                    textAnchor="end"
                    className="fill-slate-400 font-mono text-[10px] tabular-nums"
                  >
                    {pct}
                  </text>
                </g>
              );
            })}

            <path d={bleuPath} fill="none" stroke="#059669" strokeWidth={2} />
            <path
              d={entropyPath}
              fill="none"
              stroke="#D97706"
              strokeWidth={2}
              strokeDasharray="5 4"
            />

            {trainingHistory.map((m, i) => {
              const x = getX(i);
              const isHover = hoveredEpoch === m.epoch;
              const yEnt = padT + innerH - (m.avgAttentionEntropy / entropyMax) * innerH;
              return (
                <g key={`pt-bleu-${m.epoch}`}>
                  {isHover && (
                    <line
                      x1={x}
                      y1={padT}
                      x2={x}
                      y2={chartH - padB}
                      stroke="#94A3B8"
                      strokeWidth={1}
                      strokeDasharray="2 2"
                    />
                  )}
                  <circle cx={x} cy={getBleuY(m.bleu4)} r={isHover ? 4.5 : 2.5} fill="#059669" />
                  <circle cx={x} cy={yEnt} r={isHover ? 4.5 : 2.5} fill="#D97706" />
                  <text
                    x={x}
                    y={chartH - 10}
                    textAnchor="middle"
                    className="fill-slate-400 font-mono text-[10px] tabular-nums"
                  >
                    {m.epoch}
                  </text>
                  <rect
                    x={x - innerW / (trainingHistory.length * 2)}
                    y={padT}
                    width={innerW / Math.max(1, trainingHistory.length)}
                    height={innerH}
                    fill="transparent"
                    className="cursor-crosshair"
                    onMouseEnter={() => setHoveredEpoch(m.epoch)}
                  />
                </g>
              );
            })}
          </svg>
        </div>
      </div>

      {/* Live Online Fine-Tuning Step Panel */}
      <section className="border border-slate-200 bg-white p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Online SGD Fine-Tuning Probe
            </h2>
            <p className="text-xs text-slate-500">
              Run real backpropagation updates on the live decoder output weights for a specific English–French pair and inspect the resulting cross-entropy loss reduction.
            </p>
          </div>
          <SlidersHorizontal className="h-4 w-4 text-slate-400" />
        </div>

        <form onSubmit={handleFineTune} className="grid grid-cols-1 gap-4 lg:grid-cols-[1fr_1fr_130px_auto] lg:items-end">
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-700">
              English Source Sentence
            </label>
            <input
              type="text"
              value={ftSource}
              onChange={(e) => setFtSource(e.target.value)}
              className="h-10 w-full border border-slate-200 bg-slate-50 px-3 text-sm text-slate-900 focus:border-[#2563EB] focus:bg-white focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-700">
              Target French Reference
            </label>
            <input
              type="text"
              value={ftTarget}
              onChange={(e) => setFtTarget(e.target.value)}
              className="h-10 w-full border border-slate-200 bg-slate-50 px-3 text-sm text-slate-900 focus:border-[#2563EB] focus:bg-white focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-700">
              SGD Steps ({ftSteps})
            </label>
            <input
              type="range"
              min={1}
              max={10}
              value={ftSteps}
              onChange={(e) => setFtSteps(Number(e.target.value))}
              className="h-10 w-full cursor-pointer accent-[#2563EB]"
            />
          </div>
          <button
            type="submit"
            disabled={ftLoading}
            className="h-10 bg-slate-900 px-4 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
          >
            {ftLoading ? 'Updating…' : 'Run Fine-Tune'}
          </button>
        </form>

        {ftError && <p className="mt-3 text-xs text-rose-600">{ftError}</p>}

        {ftResult && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-4 border-t border-slate-100 pt-3.5 text-xs">
            <div className="flex flex-wrap items-center gap-3 font-mono tabular-nums text-slate-700">
              <span>Loss before: {ftResult.lossBefore.toFixed(4)}</span>
              <span className="text-slate-300">→</span>
              <span className="font-semibold text-emerald-700">
                Loss after: {ftResult.lossAfter.toFixed(4)}
              </span>
              <span className="text-slate-300">·</span>
              <span>
                Δ = {(ftResult.lossAfter - ftResult.lossBefore).toFixed(4)} ({ftResult.stepsRun} steps)
              </span>
            </div>
            <button
              type="button"
              onClick={() => onLoadSentence(ftResult.source)}
              className="font-medium text-[#2563EB] hover:underline whitespace-nowrap"
            >
              Inspect updated heatmap →
            </button>
          </div>
        )}
      </section>

      {/* Searchable 12,500-Pair Parallel Corpus Explorer */}
      <section className="border border-slate-200 bg-white">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 p-5">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Parallel Corpus Explorer
            </h2>
            <p className="text-xs text-slate-500">
              Showing {corpusData?.filteredTotal.toLocaleString() ?? '…'} of{' '}
              {corpusData?.totalCorpusSize.toLocaleString() ?? '12,500'} sentence pairs. Click any row
              to visualize its attention matrix.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {/* Search Input */}
            <div className="relative">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setPage(1);
                }}
                placeholder="Search English or French…"
                className="h-9 w-56 border border-slate-200 bg-slate-50 pl-8 pr-3 text-xs text-slate-900 focus:border-[#2563EB] focus:bg-white focus:outline-none"
              />
            </div>

            {/* Split Filter */}
            <div className="flex items-center border border-slate-200 bg-slate-50 p-0.5">
              {(['all', 'train', 'val', 'test'] as const).map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => {
                    setSplitFilter(s);
                    setPage(1);
                  }}
                  className={`px-2.5 py-1 text-xs font-medium capitalize transition-colors whitespace-nowrap ${
                    splitFilter === s
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {s}
                </button>
              ))}
            </div>

            {/* Category Select */}
            <select
              value={categoryFilter}
              onChange={(e) => {
                setCategoryFilter(e.target.value);
                setPage(1);
              }}
              aria-label="Filter by linguistic category"
              className="h-9 border border-slate-200 bg-white px-2.5 text-xs text-slate-700 focus:border-[#2563EB] focus:outline-none"
            >
              {Object.entries(CATEGORY_LABELS).map(([k, label]) => (
                <option key={k} value={k}>
                  {label}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Table */}
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                <th className="py-2.5 pl-5 pr-3 font-medium">ID</th>
                <th className="px-3 py-2.5 font-medium">English Source</th>
                <th className="px-3 py-2.5 font-medium">French Reference</th>
                <th className="px-3 py-2.5 font-medium">Phenomenon · Split</th>
                <th className="py-2.5 pl-3 pr-5 text-right font-medium">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {loadingCorpus && !corpusData ? (
                <tr>
                  <td colSpan={5} className="py-8 text-center text-slate-500">
                    Loading parallel corpus…
                  </td>
                </tr>
              ) : corpusData && corpusData.items.length > 0 ? (
                corpusData.items.map((pair) => (
                  <tr
                    key={pair.id}
                    className="hover:bg-slate-50/80 transition-colors"
                  >
                    <td className="py-2.5 pl-5 pr-3 font-mono tabular-nums text-slate-400">
                      #{pair.id}
                    </td>
                    <td className="px-3 py-2.5 text-slate-900">{pair.source}</td>
                    <td className="px-3 py-2.5 text-slate-700">{pair.target}</td>
                    <td className="px-3 py-2.5 text-slate-500 whitespace-nowrap">
                      {CATEGORY_LABELS[pair.category] ?? pair.category} · {pair.split}
                    </td>
                    <td className="py-2.5 pl-3 pr-5 text-right whitespace-nowrap">
                      <button
                        type="button"
                        onClick={() => onLoadSentence(pair.source)}
                        className="font-medium text-[#2563EB] hover:underline"
                      >
                        Visualize
                      </button>
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={5} className="py-8 text-center text-slate-500">
                    No parallel pairs matched your filter criteria.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        {corpusData && (
          <div className="flex items-center justify-between border-t border-slate-200 px-5 py-3 text-xs text-slate-600">
            <span className="font-mono tabular-nums">
              Page {corpusData.page} of {corpusData.totalPages.toLocaleString()}
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={corpusData.page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex h-8 items-center gap-1 border border-slate-200 bg-white px-2.5 font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
                <span>Previous</span>
              </button>
              <button
                type="button"
                disabled={corpusData.page >= corpusData.totalPages}
                onClick={() => setPage((p) => Math.min(corpusData.totalPages, p + 1))}
                className="inline-flex h-8 items-center gap-1 border border-slate-200 bg-white px-2.5 font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
              >
                <span>Next</span>
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
