import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { ArrowRight, Download, GitBranch, Grid2x2 } from 'lucide-react';
import { ApiReferenceView } from './components/ApiReferenceView';
import { AttentionHeatmap } from './components/AttentionHeatmap';
import { BipartiteAlignment } from './components/BipartiteAlignment';
import { DecoderStepDeck } from './components/DecoderStepDeck';
import { MultiHeadGrid } from './components/MultiHeadGrid';
import { TrainingCorpusView } from './components/TrainingCorpusView';
import {
  AttentionScoringMode,
  FineTuneResult,
  ModelInfoResponse,
  TranslationResult,
} from './nmt/types';
import {
  HeadSelection,
  HeatmapPalette,
  LayerSelection,
  selectAttentionMatrix,
} from './utils/colorScales';

type WorkspaceTab = 'heatmap' | 'grid' | 'training' | 'api';

const DEFAULT_SENTENCE = 'The student reads the blue book in the library.';

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('heatmap');

  // Model metadata & presets
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);

  // Translation input & inference parameters
  const [inputSentence, setInputSentence] = useState(DEFAULT_SENTENCE);
  const [scoringMode, setScoringMode] = useState<AttentionScoringMode>('bahdanau');
  const [temperature, setTemperature] = useState(1.0);
  const [translating, setTranslating] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<TranslationResult | null>(null);

  // Layer, Head & Visual Controls
  const [layerSel, setLayerSel] = useState<LayerSelection>(1);
  const [headSel, setHeadSel] = useState<HeadSelection>(1); // L2 Head 2 highlights syntactic reordering
  const [palette, setPalette] = useState<HeatmapPalette>('cobalt');
  const [showValues, setShowValues] = useState(true);
  const [highlightPeaks, setHighlightPeaks] = useState(true);
  const [canvasView, setCanvasView] = useState<'matrix' | 'bipartite'>('matrix');

  // Interactive probing & step-by-step playback
  const [activeStep, setActiveStep] = useState(0);
  const [hoveredCell, setHoveredCell] = useState<{ t: number; s: number } | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);

  const runTranslation = useCallback(
    async (
      sentence: string,
      mode: AttentionScoringMode = scoringMode,
      temp: number = temperature
    ) => {
      const trimmed = sentence.trim();
      if (!trimmed) {
        setErrorMsg('Please enter an English sentence to translate.');
        return;
      }
      setTranslating(true);
      setErrorMsg(null);
      setIsPlaying(false);
      try {
        const res = await fetch('/api/translate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            sentence: trimmed,
            scoringMode: mode,
            temperature: temp,
          }),
        });
        const data = await res.json();
        if (!res.ok) {
          setErrorMsg(data.error ?? 'Translation request failed.');
        } else {
          setResult(data as TranslationResult);
          setActiveStep(0);
          setHoveredCell(null);
        }
      } catch {
        setErrorMsg('Could not reach the translation inference API.');
      } finally {
        setTranslating(false);
      }
    },
    [scoringMode, temperature]
  );

  // Initial load: fetch model metadata and translate flagship example immediately
  useEffect(() => {
    fetch('/api/model/info')
      .then((r) => r.json())
      .then((data: ModelInfoResponse) => setModelInfo(data))
      .catch(() => {
        // fallback handled gracefully
      });

    runTranslation(DEFAULT_SENTENCE, 'bahdanau', 1.0);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Recompute attention when scoringMode or temperature changes on an active sentence
  const handleScoringChange = (nextMode: AttentionScoringMode) => {
    setScoringMode(nextMode);
    if (result?.sourceSentence) {
      runTranslation(result.sourceSentence, nextMode, temperature);
    }
  };

  const handleTemperatureCommit = (nextTemp: number) => {
    setTemperature(nextTemp);
    if (result?.sourceSentence) {
      runTranslation(result.sourceSentence, scoringMode, nextTemp);
    }
  };

  // Step-by-step decoding autoplay timer
  useEffect(() => {
    if (!isPlaying || !result) return;
    const total = result.targetTokens.length;
    if (total <= 1) {
      setIsPlaying(false);
      return;
    }
    const timer = window.setInterval(() => {
      setActiveStep((prev) => {
        if (prev + 1 >= total) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 850);
    return () => window.clearInterval(timer);
  }, [isPlaying, result]);

  // Extract 2D attention and energy matrices for active layer/head selection
  const activeMatrix = useMemo(() => {
    if (!result) return [];
    return selectAttentionMatrix(result.attention, layerSel, headSel);
  }, [result, layerSel, headSel]);

  const activeEnergyMatrix = useMemo(() => {
    if (!result) return [];
    return selectAttentionMatrix(result.rawEnergies, layerSel, headSel);
  }, [result, layerSel, headSel]);

  const activeHeadDescription = useMemo(() => {
    if (!modelInfo) return null;
    if (layerSel === 'mean' || headSel === 'mean' || headSel === 'max') {
      return {
        name: `${layerSel === 'mean' ? 'Layers 1–2 Mean' : `Layer ${layerSel + 1}`} · ${
          headSel === 'mean'
            ? 'All Heads Mean'
            : headSel === 'max'
            ? 'All Heads Max-Pool'
            : `Head ${headSel + 1}`
        }`,
        focus:
          headSel === 'max'
            ? 'Displays the strongest peak alignment weight across all 4 attention heads for every (y_t, x_s) pair.'
            : 'Averages attention distributions across the selected layers and heads to summarize aggregate source focus.',
      };
    }
    return (
      modelInfo.headDescriptions.find((d) => d.layer === layerSel && d.head === headSel) ?? null
    );
  }, [modelInfo, layerSel, headSel]);

  const activeHeadMetric = useMemo(() => {
    if (!result) return null;
    if (typeof layerSel === 'number' && typeof headSel === 'number') {
      return result.headMetrics.find((m) => m.layer === layerSel && m.head === headSel) ?? null;
    }
    // Compute aggregate metrics on activeMatrix
    const T = activeMatrix.length;
    const S = activeMatrix[0]?.length ?? 0;
    if (!T || !S) return null;
    let ent = 0;
    let peak = 0;
    let diag = 0;
    for (let t = 0; t < T; t++) {
      let rowE = 0;
      let rowM = 0;
      const dIdx = S > 1 ? Math.round((t / Math.max(1, T - 1)) * (S - 1)) : 0;
      let dBand = 0;
      for (let s = 0; s < S; s++) {
        const p = activeMatrix[t][s];
        if (p > 1e-7) rowE -= p * Math.log2(p);
        if (p > rowM) rowM = p;
        if (Math.abs(s - dIdx) <= 1) dBand += p;
      }
      ent += rowE;
      peak += rowM;
      diag += dBand;
    }
    return {
      entropy: ent / T,
      peakConfidence: peak / T,
      diagonalScore: diag / T,
    };
  }, [result, layerSel, headSel, activeMatrix]);

  const handleExportMatrix = () => {
    if (!result) return;
    const payload = {
      exportedAt: new Date().toISOString(),
      model: modelInfo?.config.architecture,
      selectedLayer: layerSel,
      selectedHead: headSel,
      activeMatrix,
      fullResult: result,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `attnlab-matrix-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleLoadSentenceFromCorpus = (sentence: string) => {
    setInputSentence(sentence);
    setActiveTab('heatmap');
    runTranslation(sentence, scoringMode, temperature);
  };

  const handleInspectHeadFromGrid = (layer: 0 | 1, head: 0 | 1 | 2 | 3) => {
    setLayerSel(layer);
    setHeadSel(head);
    setActiveTab('heatmap');
  };

  const handleFineTuneApplied = (ft: FineTuneResult) => {
    setInputSentence(ft.source);
    setResult(ft.updatedTranslation);
    setActiveStep(0);
  };

  const activeRowWeights = activeMatrix[hoveredCell ? hoveredCell.t : activeStep] ?? [];

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#0F172A]">
      {/* Top Bar Contract: Strict 3-Zone Single Row */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-8 px-6 py-3.5">
          {/* Zone 1: Single-element Brand Wordmark */}
          <button
            type="button"
            onClick={() => setActiveTab('heatmap')}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-[#2563EB]"
          >
            AttnLab
          </button>

          {/* Zone 2: 4 Single-Line Clean Text Nav Links */}
          <nav className="flex items-center gap-6 overflow-x-auto text-sm font-medium">
            {([
              ['heatmap', 'Heatmap'],
              ['grid', 'Multi-Head Grid'],
              ['training', 'Training & Corpus'],
              ['api', 'API Reference'],
            ] as const).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setActiveTab(key)}
                className={`relative py-1 whitespace-nowrap shrink-0 transition-colors focus-visible:outline-2 focus-visible:outline-[#2563EB] ${
                  activeTab === key
                    ? 'text-[#2563EB]'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {label}
                {activeTab === key && (
                  <span className="absolute inset-x-0 -bottom-[15px] h-[2px] bg-[#2563EB]" />
                )}
              </button>
            ))}
          </nav>

          {/* Zone 3: Single Primary Action */}
          <div className="shrink-0">
            <button
              type="button"
              onClick={handleExportMatrix}
              disabled={!result}
              className="inline-flex items-center gap-2 bg-slate-900 px-4 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Export Matrix</span>
            </button>
          </div>
        </div>
      </header>

      {/* Main Content Container */}
      <main className="mx-auto max-w-[1440px] px-6 py-6">
        {activeTab === 'heatmap' && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-[340px_1fr] lg:items-start">
            {/* LEFT CONTROL & PARAMETER COLUMN */}
            <aside className="space-y-5 border border-slate-200 bg-white p-5">
              {/* Source Sentence Form */}
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  runTranslation(inputSentence);
                }}
                className="space-y-3"
              >
                <div className="flex items-baseline justify-between">
                  <label
                    htmlFor="source-input"
                    className="text-xs font-semibold text-slate-900"
                  >
                    English Source Input
                  </label>
                  <span className="font-mono text-[11px] tabular-nums text-slate-400">
                    EN → FR
                  </span>
                </div>

                <textarea
                  id="source-input"
                  rows={3}
                  value={inputSentence}
                  onChange={(e) => setInputSentence(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey) {
                      e.preventDefault();
                      runTranslation(inputSentence);
                    }
                  }}
                  placeholder="Type an English sentence to translate…"
                  className="w-full resize-none border border-slate-200 bg-slate-50 p-3 text-sm leading-relaxed text-slate-900 focus:border-[#2563EB] focus:bg-white focus:outline-none"
                />

                {errorMsg && (
                  <p className="text-xs text-rose-600" role="alert">
                    {errorMsg}
                  </p>
                )}

                <button
                  type="submit"
                  disabled={translating}
                  className="inline-flex h-10 w-full items-center justify-center gap-2 bg-[#2563EB] px-4 text-xs font-semibold text-white hover:bg-[#1D4ED8] disabled:opacity-50 transition-colors"
                >
                  <span>{translating ? 'Translating…' : 'Translate & Compute Attention'}</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </form>

              {/* Curated Linguistic Examples */}
              <div className="border-t border-slate-200 pt-4">
                <div className="mb-2.5 flex items-baseline justify-between">
                  <span className="text-xs font-semibold text-slate-900">
                    Linguistic Test Cases
                  </span>
                  <span className="text-[11px] text-slate-400">Click to run</span>
                </div>
                <div className="divide-y divide-slate-100 border border-slate-200">
                  {(modelInfo?.presets ?? []).map((preset) => {
                    const isSelected = result?.sourceSentence === preset.sentence;
                    return (
                      <button
                        key={preset.id}
                        type="button"
                        onClick={() => {
                          setInputSentence(preset.sentence);
                          runTranslation(preset.sentence);
                        }}
                        className={`block w-full px-3 py-2.5 text-left transition-colors ${
                          isSelected ? 'bg-[#2563EB]/6' : 'bg-white hover:bg-slate-50'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span
                            className={`text-xs font-medium ${
                              isSelected ? 'text-[#2563EB]' : 'text-slate-900'
                            }`}
                          >
                            {preset.label}
                          </span>
                          <span className="text-[11px] text-slate-400 truncate">
                            {preset.phenomenon}
                          </span>
                        </div>
                        <div className="mt-0.5 truncate font-mono text-[11px] text-slate-500">
                          {preset.sentence}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Layer & Attention Head Controls */}
              <div className="space-y-4 border-t border-slate-200 pt-4">
                <div>
                  <div className="mb-2 flex items-baseline justify-between">
                    <span className="text-xs font-semibold text-slate-900">Decoder Layer</span>
                    <span className="font-mono text-[11px] text-slate-400">2-Layer GRU</span>
                  </div>
                  <div className="grid grid-cols-3 gap-1 bg-slate-100 p-1">
                    {([
                      [0, 'Layer 1'],
                      [1, 'Layer 2'],
                      ['mean', 'Mean'],
                    ] as const).map(([val, label]) => (
                      <button
                        key={String(val)}
                        type="button"
                        onClick={() => setLayerSel(val)}
                        className={`py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                          layerSel === val
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <div className="mb-2 flex items-baseline justify-between">
                    <span className="text-xs font-semibold text-slate-900">Attention Head</span>
                    <button
                      type="button"
                      onClick={() => setActiveTab('grid')}
                      className="text-[11px] font-medium text-[#2563EB] hover:underline"
                    >
                      Compare all 8
                    </button>
                  </div>
                  <div className="grid grid-cols-3 gap-1 bg-slate-100 p-1">
                    {([
                      [0, 'Head 1'],
                      [1, 'Head 2'],
                      [2, 'Head 3'],
                      [3, 'Head 4'],
                      ['mean', 'Mean'],
                      ['max', 'Max'],
                    ] as const).map(([val, label]) => (
                      <button
                        key={String(val)}
                        type="button"
                        onClick={() => setHeadSel(val)}
                        className={`py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                          headSel === val
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Scoring Mechanism */}
                <div>
                  <div className="mb-2 flex items-baseline justify-between">
                    <span className="text-xs font-semibold text-slate-900">
                      Attention Energy Function
                    </span>
                  </div>
                  <div className="grid grid-cols-2 gap-1 bg-slate-100 p-1">
                    <button
                      type="button"
                      onClick={() => handleScoringChange('bahdanau')}
                      className={`py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                        scoringMode === 'bahdanau'
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      Bahdanau (Additive)
                    </button>
                    <button
                      type="button"
                      onClick={() => handleScoringChange('luong')}
                      className={`py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                        scoringMode === 'luong'
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      Luong (Scaled-Dot)
                    </button>
                  </div>
                </div>

                {/* Softmax Temperature Scrubber */}
                <div>
                  <div className="mb-1.5 flex items-baseline justify-between text-xs">
                    <label htmlFor="temp-slider" className="font-semibold text-slate-900">
                      Softmax Temperature
                    </label>
                    <span className="font-mono tabular-nums text-slate-700">
                      τ = {temperature.toFixed(2)}
                    </span>
                  </div>
                  <input
                    id="temp-slider"
                    type="range"
                    min={0.4}
                    max={2.0}
                    step={0.05}
                    value={temperature}
                    onChange={(e) => setTemperature(Number(e.target.value))}
                    onMouseUp={(e) => handleTemperatureCommit(Number((e.target as HTMLInputElement).value))}
                    onTouchEnd={(e) => handleTemperatureCommit(Number((e.target as HTMLInputElement).value))}
                    onKeyUp={(e) => handleTemperatureCommit(Number((e.target as HTMLInputElement).value))}
                    className="h-1.5 w-full cursor-pointer accent-[#2563EB]"
                  />
                  <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-400">
                    <span>0.40 (Sharp)</span>
                    <span>1.00</span>
                    <span>2.00 (Diffuse)</span>
                  </div>
                </div>

                {/* Palette & Display Options */}
                <div className="space-y-2.5 border-t border-slate-100 pt-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium text-slate-700">Color Scale</span>
                    <div className="flex items-center gap-1 bg-slate-100 p-0.5">
                      {(['cobalt', 'viridis', 'thermal'] as const).map((p) => (
                        <button
                          key={p}
                          type="button"
                          onClick={() => setPalette(p)}
                          className={`px-2 py-1 text-[11px] font-medium capitalize transition-colors ${
                            palette === p
                              ? 'bg-white text-slate-900 shadow-xs'
                              : 'text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          {p}
                        </button>
                      ))}
                    </div>
                  </div>

                  <label className="flex cursor-pointer items-center justify-between text-xs text-slate-700">
                    <span>Numeric weight overlays</span>
                    <input
                      type="checkbox"
                      checked={showValues}
                      onChange={(e) => setShowValues(e.target.checked)}
                      className="h-4 w-4 accent-[#2563EB]"
                    />
                  </label>

                  <label className="flex cursor-pointer items-center justify-between text-xs text-slate-700">
                    <span>Outline row peak alignment</span>
                    <input
                      type="checkbox"
                      checked={highlightPeaks}
                      onChange={(e) => setHighlightPeaks(e.target.checked)}
                      className="h-4 w-4 accent-[#2563EB]"
                    />
                  </label>
                </div>
              </div>
            </aside>

            {/* MAIN VISUALIZATION CANVAS STAGE */}
            <div className="space-y-5 min-w-0">
              {/* Interactive Source <-> Target Token Alignment Strip */}
              <section className="border border-slate-200 bg-white p-5">
                <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-100 pb-3">
                  <div>
                    <h1 className="text-lg font-semibold tracking-tight text-slate-900">
                      {result ? result.translatedSentence : 'Neural Machine Translation Output'}
                    </h1>
                    {result && (
                      <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                        <span>{modelInfo?.config.architecture ?? '2-Layer Bi-GRU Seq2Seq'}</span>
                        <span aria-hidden="true">·</span>
                        <span className="font-mono tabular-nums">
                          {result.inferenceTimeMs.toFixed(1)} ms
                        </span>
                        {result.oovTokens.length > 0 && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span>
                              Pointer-copied OOV: {result.oovTokens.join(', ')}
                            </span>
                          </>
                        )}
                      </div>
                    )}
                  </div>

                  {/* Matrix vs Bipartite View Switch */}
                  <div className="flex items-center gap-1 bg-slate-100 p-1">
                    <button
                      type="button"
                      onClick={() => setCanvasView('matrix')}
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                        canvasView === 'matrix'
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      <Grid2x2 className="h-3.5 w-3.5" />
                      <span>Matrix Heatmap</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setCanvasView('bipartite')}
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                        canvasView === 'bipartite'
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      <GitBranch className="h-3.5 w-3.5" />
                      <span>Alignment Flow</span>
                    </button>
                  </div>
                </div>

                {/* Interactive Token-Level Inline Highlighting */}
                {result && (
                  <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
                    <div>
                      <div className="mb-1.5 text-[11px] font-medium text-slate-500">
                        Source Tokens (shaded by α for active French token)
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {result.sourceTokens.map((tok, s) => {
                          const w = activeRowWeights[s] ?? 0;
                          const alphaBg = Math.min(0.88, Math.max(0.04, w * 0.92));
                          return (
                            <span
                              key={`inline-src-${s}`}
                              style={{
                                backgroundColor: `rgba(37, 99, 235, ${alphaBg})`,
                                color: alphaBg > 0.45 ? '#FFFFFF' : '#0F172A',
                              }}
                              className="inline-flex items-baseline gap-1 px-2 py-1 font-mono text-xs transition-colors"
                              title={`x[${s}] "${tok}": α = ${w.toFixed(4)}`}
                            >
                              <span>{tok}</span>
                              <span
                                className={`text-[10px] tabular-nums ${
                                  alphaBg > 0.45 ? 'text-blue-100' : 'text-slate-500'
                                }`}
                              >
                                {w.toFixed(2)}
                              </span>
                            </span>
                          );
                        })}
                      </div>
                    </div>

                    <div>
                      <div className="mb-1.5 text-[11px] font-medium text-slate-500">
                        Target French Tokens (hover or click to inspect alignment)
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {result.targetTokens.map((tok, t) => {
                          const isActive = (hoveredCell ? hoveredCell.t : activeStep) === t;
                          return (
                            <button
                              key={`inline-tgt-${t}`}
                              type="button"
                              onMouseEnter={() => setHoveredCell({ t, s: 0 })}
                              onMouseLeave={() => setHoveredCell(null)}
                              onClick={() => {
                                setActiveStep(t);
                                setIsPlaying(false);
                              }}
                              className={`px-2 py-1 font-mono text-xs transition-colors border ${
                                isActive
                                  ? 'border-[#2563EB] bg-[#2563EB] text-white font-semibold'
                                  : 'border-slate-200 bg-slate-50 text-slate-800 hover:border-slate-400'
                              }`}
                            >
                              {tok}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                )}
              </section>

              {/* Primary Heatmap / Bipartite Canvas Stage */}
              <section className="border border-slate-200 bg-white p-5">
                {/* Active Head Context Strip */}
                {activeHeadDescription && (
                  <div className="mb-4 flex flex-wrap items-baseline justify-between gap-3 border-b border-slate-100 pb-3">
                    <div>
                      <span className="text-sm font-semibold text-slate-900">
                        {activeHeadDescription.name}
                      </span>
                      <span className="mx-2 text-slate-300" aria-hidden="true">
                        ·
                      </span>
                      <span className="text-xs text-slate-600">
                        {activeHeadDescription.focus}
                      </span>
                    </div>
                    {activeHeadMetric && (
                      <div className="flex items-center gap-3 font-mono text-xs tabular-nums text-slate-500 whitespace-nowrap">
                        <span>Entropy {activeHeadMetric.entropy.toFixed(2)} b</span>
                        <span aria-hidden="true">·</span>
                        <span>Peak {(activeHeadMetric.peakConfidence * 100).toFixed(0)}%</span>
                        <span aria-hidden="true">·</span>
                        <span>Diag {(activeHeadMetric.diagonalScore * 100).toFixed(0)}%</span>
                      </div>
                    )}
                  </div>
                )}

                {canvasView === 'matrix' ? (
                  <AttentionHeatmap
                    sourceTokens={result?.sourceTokens ?? []}
                    targetTokens={result?.targetTokens ?? []}
                    matrix={activeMatrix}
                    energyMatrix={activeEnergyMatrix}
                    palette={palette}
                    showValues={showValues}
                    highlightPeaks={highlightPeaks}
                    activeStep={activeStep}
                    hoveredCell={hoveredCell}
                    onHoverCell={setHoveredCell}
                    onSelectStep={(t) => {
                      setActiveStep(t);
                      setIsPlaying(false);
                    }}
                  />
                ) : (
                  <BipartiteAlignment
                    sourceTokens={result?.sourceTokens ?? []}
                    targetTokens={result?.targetTokens ?? []}
                    matrix={activeMatrix}
                    activeStep={activeStep}
                    onSelectStep={(t) => {
                      setActiveStep(t);
                      setIsPlaying(false);
                    }}
                  />
                )}
              </section>

              {/* Step-by-Step Autoregressive Decoder Deck */}
              {result && (
                <DecoderStepDeck
                  sourceTokens={result.sourceTokens}
                  targetTokens={result.targetTokens}
                  activeRowWeights={activeMatrix[activeStep] ?? []}
                  stepCandidates={result.stepCandidates}
                  decoderHiddenNorms={result.decoderHiddenNorms}
                  activeStep={activeStep}
                  isPlaying={isPlaying}
                  onStepChange={(t) => {
                    setActiveStep(t);
                    setIsPlaying(false);
                  }}
                  onTogglePlay={() => {
                    if (result && activeStep >= result.targetTokens.length - 1) {
                      setActiveStep(0);
                    }
                    setIsPlaying((p) => !p);
                  }}
                  onReset={() => {
                    setIsPlaying(false);
                    setActiveStep(0);
                  }}
                />
              )}
            </div>
          </div>
        )}

        {activeTab === 'grid' && (
          <MultiHeadGrid
            result={result}
            headDescriptions={modelInfo?.headDescriptions ?? []}
            palette={palette}
            onInspectHead={handleInspectHeadFromGrid}
          />
        )}

        {activeTab === 'training' && (
          <TrainingCorpusView
            config={modelInfo?.config ?? null}
            trainingHistory={modelInfo?.trainingHistory ?? []}
            onLoadSentence={handleLoadSentenceFromCorpus}
            onFineTuneApplied={handleFineTuneApplied}
          />
        )}

        {activeTab === 'api' && <ApiReferenceView />}
      </main>
    </div>
  );
}
