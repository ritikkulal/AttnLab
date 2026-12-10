export type AttentionScoringMode = 'bahdanau' | 'luong';

export interface SentencePair {
  id: number;
  source: string;
  target: string;
  category:
    | 'simple_clause'
    | 'adjective_inversion'
    | 'split_negation'
    | 'question_form'
    | 'clitic_pronoun'
    | 'prepositional'
    | 'temporal_adverb'
    | 'compound_sentence';
  split: 'train' | 'val' | 'test';
}

export interface EpochMetric {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  perplexity: number;
  bleu4: number;
  avgAttentionEntropy: number;
  learningRate: number;
  samplesProcessed: number;
  durationMs: number;
}

export interface ModelConfig {
  architecture: string;
  sourceLang: string;
  targetLang: string;
  encoderLayers: number;
  decoderLayers: number;
  numHeads: number;
  embeddingDim: number;
  hiddenDim: number;
  srcVocabSize: number;
  tgtVocabSize: number;
  totalParameters: number;
  corpusSize: number;
  trainSize: number;
  valSize: number;
  testSize: number;
  trainedAt: string;
}

export interface TokenCandidate {
  token: string;
  probability: number;
  logit: number;
}

export interface HeadMetrics {
  layer: number;
  head: number;
  role: string;
  entropy: number;
  peakConfidence: number;
  diagonalScore: number;
}

export interface TranslationResult {
  sourceSentence: string;
  translatedSentence: string;
  sourceTokens: string[];
  targetTokens: string[];
  /** Shape: [decoderLayers][numHeads][targetLen][sourceLen] */
  attention: number[][][][];
  /** Shape: [decoderLayers][numHeads][targetLen][sourceLen] pre-softmax energies */
  rawEnergies: number[][][][];
  /** Top-5 candidate tokens at each decoding step */
  stepCandidates: TokenCandidate[][];
  /** L2 norm of decoder hidden state at each layer and step: [decoderLayers][targetLen] */
  decoderHiddenNorms: number[][];
  /** Summary diagnostics for every (layer, head) pair */
  headMetrics: HeadMetrics[];
  scoringMode: AttentionScoringMode;
  temperature: number;
  inferenceTimeMs: number;
  oovTokens: string[];
}

export interface FineTuneResult {
  source: string;
  target: string;
  lossBefore: number;
  lossAfter: number;
  stepsRun: number;
  updatedTranslation: TranslationResult;
}

export interface ModelInfoResponse {
  config: ModelConfig;
  trainingHistory: EpochMetric[];
  headDescriptions: {
    layer: number;
    head: number;
    name: string;
    focus: string;
  }[];
  presets: {
    id: string;
    label: string;
    phenomenon: string;
    sentence: string;
    note: string;
  }[];
}
