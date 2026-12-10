import express from 'express';
import fs from 'fs';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import { getParallelCorpus, SHOWCASE_PRESETS } from './src/nmt/corpus.ts';
import {
  buildVocabulariesFromCorpus,
  HEAD_DESCRIPTIONS,
  Seq2SeqAttentionModel,
  SerializedCheckpoint,
} from './src/nmt/seq2seq.ts';
import { AttentionScoringMode } from './src/nmt/types.ts';

const PORT = Number(process.env.PORT) || 3000;
const CHECKPOINT_PATH = path.resolve(process.cwd(), 'data', 'model_checkpoint.json');

function loadOrTrainModel(): Seq2SeqAttentionModel {
  if (fs.existsSync(CHECKPOINT_PATH)) {
    const raw = fs.readFileSync(CHECKPOINT_PATH, 'utf-8');
    const data = JSON.parse(raw) as SerializedCheckpoint;
    return Seq2SeqAttentionModel.deserialize(data);
  }

  // Fallback: train on the 12,500-pair corpus if checkpoint is absent
  const corpus = getParallelCorpus();
  const { srcVocab, tgtVocab } = buildVocabulariesFromCorpus(corpus);
  const model = new Seq2SeqAttentionModel(srcVocab, tgtVocab, 42);
  model.trainOnCorpus(corpus, { epochs: 12 });
  fs.mkdirSync(path.dirname(CHECKPOINT_PATH), { recursive: true });
  fs.writeFileSync(CHECKPOINT_PATH, JSON.stringify(model.serialize()), 'utf-8');
  return model;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '256kb' }));

  const corpus = getParallelCorpus();
  const model = loadOrTrainModel();

  const categoryCounts: Record<string, number> = {};
  for (const pair of corpus) {
    categoryCounts[pair.category] = (categoryCounts[pair.category] ?? 0) + 1;
  }

  // Health endpoint
  app.get('/api/health', (_req, res) => {
    res.json({
      status: 'ok',
      corpusSize: corpus.length,
      architecture: model.config.architecture,
      parameters: model.config.totalParameters,
    });
  });

  // Model metadata, architecture specs, and 12-epoch training metrics
  app.get('/api/model/info', (_req, res) => {
    res.json({
      config: model.config,
      trainingHistory: model.trainingHistory,
      headDescriptions: HEAD_DESCRIPTIONS,
      presets: SHOWCASE_PRESETS,
    });
  });

  // Translation & full [layers][heads][tgtLen][srcLen] attention extraction endpoint
  app.post('/api/translate', (req, res) => {
    const body = req.body as {
      sentence?: unknown;
      scoringMode?: unknown;
      temperature?: unknown;
      beamWidth?: unknown;
    };

    if (typeof body?.sentence !== 'string') {
      res.status(400).json({ error: 'Field "sentence" must be a non-empty string.' });
      return;
    }

    const sentence = body.sentence.trim();
    if (sentence.length === 0) {
      res.status(400).json({ error: 'Please enter an English sentence to translate.' });
      return;
    }
    if (sentence.length > 240) {
      res.status(400).json({ error: 'Input sentence exceeds the 240-character limit.' });
      return;
    }

    const scoringMode: AttentionScoringMode =
      body.scoringMode === 'luong' ? 'luong' : 'bahdanau';
    const rawTemp = typeof body.temperature === 'number' ? body.temperature : 1.0;
    const temperature = Number.isFinite(rawTemp) ? Math.min(2.5, Math.max(0.25, rawTemp)) : 1.0;
    const rawBeam = typeof body.beamWidth === 'number' ? Math.round(body.beamWidth) : 8;
    const beamWidth = Number.isFinite(rawBeam) ? Math.min(10, Math.max(1, rawBeam)) : 8;

    try {
      const result = model.translate(sentence, { scoringMode, temperature, beamWidth });
      res.json(result);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Inference failed unexpectedly.',
      });
    }
  });

  // Paginated & searchable access to all 12,500 parallel corpus pairs
  app.get('/api/corpus', (req, res) => {
    const q = typeof req.query.q === 'string' ? req.query.q.trim().toLowerCase() : '';
    const split = typeof req.query.split === 'string' ? req.query.split : 'all';
    const category = typeof req.query.category === 'string' ? req.query.category : 'all';
    const page = Math.max(1, Number.parseInt(String(req.query.page ?? '1'), 10) || 1);
    const limit = Math.min(100, Math.max(5, Number.parseInt(String(req.query.limit ?? '20'), 10) || 20));

    const filtered = corpus.filter((item) => {
      if (split !== 'all' && item.split !== split) return false;
      if (category !== 'all' && item.category !== category) return false;
      if (
        q &&
        !item.source.toLowerCase().includes(q) &&
        !item.target.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });

    const total = filtered.length;
    const totalPages = Math.max(1, Math.ceil(total / limit));
    const safePage = Math.min(page, totalPages);
    const start = (safePage - 1) * limit;
    const items = filtered.slice(start, start + limit);

    res.json({
      totalCorpusSize: corpus.length,
      filteredTotal: total,
      page: safePage,
      limit,
      totalPages,
      categoryCounts,
      items,
    });
  });

  // Interactive online SGD fine-tuning on a single (English, French) pair
  app.post('/api/model/finetune', (req, res) => {
    const body = req.body as {
      source?: unknown;
      target?: unknown;
      steps?: unknown;
    };

    if (typeof body?.source !== 'string' || typeof body?.target !== 'string') {
      res.status(400).json({ error: 'Both "source" (English) and "target" (French) strings are required.' });
      return;
    }

    const source = body.source.trim();
    const target = body.target.trim();
    if (!source || !target || source.length > 200 || target.length > 200) {
      res.status(400).json({ error: 'Source and target must be between 1 and 200 characters.' });
      return;
    }

    const rawSteps = typeof body.steps === 'number' ? Math.round(body.steps) : 5;
    const steps = Math.min(12, Math.max(1, Number.isFinite(rawSteps) ? rawSteps : 5));

    try {
      const result = model.fineTunePair(source, target, steps);
      res.json(result);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Fine-tuning step failed.',
      });
    }
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (isProd) {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`AttnLab NMT API & Visualizer listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
