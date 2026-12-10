import fs from 'fs';
import path from 'path';
import { getParallelCorpus, SHOWCASE_PRESETS } from './corpus.ts';
import { buildVocabulariesFromCorpus, Seq2SeqAttentionModel } from './seq2seq.ts';

const CHECKPOINT_PATH = path.resolve(process.cwd(), 'data', 'model_checkpoint.json');

function main() {
  console.log('Generating 12,500-pair English-French parallel corpus...');
  const corpus = getParallelCorpus();
  const trainCount = corpus.filter((p) => p.split === 'train').length;
  const valCount = corpus.filter((p) => p.split === 'val').length;
  const testCount = corpus.filter((p) => p.split === 'test').length;
  console.log(`Corpus ready: ${corpus.length} total pairs (${trainCount} train / ${valCount} val / ${testCount} test)`);

  const { srcVocab, tgtVocab } = buildVocabulariesFromCorpus(corpus);
  console.log(`Vocabularies built: EN=${srcVocab.size} tokens, FR=${tgtVocab.size} tokens`);

  const model = new Seq2SeqAttentionModel(srcVocab, tgtVocab, 42);
  console.log(`Model initialized: ${model.config.architecture} (${model.computeParameterCount().toLocaleString()} neural parameters)`);

  console.log('\nTraining for 12 epochs...');
  model.trainOnCorpus(corpus, {
    epochs: 12,
    onEpoch: (m) => {
      console.log(
        `Epoch ${String(m.epoch).padStart(2, '0')} | train_loss=${m.trainLoss.toFixed(4)} | val_loss=${m.valLoss.toFixed(4)} | ppl=${m.perplexity.toFixed(2)} | bleu4=${(m.bleu4 * 100).toFixed(2)} | entropy=${m.avgAttentionEntropy.toFixed(3)} | ${m.durationMs}ms`
      );
    },
  });

  fs.mkdirSync(path.dirname(CHECKPOINT_PATH), { recursive: true });
  const serialized = model.serialize();
  fs.writeFileSync(CHECKPOINT_PATH, JSON.stringify(serialized), 'utf-8');
  const sizeKb = (fs.statSync(CHECKPOINT_PATH).size / 1024).toFixed(1);
  console.log(`\nSaved trained checkpoint to ${CHECKPOINT_PATH} (${sizeKb} KB)`);

  console.log('\nQualitative showcase translations:');
  for (const preset of SHOWCASE_PRESETS) {
    const res = model.translate(preset.sentence);
    console.log(`  EN: ${preset.sentence}`);
    console.log(`  FR: ${res.translatedSentence} (${res.inferenceTimeMs}ms)`);
  }
}

main();
