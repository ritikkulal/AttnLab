import { SentencePair } from './types.ts';

interface SubjectEntry {
  en: string;
  fr: string;
  person: '1s' | '2s' | '3s' | '1p' | '2p' | '3p';
  vowelStart?: boolean;
}

interface VerbEntry {
  enBase: string;
  en3s: string;
  enPast: string;
  frPres: Record<'1s' | '2s' | '3s' | '1p' | '2p' | '3p', string>;
  frPastPart: string;
  frVowelStart?: boolean;
  takesObject: 'noun' | 'person' | 'any';
}

interface NounEntry {
  enSg: string;
  enPl: string;
  frSg: string;
  frPl: string;
  gender: 'm' | 'f';
  vowelStart?: boolean;
  animate?: boolean;
}

interface AdjEntry {
  en: string;
  frMs: string;
  frFs: string;
  frMp: string;
  frFp: string;
  preNominal?: boolean; // e.g., petit, grand, vieux, nouveau
}

interface LocationEntry {
  en: string;
  fr: string;
}

interface TimeAdverbEntry {
  en: string;
  fr: string;
}

const SUBJECTS: SubjectEntry[] = [
  { en: 'I', fr: 'je', person: '1s' },
  { en: 'you', fr: 'tu', person: '2s' },
  { en: 'he', fr: 'il', person: '3s' },
  { en: 'she', fr: 'elle', person: '3s' },
  { en: 'we', fr: 'nous', person: '1p' },
  { en: 'they', fr: 'ils', person: '3p' },
  { en: 'the student', fr: "l'étudiant", person: '3s' },
  { en: 'the teacher', fr: 'le professeur', person: '3s' },
  { en: 'the engineer', fr: "l'ingénieur", person: '3s' },
  { en: 'the doctor', fr: 'le médecin', person: '3s' },
  { en: 'the artist', fr: "l'artiste", person: '3s' },
  { en: 'the scientist', fr: 'le scientifique', person: '3s' },
  { en: 'my friend', fr: 'mon ami', person: '3s' },
  { en: 'the child', fr: "l'enfant", person: '3s' },
  { en: 'the traveler', fr: 'le voyageur', person: '3s' },
  { en: 'the musician', fr: 'le musicien', person: '3s' },
  { en: 'the students', fr: 'les étudiants', person: '3p' },
  { en: 'the engineers', fr: 'les ingénieurs', person: '3p' },
];

const VERBS: VerbEntry[] = [
  {
    enBase: 'see',
    en3s: 'sees',
    enPast: 'saw',
    frPres: { '1s': 'vois', '2s': 'vois', '3s': 'voit', '1p': 'voyons', '2p': 'voyez', '3p': 'voient' },
    frPastPart: 'vu',
    takesObject: 'any',
  },
  {
    enBase: 'like',
    en3s: 'likes',
    enPast: 'liked',
    frPres: { '1s': 'aime', '2s': 'aimes', '3s': 'aime', '1p': 'aimons', '2p': 'aimez', '3p': 'aiment' },
    frPastPart: 'aimé',
    frVowelStart: true,
    takesObject: 'any',
  },
  {
    enBase: 'read',
    en3s: 'reads',
    enPast: 'read',
    frPres: { '1s': 'lis', '2s': 'lis', '3s': 'lit', '1p': 'lisons', '2p': 'lisez', '3p': 'lisent' },
    frPastPart: 'lu',
    takesObject: 'noun',
  },
  {
    enBase: 'buy',
    en3s: 'buys',
    enPast: 'bought',
    frPres: { '1s': 'achète', '2s': 'achètes', '3s': 'achète', '1p': 'achetons', '2p': 'achetez', '3p': 'achètent' },
    frPastPart: 'acheté',
    frVowelStart: true,
    takesObject: 'noun',
  },
  {
    enBase: 'study',
    en3s: 'studies',
    enPast: 'studied',
    frPres: { '1s': 'étudie', '2s': 'étudies', '3s': 'étudie', '1p': 'étudions', '2p': 'étudiez', '3p': 'étudient' },
    frPastPart: 'étudié',
    frVowelStart: true,
    takesObject: 'noun',
  },
  {
    enBase: 'find',
    en3s: 'finds',
    enPast: 'found',
    frPres: { '1s': 'trouve', '2s': 'trouves', '3s': 'trouve', '1p': 'trouvons', '2p': 'trouvez', '3p': 'trouvent' },
    frPastPart: 'trouvé',
    takesObject: 'any',
  },
  {
    enBase: 'build',
    en3s: 'builds',
    enPast: 'built',
    frPres: { '1s': 'construis', '2s': 'construis', '3s': 'construit', '1p': 'construisons', '2p': 'construisez', '3p': 'construisent' },
    frPastPart: 'construit',
    takesObject: 'noun',
  },
  {
    enBase: 'translate',
    en3s: 'translates',
    enPast: 'translated',
    frPres: { '1s': 'traduis', '2s': 'traduis', '3s': 'traduit', '1p': 'traduisons', '2p': 'traduisez', '3p': 'traduisent' },
    frPastPart: 'traduit',
    takesObject: 'noun',
  },
  {
    enBase: 'watch',
    en3s: 'watches',
    enPast: 'watched',
    frPres: { '1s': 'regarde', '2s': 'regardes', '3s': 'regarde', '1p': 'regardons', '2p': 'regardez', '3p': 'regardent' },
    frPastPart: 'regardé',
    takesObject: 'any',
  },
  {
    enBase: 'understand',
    en3s: 'understands',
    enPast: 'understood',
    frPres: { '1s': 'comprends', '2s': 'comprends', '3s': 'comprend', '1p': 'comprenons', '2p': 'comprenez', '3p': 'comprennent' },
    frPastPart: 'compris',
    takesObject: 'any',
  },
  {
    enBase: 'write',
    en3s: 'writes',
    enPast: 'wrote',
    frPres: { '1s': 'écris', '2s': 'écris', '3s': 'écrit', '1p': 'écrivons', '2p': 'écrivez', '3p': 'écrivent' },
    frPastPart: 'écrit',
    frVowelStart: true,
    takesObject: 'noun',
  },
  {
    enBase: 'help',
    en3s: 'helps',
    enPast: 'helped',
    frPres: { '1s': 'aide', '2s': 'aides', '3s': 'aide', '1p': 'aidons', '2p': 'aidez', '3p': 'aident' },
    frPastPart: 'aidé',
    frVowelStart: true,
    takesObject: 'person',
  },
  {
    enBase: 'know',
    en3s: 'knows',
    enPast: 'knew',
    frPres: { '1s': 'connais', '2s': 'connais', '3s': 'connaît', '1p': 'connaissons', '2p': 'connaissez', '3p': 'connaissent' },
    frPastPart: 'connu',
    takesObject: 'any',
  },
  {
    enBase: 'visit',
    en3s: 'visits',
    enPast: 'visited',
    frPres: { '1s': 'visite', '2s': 'visites', '3s': 'visite', '1p': 'visitons', '2p': 'visitez', '3p': 'visitent' },
    frPastPart: 'visité',
    takesObject: 'noun',
  },
  {
    enBase: 'choose',
    en3s: 'chooses',
    enPast: 'chose',
    frPres: { '1s': 'choisis', '2s': 'choisis', '3s': 'choisit', '1p': 'choisissons', '2p': 'choisissez', '3p': 'choisissent' },
    frPastPart: 'choisi',
    takesObject: 'noun',
  },
  {
    enBase: 'prefer',
    en3s: 'prefers',
    enPast: 'preferred',
    frPres: { '1s': 'préfère', '2s': 'préfères', '3s': 'préfère', '1p': 'préférons', '2p': 'préférez', '3p': 'préfèrent' },
    frPastPart: 'préféré',
    takesObject: 'noun',
  },
];

const NOUNS: NounEntry[] = [
  { enSg: 'book', enPl: 'books', frSg: 'livre', frPl: 'livres', gender: 'm' },
  { enSg: 'car', enPl: 'cars', frSg: 'voiture', frPl: 'voitures', gender: 'f' },
  { enSg: 'house', enPl: 'houses', frSg: 'maison', frPl: 'maisons', gender: 'f' },
  { enSg: 'model', enPl: 'models', frSg: 'modèle', frPl: 'modèles', gender: 'm' },
  { enSg: 'sentence', enPl: 'sentences', frSg: 'phrase', frPl: 'phrases', gender: 'f' },
  { enSg: 'letter', enPl: 'letters', frSg: 'lettre', frPl: 'lettres', gender: 'f' },
  { enSg: 'bridge', enPl: 'bridges', frSg: 'pont', frPl: 'ponts', gender: 'm' },
  { enSg: 'garden', enPl: 'gardens', frSg: 'jardin', frPl: 'jardins', gender: 'm' },
  { enSg: 'window', enPl: 'windows', frSg: 'fenêtre', frPl: 'fenêtres', gender: 'f' },
  { enSg: 'table', enPl: 'tables', frSg: 'table', frPl: 'tables', gender: 'f' },
  { enSg: 'movie', enPl: 'movies', frSg: 'film', frPl: 'films', gender: 'm' },
  { enSg: 'article', enPl: 'articles', frSg: 'article', frPl: 'articles', gender: 'm', vowelStart: true },
  { enSg: 'computer', enPl: 'computers', frSg: 'ordinateur', frPl: 'ordinateurs', gender: 'm', vowelStart: true },
  { enSg: 'language', enPl: 'languages', frSg: 'langue', frPl: 'langues', gender: 'f' },
  { enSg: 'network', enPl: 'networks', frSg: 'réseau', frPl: 'réseaux', gender: 'm' },
  { enSg: 'museum', enPl: 'museums', frSg: 'musée', frPl: 'musées', gender: 'm' },
  { enSg: 'train', enPl: 'trains', frSg: 'train', frPl: 'trains', gender: 'm' },
  { enSg: 'river', enPl: 'rivers', frSg: 'rivière', frPl: 'rivières', gender: 'f' },
  { enSg: 'city', enPl: 'cities', frSg: 'ville', frPl: 'villes', gender: 'f' },
  { enSg: 'painting', enPl: 'paintings', frSg: 'tableau', frPl: 'tableaux', gender: 'm' },
  { enSg: 'song', enPl: 'songs', frSg: 'chanson', frPl: 'chansons', gender: 'f' },
  { enSg: 'report', enPl: 'reports', frSg: 'rapport', frPl: 'rapports', gender: 'm' },
  { enSg: 'story', enPl: 'stories', frSg: 'histoire', frPl: 'histoires', gender: 'f', vowelStart: true },
  { enSg: 'machine', enPl: 'machines', frSg: 'machine', frPl: 'machines', gender: 'f' },
  { enSg: 'flower', enPl: 'flowers', frSg: 'fleur', frPl: 'fleurs', gender: 'f' },
  { enSg: 'mountain', enPl: 'mountains', frSg: 'montagne', frPl: 'montagnes', gender: 'f' },
  { enSg: 'clock', enPl: 'clocks', frSg: 'horloge', frPl: 'horloges', gender: 'f', vowelStart: true },
  { enSg: 'apple', enPl: 'apples', frSg: 'pomme', frPl: 'pommes', gender: 'f' },
  { enSg: 'dog', enPl: 'dogs', frSg: 'chien', frPl: 'chiens', gender: 'm', animate: true },
  { enSg: 'cat', enPl: 'cats', frSg: 'chat', frPl: 'chats', gender: 'm', animate: true },
];

const ADJECTIVES: AdjEntry[] = [
  { en: 'red', frMs: 'rouge', frFs: 'rouge', frMp: 'rouges', frFp: 'rouges' },
  { en: 'blue', frMs: 'bleu', frFs: 'bleue', frMp: 'bleus', frFp: 'bleues' },
  { en: 'green', frMs: 'vert', frFs: 'verte', frMp: 'verts', frFp: 'vertes' },
  { en: 'black', frMs: 'noir', frFs: 'noire', frMp: 'noirs', frFp: 'noires' },
  { en: 'white', frMs: 'blanc', frFs: 'blanche', frMp: 'blancs', frFp: 'blanches' },
  { en: 'fast', frMs: 'rapide', frFs: 'rapide', frMp: 'rapides', frFp: 'rapides' },
  { en: 'modern', frMs: 'moderne', frFs: 'moderne', frMp: 'modernes', frFp: 'modernes' },
  { en: 'simple', frMs: 'simple', frFs: 'simple', frMp: 'simples', frFp: 'simples' },
  { en: 'complex', frMs: 'complexe', frFs: 'complexe', frMp: 'complexes', frFp: 'complexes' },
  { en: 'ancient', frMs: 'ancien', frFs: 'ancienne', frMp: 'anciens', frFp: 'anciennes' },
  { en: 'bright', frMs: 'lumineux', frFs: 'lumineuse', frMp: 'lumineux', frFp: 'lumineuses' },
  { en: 'quiet', frMs: 'calme', frFs: 'calme', frMp: 'calmes', frFp: 'calmes' },
  { en: 'deep', frMs: 'profond', frFs: 'profonde', frMp: 'profonds', frFp: 'profondes' },
  { en: 'useful', frMs: 'utile', frFs: 'utile', frMp: 'utiles', frFp: 'utiles' },
  { en: 'important', frMs: 'important', frFs: 'importante', frMp: 'importants', frFp: 'importantes' },
  { en: 'French', frMs: 'français', frFs: 'française', frMp: 'français', frFp: 'françaises' },
  { en: 'English', frMs: 'anglais', frFs: 'anglaise', frMp: 'anglais', frFp: 'anglaises' },
  { en: 'small', frMs: 'petit', frFs: 'petite', frMp: 'petits', frFp: 'petites', preNominal: true },
  { en: 'large', frMs: 'grand', frFs: 'grande', frMp: 'grands', frFp: 'grandes', preNominal: true },
  { en: 'new', frMs: 'nouveau', frFs: 'nouvelle', frMp: 'nouveaux', frFp: 'nouvelles', preNominal: true },
];

const LOCATIONS: LocationEntry[] = [
  { en: 'in Paris', fr: 'à Paris' },
  { en: 'in Lyon', fr: 'à Lyon' },
  { en: 'in the library', fr: 'dans la bibliothèque' },
  { en: 'in the laboratory', fr: 'dans le laboratoire' },
  { en: 'near the river', fr: 'près de la rivière' },
  { en: 'in the garden', fr: 'dans le jardin' },
  { en: 'at the station', fr: 'à la gare' },
  { en: 'at the university', fr: "à l'université" },
  { en: 'in the city', fr: 'dans la ville' },
  { en: 'at home', fr: 'à la maison' },
  { en: 'on the table', fr: 'sur la table' },
  { en: 'near the bridge', fr: 'près du pont' },
  { en: 'in the museum', fr: 'dans le musée' },
  { en: 'in the office', fr: 'dans le bureau' },
  { en: 'by the window', fr: 'près de la fenêtre' },
  { en: 'in the park', fr: 'dans le parc' },
];

const TIME_ADVERBS: TimeAdverbEntry[] = [
  { en: 'today', fr: "aujourd'hui" },
  { en: 'yesterday', fr: 'hier' },
  { en: 'every morning', fr: 'chaque matin' },
  { en: 'every day', fr: 'chaque jour' },
  { en: 'this evening', fr: 'ce soir' },
  { en: 'this week', fr: 'cette semaine' },
  { en: 'often', fr: 'souvent' },
  { en: 'always', fr: 'toujours' },
  { en: 'quickly', fr: 'rapidement' },
  { en: 'carefully', fr: 'soigneusement' },
  { en: 'quietly', fr: 'calmement' },
  { en: 'together', fr: 'ensemble' },
];

const CLITIC_OBJECTS = [
  { en: 'him', fr: 'le', frVowel: "l'" },
  { en: 'her', fr: 'la', frVowel: "l'" },
  { en: 'it', fr: 'le', frVowel: "l'" },
  { en: 'them', fr: 'les', frVowel: 'les' },
  { en: 'us', fr: 'nous', frVowel: 'nous' },
  { en: 'me', fr: 'me', frVowel: "m'" },
];

const AVOIR_PRES: Record<'1s' | '2s' | '3s' | '1p' | '2p' | '3p', string> = {
  '1s': 'ai',
  '2s': 'as',
  '3s': 'a',
  '1p': 'avons',
  '2p': 'avez',
  '3p': 'ont',
};

function formatFrSubjectVerb(subj: SubjectEntry, verbStr: string, startsWithVowel: boolean): string {
  if (subj.fr === 'je' && startsWithVowel) {
    return `j'${verbStr}`;
  }
  return `${subj.fr} ${verbStr}`;
}

function formatFrNegation(subj: SubjectEntry, verbStr: string, startsWithVowel: boolean): string {
  const ne = startsWithVowel ? "n'" : 'ne ';
  return `${subj.fr} ${ne}${verbStr} pas`;
}

function buildNounPhrase(
  noun: NounEntry,
  adj: AdjEntry | null,
  definite: boolean,
  plural: boolean
): { en: string; fr: string } {
  const enNoun = plural ? noun.enPl : noun.enSg;
  const frNoun = plural ? noun.frPl : noun.frSg;

  let enDet: string;
  if (definite) {
    enDet = 'the';
  } else if (plural) {
    enDet = 'some';
  } else {
    const firstWord = adj ? adj.en : enNoun;
    enDet = /^[aeiou]/i.test(firstWord) ? 'an' : 'a';
  }

  const enPhrase = adj ? `${enDet} ${adj.en} ${enNoun}` : `${enDet} ${enNoun}`;

  let frAdj = '';
  if (adj) {
    if (plural) {
      frAdj = noun.gender === 'm' ? adj.frMp : adj.frFp;
    } else {
      frAdj = noun.gender === 'm' ? adj.frMs : adj.frFs;
    }
  }

  const firstFrWord = adj && adj.preNominal ? frAdj : frNoun;
  const firstFrVowel =
    (adj && adj.preNominal ? /^[aeiouhàâéèêîôù]/i.test(frAdj) : Boolean(noun.vowelStart));

  let frDet: string;
  if (definite) {
    if (plural) {
      frDet = 'les ';
    } else if (firstFrVowel) {
      frDet = "l'";
    } else {
      frDet = noun.gender === 'm' ? 'le ' : 'la ';
    }
  } else {
    if (plural) {
      frDet = 'des ';
    } else {
      frDet = noun.gender === 'm' ? 'un ' : 'une ';
    }
  }

  let frPhrase: string;
  if (!adj) {
    frPhrase = `${frDet}${frNoun}`;
  } else if (adj.preNominal) {
    frPhrase = `${frDet}${frAdj} ${frNoun}`;
  } else {
    frPhrase = `${frDet}${frNoun} ${frAdj}`;
  }

  return { en: enPhrase, fr: frPhrase };
}

function capitalize(str: string): string {
  return str.charAt(0).toUpperCase() + str.slice(1);
}

/** Deterministic PRNG (Mulberry32) so the 12,500-pair corpus is 100% reproducible. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pick<T>(arr: T[], rand: () => number): T {
  return arr[Math.floor(rand() * arr.length)];
}

export const CORPUS_TARGET_SIZE = 12500;
export const TRAIN_SPLIT_SIZE = 10500;
export const VAL_SPLIT_SIZE = 1000;
export const TEST_SPLIT_SIZE = 1000;

let cachedCorpus: SentencePair[] | null = null;

/**
 * Generates the deterministic 12,500-sentence-pair English-to-French parallel corpus.
 * Covers 8 distinct linguistic phenomena designed to test recurrent attention alignment:
 * simple clauses, adjective-noun inversion, split negation (ne...pas), question forms,
 * clitic pronoun reordering, prepositional phrases, temporal adverbs, and compound sentences.
 */
export function getParallelCorpus(): SentencePair[] {
  if (cachedCorpus) return cachedCorpus;

  const rand = mulberry32(20260412);
  const seen = new Set<string>();
  const pairs: SentencePair[] = [];

  // Curated benchmark sentences included at the front of the validation/reference set
  const anchorPairs: Array<{ source: string; target: string; category: SentencePair['category'] }> = [
    {
      source: 'The student reads the blue book in the library.',
      target: "L'étudiant lit le livre bleu dans la bibliothèque.",
      category: 'adjective_inversion',
    },
    {
      source: 'I do not like the red car.',
      target: "Je n'aime pas la voiture rouge.",
      category: 'split_negation',
    },
    {
      source: 'She sees him near the ancient bridge.',
      target: 'Elle le voit près du pont ancien.',
      category: 'clitic_pronoun',
    },
    {
      source: 'We translate complex sentences into a simple language.',
      target: 'Nous traduisons des phrases complexes dans une langue simple.',
      category: 'adjective_inversion',
    },
    {
      source: 'Where is the modern museum in Paris?',
      target: 'Où est le musée moderne à Paris ?',
      category: 'question_form',
    },
    {
      source: 'The engineers built a fast network yesterday.',
      target: 'Les ingénieurs ont construit un réseau rapide hier.',
      category: 'temporal_adverb',
    },
    {
      source: 'He does not understand the French article today.',
      target: "Il ne comprend pas l'article français aujourd'hui.",
      category: 'split_negation',
    },
    {
      source: 'The scientist studies the deep river and writes a useful report.',
      target: 'Le scientifique étudie la rivière profonde et écrit un rapport utile.',
      category: 'compound_sentence',
    },
    {
      source: 'Do you know the small house near the river?',
      target: 'Est-ce que tu connais la petite maison près de la rivière ?',
      category: 'question_form',
    },
    {
      source: 'My friend helps us every morning in the laboratory.',
      target: 'Mon ami nous aide chaque matin dans le laboratoire.',
      category: 'clitic_pronoun',
    },
  ];

  const categories: SentencePair['category'][] = [
    'simple_clause',
    'adjective_inversion',
    'split_negation',
    'question_form',
    'clitic_pronoun',
    'prepositional',
    'temporal_adverb',
    'compound_sentence',
  ];

  let attempts = 0;
  const maxAttempts = CORPUS_TARGET_SIZE * 10;

  while (pairs.length < CORPUS_TARGET_SIZE - anchorPairs.length && attempts < maxAttempts) {
    attempts++;
    const category = categories[pairs.length % categories.length];
    let en = '';
    let fr = '';

    const subj = pick(SUBJECTS, rand);
    const verb = pick(VERBS, rand);
    const noun = pick(NOUNS, rand);
    const adj = pick(ADJECTIVES, rand);
    const loc = pick(LOCATIONS, rand);
    const timeAdv = pick(TIME_ADVERBS, rand);
    const definite = rand() > 0.35;
    const plural = rand() > 0.65;
    const pastTense = rand() > 0.65;

    const enVerbPres = subj.person === '3s' ? verb.en3s : verb.enBase;
    const frVerbPres = verb.frPres[subj.person];
    const frAux = AVOIR_PRES[subj.person];

    if (category === 'simple_clause') {
      const np = buildNounPhrase(noun, null, definite, plural);
      if (pastTense) {
        en = `${capitalize(subj.en)} ${verb.enPast} ${np.en}.`;
        fr = `${capitalize(formatFrSubjectVerb(subj, `${frAux} ${verb.frPastPart}`, true))} ${np.fr}.`;
      } else {
        en = `${capitalize(subj.en)} ${enVerbPres} ${np.en}.`;
        fr = `${capitalize(formatFrSubjectVerb(subj, frVerbPres, Boolean(verb.frVowelStart)))} ${np.fr}.`;
      }
    } else if (category === 'adjective_inversion') {
      // Favor post-nominal adjectives so attention visibly crosses over (adj <-> noun)
      const postAdjs = ADJECTIVES.filter((a) => !a.preNominal);
      const chosenAdj = rand() > 0.2 ? pick(postAdjs, rand) : adj;
      const np = buildNounPhrase(noun, chosenAdj, definite, plural);
      const addLoc = rand() > 0.45;
      if (pastTense) {
        en = `${capitalize(subj.en)} ${verb.enPast} ${np.en}${addLoc ? ' ' + loc.en : ''}.`;
        fr = `${capitalize(formatFrSubjectVerb(subj, `${frAux} ${verb.frPastPart}`, true))} ${np.fr}${addLoc ? ' ' + loc.fr : ''}.`;
      } else {
        en = `${capitalize(subj.en)} ${enVerbPres} ${np.en}${addLoc ? ' ' + loc.en : ''}.`;
        fr = `${capitalize(formatFrSubjectVerb(subj, frVerbPres, Boolean(verb.frVowelStart)))} ${np.fr}${addLoc ? ' ' + loc.fr : ''}.`;
      }
    } else if (category === 'split_negation') {
      const useAdj = rand() > 0.35;
      const np = buildNounPhrase(noun, useAdj ? adj : null, definite, plural);
      const addTime = rand() > 0.55;
      if (pastTense) {
        en = `${capitalize(subj.en)} did not ${verb.enBase} ${np.en}${addTime ? ' ' + timeAdv.en : ''}.`;
        fr = `${capitalize(formatFrNegation(subj, frAux, true))} ${verb.frPastPart} ${np.fr}${addTime ? ' ' + timeAdv.fr : ''}.`;
      } else {
        const doAux = subj.person === '3s' ? 'does not' : 'do not';
        en = `${capitalize(subj.en)} ${doAux} ${verb.enBase} ${np.en}${addTime ? ' ' + timeAdv.en : ''}.`;
        fr = `${capitalize(formatFrNegation(subj, frVerbPres, Boolean(verb.frVowelStart)))} ${np.fr}${addTime ? ' ' + timeAdv.fr : ''}.`;
      }
    } else if (category === 'question_form') {
      const qType = Math.floor(rand() * 3);
      const useAdj = rand() > 0.3;
      const np = buildNounPhrase(noun, useAdj ? adj : null, true, plural);
      if (qType === 0) {
        const beEn = plural ? 'are' : 'is';
        const beFr = plural ? 'sont' : 'est';
        en = `Where ${beEn} ${np.en} ${loc.en}?`;
        fr = `Où ${beFr} ${np.fr} ${loc.fr} ?`;
      } else if (qType === 1) {
        const doEn = subj.person === '3s' ? 'Does' : 'Do';
        const queFr = /^[aeiouhàâéèêîôù]/i.test(subj.fr) ? "qu'" : 'que ';
        en = `${doEn} ${subj.en} ${verb.enBase} ${np.en}?`;
        fr = `Est-ce ${queFr}${formatFrSubjectVerb(subj, frVerbPres, Boolean(verb.frVowelStart))} ${np.fr} ?`;
      } else {
        const doEn = subj.person === '3s' ? 'does' : 'do';
        en = `Why ${doEn} ${subj.en} ${verb.enBase} ${np.en}?`;
        fr = `Pourquoi ${formatFrSubjectVerb(subj, frVerbPres, Boolean(verb.frVowelStart))} ${np.fr} ?`;
      }
    } else if (category === 'clitic_pronoun') {
      const cliticVerbs = VERBS.filter((v) => v.takesObject !== 'noun');
      const cv = pick(cliticVerbs, rand);
      const obj = pick(CLITIC_OBJECTS, rand);
      const frV = cv.frPres[subj.person];
      const enV = subj.person === '3s' ? cv.en3s : cv.enBase;
      const cliticFr = cv.frVowelStart ? obj.frVowel : obj.fr;
      const cliticJoined = cliticFr.endsWith("'") ? `${cliticFr}${frV}` : `${cliticFr} ${frV}`;
      const addTail = rand() > 0.35;
      const tail = rand() > 0.5 ? loc : timeAdv;
      en = `${capitalize(subj.en)} ${enV} ${obj.en}${addTail ? ' ' + tail.en : ''}.`;
      fr = `${capitalize(subj.fr)} ${cliticJoined}${addTail ? ' ' + tail.fr : ''}.`;
    } else if (category === 'prepositional') {
      const np = buildNounPhrase(noun, rand() > 0.4 ? adj : null, definite, plural);
      en = `${capitalize(subj.en)} ${enVerbPres} ${np.en} ${loc.en}.`;
      fr = `${capitalize(formatFrSubjectVerb(subj, frVerbPres, Boolean(verb.frVowelStart)))} ${np.fr} ${loc.fr}.`;
    } else if (category === 'temporal_adverb') {
      const np = buildNounPhrase(noun, rand() > 0.4 ? adj : null, definite, plural);
      const isPastAdv = timeAdv.en === 'yesterday';
      if (isPastAdv || pastTense) {
        en = `${capitalize(subj.en)} ${verb.enPast} ${np.en} ${timeAdv.en}.`;
        fr = `${capitalize(formatFrSubjectVerb(subj, `${frAux} ${verb.frPastPart}`, true))} ${np.fr} ${timeAdv.fr}.`;
      } else {
        en = `${capitalize(subj.en)} ${enVerbPres} ${np.en} ${timeAdv.en}.`;
        fr = `${capitalize(formatFrSubjectVerb(subj, frVerbPres, Boolean(verb.frVowelStart)))} ${np.fr} ${timeAdv.fr}.`;
      }
    } else {
      // compound_sentence
      const verb2 = pick(VERBS, rand);
      const noun2 = pick(NOUNS, rand);
      const adj2 = pick(ADJECTIVES, rand);
      const np1 = buildNounPhrase(noun, adj, definite, false);
      const np2 = buildNounPhrase(noun2, rand() > 0.4 ? adj2 : null, false, false);
      const enV2 = subj.person === '3s' ? verb2.en3s : verb2.enBase;
      const frV2 = verb2.frPres[subj.person];
      const conj = rand() > 0.4 ? { en: 'and', fr: 'et' } : { en: 'but', fr: 'mais' };
      en = `${capitalize(subj.en)} ${enVerbPres} ${np1.en} ${conj.en} ${enV2} ${np2.en}.`;
      fr = `${capitalize(formatFrSubjectVerb(subj, frVerbPres, Boolean(verb.frVowelStart)))} ${np1.fr} ${conj.fr} ${frV2} ${np2.fr}.`;
    }

    const key = `${en}|||${fr}`;
    if (!seen.has(key)) {
      seen.add(key);
      pairs.push({
        id: pairs.length + 1,
        source: en,
        target: fr,
        category,
        split: 'train',
      });
    }
  }

  // Deterministic Fisher-Yates shuffle before splitting train/val/test
  for (let i = pairs.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [pairs[i], pairs[j]] = [pairs[j], pairs[i]];
  }

  // Insert anchor benchmark pairs into validation split (at the start of val)
  const finalPairs: SentencePair[] = [];
  for (let i = 0; i < TRAIN_SPLIT_SIZE && i < pairs.length; i++) {
    finalPairs.push({ ...pairs[i], id: finalPairs.length + 1, split: 'train' });
  }
  for (const anchor of anchorPairs) {
    finalPairs.push({
      id: finalPairs.length + 1,
      source: anchor.source,
      target: anchor.target,
      category: anchor.category,
      split: 'val',
    });
  }
  const remaining = pairs.slice(TRAIN_SPLIT_SIZE);
  for (let i = 0; i < remaining.length; i++) {
    const split: 'val' | 'test' =
      finalPairs.length < TRAIN_SPLIT_SIZE + VAL_SPLIT_SIZE ? 'val' : 'test';
    finalPairs.push({
      ...remaining[i],
      id: finalPairs.length + 1,
      split,
    });
  }

  cachedCorpus = finalPairs;
  return finalPairs;
}

export const SHOWCASE_PRESETS = [
  {
    id: 'adj-inversion',
    label: 'Adjective-Noun Inversion',
    phenomenon: 'Syntactic Reordering',
    sentence: 'The student reads the blue book in the library.',
    note: 'French places color adjectives after nouns ("blue book" → "livre bleu"), creating an unmistakable off-diagonal cross in Layer 2 Head 2.',
  },
  {
    id: 'split-negation',
    label: 'Split Negation (ne...pas)',
    phenomenon: 'Discontinuous Alignment',
    sentence: 'I do not like the red car.',
    note: 'English "do not" maps discontinuously to French "n\'" before the verb and "pas" after the verb, highlighting multi-head boundary focus.',
  },
  {
    id: 'clitic-pronoun',
    label: 'Clitic Object Reordering',
    phenomenon: 'Pronoun Fronting',
    sentence: 'She sees him near the ancient bridge.',
    note: 'The post-verbal English object "him" jumps ahead of the verb as French clitic "le" ("sees him" → "le voit").',
  },
  {
    id: 'question-form',
    label: 'Interrogative Framing',
    phenomenon: 'Question Syntax',
    sentence: 'Where is the modern museum in Paris?',
    note: 'Demonstrates question-word alignment alongside post-nominal modifier reversal and prepositional phrase mapping.',
  },
  {
    id: 'compound-clause',
    label: 'Compound Clause Attention',
    phenomenon: 'Long-Range Context',
    sentence: 'The scientist studies the deep river and writes a useful report.',
    note: 'Longer 12-token sequence illustrating how decoder GRU state tracks clause progress across coordinating conjunctions.',
  },
  {
    id: 'oov-copy',
    label: 'Out-of-Vocabulary Copy',
    phenomenon: 'Pointer Copy Mechanism',
    sentence: 'Elena sees the blue car in Marseille.',
    note: 'Unseen proper nouns ("Elena", "Marseille") trigger sharp peak attention so the decoder copies them intact into French.',
  },
];
