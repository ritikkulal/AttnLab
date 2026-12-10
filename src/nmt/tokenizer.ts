export const SPECIAL_TOKENS = {
  PAD: '<pad>',
  SOS: '<sos>',
  EOS: '<eos>',
  UNK: '<unk>',
} as const;

export const SPECIAL_IDS = {
  PAD: 0,
  SOS: 1,
  EOS: 2,
  UNK: 3,
} as const;

/**
 * Normalizes and tokenizes English or French text into word and punctuation tokens.
 * Splits French elisions (l', d', n', j', qu', s', c') into dedicated tokens so
 * attention maps cleanly to articles, negation particles, and pronouns.
 */
export function tokenize(text: string, lang: 'en' | 'fr'): string[] {
  const cleaned = text
    .trim()
    .toLowerCase()
    .replace(/[’‘]/g, "'")
    .replace(/[“”]/g, '"')
    .replace(/\s+/g, ' ');

  if (!cleaned) return [];

  let spaced = cleaned
    .replace(/([.,!?;:()"])/g, ' $1 ')
    .replace(/\s+/g, ' ')
    .trim();

  if (lang === 'en') {
    spaced = spaced
      .replace(/\bcan't\b/g, "cannot")
      .replace(/\bwon't\b/g, "will not")
      .replace(/\bdon't\b/g, "do not")
      .replace(/\bdoesn't\b/g, "does not")
      .replace(/\bdidn't\b/g, "did not")
      .replace(/\bisn't\b/g, "is not")
      .replace(/\baren't\b/g, "are not")
      .replace(/\bi'm\b/g, "i am")
      .replace(/\byou're\b/g, "you are")
      .replace(/\bwe're\b/g, "we are")
      .replace(/\bthey're\b/g, "they are")
      .replace(/\bhe's\b/g, "he is")
      .replace(/\bshe's\b/g, "she is");
  } else {
    // Separate French apostrophe elisions while preserving the apostrophe on the prefix token
    spaced = spaced.replace(/\b(l|d|n|j|qu|s|c|m|t)'(?=[a-zàâäéèêëîïôöùûüç])/g, "$1' ");
  }

  return spaced
    .split(/\s+/)
    .map((t) => t.trim())
    .filter(Boolean);
}

/**
 * Reconstructs natural detokenized French or English prose from model output tokens.
 */
export function detokenize(tokens: string[], lang: 'en' | 'fr'): string {
  const filtered = tokens.filter(
    (t) =>
      t !== SPECIAL_TOKENS.PAD &&
      t !== SPECIAL_TOKENS.SOS &&
      t !== SPECIAL_TOKENS.EOS
  );
  if (filtered.length === 0) return '';

  let out = '';
  for (let i = 0; i < filtered.length; i++) {
    const tok = filtered[i];
    const prev = i > 0 ? filtered[i - 1] : '';

    const isNoSpaceBefore =
      tok === '.' || tok === ',' || tok === ')' || (lang === 'en' && (tok === '?' || tok === '!' || tok === ';' || tok === ':'));
    const isPrevElision = lang === 'fr' && prev.endsWith("'");
    const isPrevOpenParen = prev === '(';

    if (i === 0 || isNoSpaceBefore || isPrevElision || isPrevOpenParen) {
      out += tok;
    } else {
      out += ' ' + tok;
    }
  }

  // Capitalize first alphabetic character
  return out.replace(/^([a-zàâäéèêëîïôöùûüç])/, (m) => m.toUpperCase());
}

export interface SerializedVocab {
  tokens: string[];
}

export class Vocabulary {
  public tokenToId: Map<string, number> = new Map();
  public idToToken: string[] = [];

  constructor(initialTokens?: string[]) {
    if (initialTokens && initialTokens.length > 0) {
      for (const tok of initialTokens) {
        this.addToken(tok);
      }
    } else {
      this.addToken(SPECIAL_TOKENS.PAD);
      this.addToken(SPECIAL_TOKENS.SOS);
      this.addToken(SPECIAL_TOKENS.EOS);
      this.addToken(SPECIAL_TOKENS.UNK);
    }
  }

  public addToken(token: string): number {
    const existing = this.tokenToId.get(token);
    if (existing !== undefined) return existing;
    const id = this.idToToken.length;
    this.tokenToId.set(token, id);
    this.idToToken.push(token);
    return id;
  }

  public get size(): number {
    return this.idToToken.length;
  }

  public encode(tokens: string[]): number[] {
    return tokens.map((t) => this.tokenToId.get(t) ?? SPECIAL_IDS.UNK);
  }

  public decode(ids: number[]): string[] {
    return ids.map((id) => this.idToToken[id] ?? SPECIAL_TOKENS.UNK);
  }

  public has(token: string): boolean {
    return this.tokenToId.has(token);
  }

  public serialize(): SerializedVocab {
    return { tokens: this.idToToken };
  }

  public static deserialize(data: SerializedVocab): Vocabulary {
    return new Vocabulary(data.tokens);
  }
}
