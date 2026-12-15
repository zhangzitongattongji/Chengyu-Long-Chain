import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { RULES_VERSION } from './config.mjs';

const ROOT = path.dirname(fileURLToPath(import.meta.url));

function sequenceHash(values) {
  return crypto.createHash('sha256').update(values.join('\n') + '\n', 'utf8').digest('hex');
}

// 从原始 idioms.json 补全释义与拼音；words 顺序必须与 profile words.json 完全一致。
function loadSourceEntries() {
  const raw = JSON.parse(fs.readFileSync(path.join(ROOT, 'data', 'idioms.json'), 'utf8'));
  const map = new Map();
  for (const row of raw) {
    const word = String(row?.word || '').trim();
    if (!map.has(word)) map.set(word, row);
  }
  return map;
}

export class Vocabulary {
  constructor({ dictionaryId, words, characters, manifest, entries }) {
    this.dictionaryId = dictionaryId;
    this.words = words;
    this.characters = characters;
    this.manifest = manifest;
    this.entries = entries;
    this.rulesVersion = RULES_VERSION;
    this.vocabHash = manifest.vocabHash;
    this.charHash = manifest.charHash;
    this.wordToId = new Map(words.map((word, id) => [word, id]));
    this.byFirstIds = new Map();
    for (let id = 0; id < words.length; id++) {
      const first = words[id][0];
      if (!this.byFirstIds.has(first)) this.byFirstIds.set(first, []);
      this.byFirstIds.get(first).push(id);
    }
  }

  static fromRows(rows, options = {}) {
    const dictionaryId = options.dictionaryId || 'synthetic';
    const seen = new Set();
    const words = [];
    const entries = [];
    for (const row of rows) {
      const word = String(row.word || '').trim();
      if (!/^\p{Script=Han}{4}$/u.test(word) || seen.has(word)) continue;
      seen.add(word);
      words.push(word);
      entries.push({
        word,
        pinyin: String(row.pinyin || ''),
        explanation: String(row.explanation || '虚构测试词条'),
      });
    }
    const characters = [...new Set(words.flatMap((w) => [...w]))].sort();
    const manifest = {
      dictionaryId,
      entryCount: words.length,
      wordCount: words.length,
      characterCount: characters.length,
      vocabHash: sequenceHash(words),
      charHash: sequenceHash(characters),
      rulesVersion: RULES_VERSION,
      sourceFile: '(synthetic test fixture)',
      sourceSha256: '',
      prepareScriptVersion: 'synthetic',
      seed: 0,
      openingStats: {},
      openingSplits: {},
    };
    return new Vocabulary({ dictionaryId, words, characters, manifest, entries });
  }

  get size() { return this.words.length; }
  word(id) { return this.words[id]; }
  wordId(word) { return this.wordToId.get(word); }
  first(id) { return this.words[id][0]; }
  last(id) { return this.words[id][3]; }
  candidates(char, usedIds = []) {
    const used = new Set(usedIds);
    return (this.byFirstIds.get(char) || []).filter((id) => !used.has(id));
  }
  entry(id) { return this.entries[id]; }
}

function loadVocabularyFromProfile(dictionaryId, entries) {
  const dir = path.join(ROOT, 'data', 'profiles', dictionaryId);
  const words = JSON.parse(fs.readFileSync(path.join(dir, 'words.json'), 'utf8'));
  const characters = JSON.parse(fs.readFileSync(path.join(dir, 'characters.json'), 'utf8'));
  const manifest = JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json'), 'utf8'));
  if (manifest.rulesVersion !== RULES_VERSION) {
    throw new Error(`词库 ${dictionaryId} 的 rulesVersion 不受支持：${manifest.rulesVersion}`);
  }
  const recomputed = sequenceHash(words);
  if (recomputed !== manifest.vocabHash) {
    throw new Error(`词库 ${dictionaryId} 的 vocabHash 校验失败`);
  }
  const recomputedChar = sequenceHash(characters);
  if (recomputedChar !== manifest.charHash) {
    throw new Error(`词库 ${dictionaryId} 的 charHash 校验失败`);
  }
  const vocabEntries = words.map((word) => {
    const source = entries.get(word) || {};
    return {
      word,
      pinyin: String(source.pinyin || ''),
      explanation: String(source.explanation || '词库暂未提供释义。'),
    };
  });
  return new Vocabulary({ dictionaryId, words, characters, manifest, entries: vocabEntries });
}

const profileCache = new Map();
let sourceEntriesCache = null;

export function loadVocabulary(dictionaryId = 'full') {
  if (!profileCache.has(dictionaryId)) {
    if (!sourceEntriesCache) sourceEntriesCache = loadSourceEntries();
    profileCache.set(dictionaryId, loadVocabularyFromProfile(dictionaryId, sourceEntriesCache));
  }
  return profileCache.get(dictionaryId);
}

export function listProfiles() {
  const root = path.join(ROOT, 'data', 'profiles');
  if (!fs.existsSync(root)) return [];
  return fs.readdirSync(root, { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => entry.name)
    .sort();
}
