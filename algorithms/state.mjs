import { RULES_VERSION } from '../config.mjs';

export class StateError extends Error {
  constructor(message, code = 'INVALID_STATE') {
    super(message);
    this.name = 'StateError';
    this.code = code;
  }
}

function sortedIds(usedIds) {
  let values;
  try {
    values = [...(usedIds || [])];
  } catch (error) {
    throw new StateError('usedIds 必须是可迭代的成语 ID 集合。', 'INVALID_USED_IDS', { cause: error });
  }
  if (values.some(id => !Number.isInteger(id) || id < 0)) {
    throw new StateError('usedIds 包含无效成语 ID。', 'INVALID_USED_IDS');
  }
  return [...new Set(values)].sort((a, b) => a - b);
}

export function createState({ requiredChar, usedIds = [], toPlay = 0, rulesVersion = RULES_VERSION, vocabHash }) {
  if (typeof requiredChar !== 'string' || [...requiredChar].length !== 1) {
    throw new StateError('requiredChar 必须是单个汉字。', 'INVALID_REQUIRED_CHAR');
  }
  if (toPlay !== 0 && toPlay !== 1) throw new StateError('toPlay 必须为 0 或 1。', 'INVALID_PLAYER');
  if (typeof vocabHash !== 'string' || !/^[a-f0-9]{64}$/.test(vocabHash)) {
    throw new StateError('状态缺少有效 vocabHash。', 'INVALID_VOCAB_HASH');
  }
  return { requiredChar, usedIds: sortedIds(usedIds), toPlay, rulesVersion, vocabHash };
}

export function normalizeState(state, vocabulary) {
  if (!state || typeof state !== 'object') throw new StateError('搜索状态必须是对象。');
  const normalized = createState(state);
  if (normalized.rulesVersion !== vocabulary.rulesVersion) {
    throw new StateError('状态规则版本与词库不一致。', 'RULES_MISMATCH');
  }
  if (normalized.vocabHash !== vocabulary.vocabHash) {
    throw new StateError('状态词库哈希与当前 profile 不一致。', 'STATE_VOCAB_MISMATCH');
  }
  for (const id of normalized.usedIds) {
    if (id >= vocabulary.words.length) throw new StateError('usedIds 包含词库外 ID。', 'INVALID_USED_IDS');
  }
  return normalized;
}

export function legalActions(state, vocabulary) {
  return vocabulary.candidates(state.requiredChar, state.usedIds);
}

export function applyAction(state, actionId, vocabulary) {
  if (!Number.isInteger(actionId) || vocabulary.word(actionId) === undefined) {
    throw new StateError('actionId 不在当前词库中。', 'INVALID_ACTION');
  }
  if (vocabulary.first(actionId) !== state.requiredChar || state.usedIds.includes(actionId)) {
    throw new StateError('该动作不符合首字或全局去重规则。', 'ILLEGAL_ACTION');
  }
  return {
    ...state,
    requiredChar: vocabulary.last(actionId),
    usedIds: sortedIds([...state.usedIds, actionId]),
    toPlay: 1 - state.toPlay,
  };
}

export function isTerminal(state, vocabulary) {
  return legalActions(state, vocabulary).length === 0;
}

export function stateKey(state) {
  return JSON.stringify({
    requiredChar: state.requiredChar,
    usedIds: sortedIds(state.usedIds),
    toPlay: state.toPlay,
    rulesVersion: state.rulesVersion,
    vocabHash: state.vocabHash,
  });
}

export class SearchContext {
  constructor(state, vocabulary) {
    const normalized = normalizeState(state, vocabulary);
    this.vocabulary = vocabulary;
    this.requiredChar = normalized.requiredChar;
    this.used = new Set(normalized.usedIds);
    this.toPlay = normalized.toPlay;
    this.rulesVersion = normalized.rulesVersion;
    this.vocabHash = normalized.vocabHash;
    this._history = [];
  }

  legalActions() {
    const result = [];
    for (const id of (this.vocabulary.byFirstIds.get(this.requiredChar) || [])) {
      if (!this.used.has(id)) result.push(id);
    }
    return result;
  }

  make(actionId) {
    if (this.vocabulary.first(actionId) !== this.requiredChar || this.used.has(actionId)) {
      throw new StateError('搜索上下文拒绝非法动作。', 'ILLEGAL_ACTION');
    }
    this._history.push({ actionId, requiredChar: this.requiredChar, toPlay: this.toPlay });
    this.used.add(actionId);
    this.requiredChar = this.vocabulary.last(actionId);
    this.toPlay = 1 - this.toPlay;
  }

  unmake() {
    const previous = this._history.pop();
    if (!previous) throw new StateError('搜索上下文没有可恢复的动作。', 'INVALID_UNMAKE');
    this.used.delete(previous.actionId);
    this.requiredChar = previous.requiredChar;
    this.toPlay = previous.toPlay;
  }

  snapshot() {
    return {
      requiredChar: this.requiredChar,
      usedIds: [...this.used].sort((a, b) => a - b),
      toPlay: this.toPlay,
      rulesVersion: this.rulesVersion,
      vocabHash: this.vocabHash,
    };
  }
}
