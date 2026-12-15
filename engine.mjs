import { randomUUID, randomInt } from 'node:crypto';
import { loadVocabulary, Vocabulary } from './vocabulary.mjs';
import { ALGORITHM_IDS } from './algorithms/registry.mjs';
import { RULES_VERSION, DEFAULT_ALGORITHM } from './config.mjs';

export class GameError extends Error {
  constructor(message, status = 400) { super(message); this.status = status; }
}

const ALGORITHMS = ALGORITHM_IDS;
const OPENINGS = ['一心一意','海阔天空','春暖花开','山清水秀','马到成功','万事如意','一鸣惊人','龙飞凤舞','锦上添花','风和日丽','学以致用','脚踏实地','天长地久','大显身手','百花齐放','心想事成'];

// 旧存档迁移：easy/normal/hard 统一映射到 alphabeta，不暗示强弱等价。
const LEGACY_ALGORITHM = { easy: 'alphabeta', normal: 'alphabeta', hard: 'alphabeta' };

export class IdiomEngine {
  constructor(rows, options = {}) {
    this.rows = rows;
    if (options.vocabulary) {
      this.vocabulary = options.vocabulary;
    } else if (options.dictionaryId) {
      this.vocabulary = loadVocabulary(options.dictionaryId);
    } else {
      this.vocabulary = Vocabulary.fromRows(rows, { dictionaryId: 'full' });
    }
  }

  get words() {
    // 兼容旧调用：返回以 word 为键的条目映射（用于校验与历史条目）。
    if (!this._wordsMap) {
      this._wordsMap = new Map(this.vocabulary.entries.map((item) => [item.word, item]));
    }
    return this._wordsMap;
  }

  entries() { return this.vocabulary.entries; }

  candidates(char, used = new Set()) {
    const usedIds = new Set();
    for (const word of used) {
      const id = this.vocabulary.wordId(word);
      if (id !== undefined) usedIds.add(id);
    }
    return this.vocabulary.candidates(char, [...usedIds]).map((id) => this.vocabulary.entry(id));
  }

  // 兼容旧 tests/engine.test 使用的 item 形式；新代码优先使用 id 形式。
  newGame(algorithm = DEFAULT_ALGORITHM, opening) {
    // 兼容旧难度字段。
    let resolved = algorithm;
    if (LEGACY_ALGORITHM[algorithm]) resolved = LEGACY_ALGORITHM[algorithm];
    if (!ALGORITHMS.includes(resolved)) throw new GameError('请选择有效算法。');
    if (opening && this.vocabulary.wordId(opening) === undefined) throw new GameError('开局成语不在当前词库中。');

    const openableIds = this.vocabulary.words.map((_, id) => id).filter((id) => this.vocabulary.candidates(this.vocabulary.last(id), [id]).length > 0);
    const pool = OPENINGS.filter((word) => this.vocabulary.wordId(word) !== undefined && this.vocabulary.candidates(this.vocabulary.last(this.vocabulary.wordId(word)), [this.vocabulary.wordId(word)]).length >= 3)
      .map((word) => this.vocabulary.wordId(word));
    const chosenId = opening
      ? this.vocabulary.wordId(opening)
      : (pool.length ? pool[randomInt(pool.length)] : (openableIds.length ? openableIds[randomInt(openableIds.length)] : null));

    if (chosenId === null || chosenId === undefined) throw new GameError('词库中没有可继续接龙的开局成语。', 500);
    // 指定无后继开局：明确无效开局错误，不再生成 draw。
    if (this.vocabulary.candidates(this.vocabulary.last(chosenId), [chosenId]).length === 0) {
      throw new GameError('指定开局在当前词库中没有合法后继，请换一个开局。', 400);
    }

    const chosenEntry = this.vocabulary.entry(chosenId);
    const game = {
      id: randomUUID(),
      schemaVersion: 3,
      status: 'playing',
      endReason: null,
      algorithm: resolved,
      dictionaryId: this.vocabulary.dictionaryId,
      vocabHash: this.vocabulary.vocabHash,
      charHash: this.vocabulary.charHash,
      rulesVersion: RULES_VERSION,
      revision: 0,
      history: [{ ...chosenEntry, actor: 'opening', id: chosenId }],
      requiredChar: this.vocabulary.last(chosenId),
      turn: 'player',
      playerMoves: 0,
      message: `请接一个“${this.vocabulary.last(chosenId)}”开头的四字成语。`,
      lastDecision: null,
      hintsUsed: 0,
      createdAt: new Date().toISOString(),
    };
    return game;
  }

  used(game) { return new Set(game.history.map((item) => item.word)); }
  usedIds(game) {
    return game.history
      .map((item) => (item.id !== undefined ? item.id : this.vocabulary.wordId(item.word)))
      .filter((id) => id !== undefined);
  }

  state(game) {
    return {
      requiredChar: game.requiredChar,
      usedIds: this.usedIds(game),
      toPlay: game.turn === 'player' ? 0 : 1,
      rulesVersion: game.rulesVersion || RULES_VERSION,
      vocabHash: game.vocabHash || this.vocabulary.vocabHash,
    };
  }

  validate(game, word) {
    if (game.status !== 'playing') throw new GameError('本局已结束，请开始新的一局。', 409);
    if (typeof word !== 'string' || !/^\p{Script=Han}{4}$/u.test(word.trim())) throw new GameError('请输入四个汉字组成的成语。');
    word = word.trim();
    if (this.vocabulary.wordId(word) === undefined) throw new GameError('当前词库未收录这个成语，可以试试其他接法。');
    if (this.used(game).has(word)) throw new GameError('这个成语本局已经用过了，请换一个。');
    if ([...word][0] !== game.requiredChar) throw new GameError(`需要以“${game.requiredChar}”开头，首尾必须是同一个汉字。`);
    return this.vocabulary.entry(this.vocabulary.wordId(word));
  }

  hints(game) {
    if (game.status !== 'playing') throw new GameError('本局已结束，请重新开局。', 409);
    const usedIds = this.usedIds(game);
    return this.vocabulary.candidates(game.requiredChar, usedIds)
      .map((id) => {
        const item = this.vocabulary.entry(id);
        const nextUsed = new Set([...usedIds, id]);
        return { item, id, replies: this.vocabulary.candidates(this.vocabulary.last(id), [...nextUsed]).length };
      })
      .sort((a, b) => b.replies - a.replies || a.item.word.localeCompare(b.item.word, 'zh'))
      .slice(0, 3)
      .map((x) => x.item);
  }

  // 兼容旧测试用 choose；新代码走 dispatcher / worker。
  choose(char, used, algorithm = 'alphabeta') {
    // 提供最小兼容：返回确定性合法候选（最小 wordId），仅用于旧断言。
    const candidates = this.candidates(char, used);
    if (!candidates.length) return null;
    const chosen = candidates[0];
    return { item: chosen, strategy: algorithm, reason: '兼容旧决策（最小 wordId 回退）。', elapsedMs: 0 };
  }

  playHuman(game, word) {
    if (game.turn !== 'player') throw new GameError('当前不是你的回合。', 409);
    const item = this.validate(game, word);
    const trimmed = word.trim();
    const id = this.vocabulary.wordId(trimmed);
    game.history.push({ ...item, actor: 'player', id });
    game.playerMoves++;
    game.requiredChar = this.vocabulary.last(id);
    if (!this.vocabulary.candidates(game.requiredChar, this.usedIds(game)).length) {
      finishGame(game, 'computer_no_move');
    } else {
      game.turn = 'computer';
    }
    game.revision = (game.revision || 0) + 1;
  }

  playComputer(game, decision) {
    if (game.turn !== 'computer') throw new GameError('当前不是电脑的回合。', 409);
    const word = decision.item ? decision.item.word : (decision.word || this.vocabulary.word(decision.actionId));
    const item = this.validate(game, word);
    const id = decision.actionId !== undefined ? decision.actionId : this.vocabulary.wordId(word);
    game.history.push({ ...item, actor: 'computer', id });
    game.requiredChar = this.vocabulary.last(id);
    game.lastDecision = {
      reason: decision.reason,
      executedAlgorithm: decision.executedAlgorithm || decision.strategy || game.algorithm,
      requestedAlgorithm: decision.requestedAlgorithm || game.algorithm,
      elapsedMs: decision.elapsedMs,
      stats: decision.stats || {},
    };
    if (decision.status !== undefined) game.lastDecision.status = decision.status;
    if (decision.modelId !== undefined) game.lastDecision.modelId = decision.modelId;
    if (!this.vocabulary.candidates(game.requiredChar, this.usedIds(game)).length) {
      finishGame(game, 'player_no_move');
    } else {
      game.turn = 'player'; game.message = `轮到你了，接一个“${game.requiredChar}”开头的成语。`;
    }
    game.revision = (game.revision || 0) + 1;
  }

  search(query = '', page = 1) {
    query = query.trim().slice(0, 40);
    const list = query ? this.vocabulary.entries.filter((item) => item.word.includes(query)) : this.vocabulary.entries;
    const pageSize = 30;
    const total = list.length;
    page = Math.max(1, Math.min(Math.ceil(total / pageSize) || 1, Number.isFinite(page) ? Math.floor(page) : 1));
    return { items: list.slice((page - 1) * pageSize, page * pageSize), total, page, pageSize };
  }
}

const END_MESSAGES = {
  computer_no_move: '电脑已经没有合法接法。',
  player_no_move: '玩家已经没有合法接法。',
  stopped: '玩家主动结束。',
};

export function finishGame(game, endReason) {
  game.status = 'finished';
  game.endReason = endReason;
  game.turn = 'finished';
  game.message = `接龙结束，共接 ${game.history.length - 1} 步。${END_MESSAGES[endReason]}`;
}
