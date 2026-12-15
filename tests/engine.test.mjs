import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { IdiomEngine, GameError } from '../engine.mjs';
import { Vocabulary } from '../vocabulary.mjs';
import { loadVocabulary } from '../vocabulary.mjs';
import { RULES_VERSION } from '../config.mjs';

const rows = JSON.parse(readFileSync(new URL('../data/idioms.json', import.meta.url), 'utf8'));

// 下方四汉字组合仅是构造图结构的虚构测试数据，不加入应用成语词库。
const fixture = (...words) => new IdiomEngine(
  words.map((word) => ({ word, pinyin: '', explanation: '虚构测试词条' })),
  { vocabulary: Vocabulary.fromRows(words.map((word) => ({ word, pinyin: '', explanation: '虚构测试词条' }))) },
);
const snapshot = (value) => JSON.parse(JSON.stringify(value));

test('交付词库与来源记录一致，包含完整示范链', () => {
  const source = JSON.parse(readFileSync(new URL('../data/source.json', import.meta.url), 'utf8'));
  const engine = new IdiomEngine(rows, { dictionaryId: 'full' });
  assert.equal(engine.vocabulary.size, source.count);
  assert.ok(engine.vocabulary.size > 29000);
  for (const word of ['一心一意', '意气风发', '发扬光大', '大公无私', '私心杂念', '念念不忘', '忘恩负义']) {
    const id = engine.vocabulary.wordId(word);
    assert.ok(id !== undefined, word);
    const item = engine.vocabulary.entry(id);
    assert.ok(item.pinyin.length > 0);
    assert.ok(item.explanation.length > 0);
  }
});

test('新局使用 schema v3 与 alphabeta，随机开局始终有合法回应', () => {
  const engine = new IdiomEngine(rows, { dictionaryId: 'full' });
  for (let i = 0; i < 5; i++) {
    const game = engine.newGame();
    assert.equal(game.schemaVersion, 3);
    assert.equal(game.algorithm, 'alphabeta');
    assert.equal(game.dictionaryId, 'full');
    assert.equal(game.rulesVersion, RULES_VERSION);
    assert.equal(game.revision, 0);
    assert.equal(game.status, 'playing');
    assert.equal(game.turn, 'player');
    assert.ok(engine.vocabulary.candidates(game.requiredChar, engine.usedIds(game)).length > 0);
  }
});

test('指定无后继开局被明确拒绝而非生成 draw', () => {
  const e = fixture('甲乙乙乙');
  assert.throws(() => e.newGame('alphabeta', '甲乙乙乙'), /没有合法后继/);
});

test('精确首尾规则接受示范出招并更新回合与 revision', () => {
  const engine = new IdiomEngine(rows, { dictionaryId: 'full' });
  const game = engine.newGame('alphabeta', '一心一意');
  engine.playHuman(game, '  意气风发  ');
  assert.equal(game.requiredChar, '发');
  assert.equal(game.turn, 'computer');
  assert.equal(game.history.at(-1).word, '意气风发');
  assert.equal(game.playerMoves, 1);
  assert.equal(game.revision, 1);
  const decision = { actionId: engine.vocabulary.wordId('发扬光大'), word: '发扬光大', executedAlgorithm: 'alphabeta', reason: '测试', elapsedMs: 1, status: 'ok', stats: { completedDepth: 1, nodes: 1, cutoffs: 0 } };
  engine.playComputer(game, decision);
  assert.equal(game.requiredChar, '大');
  assert.equal(game.turn, 'player');
  assert.equal(game.revision, 2);
  assert.equal(game.lastDecision.executedAlgorithm, 'alphabeta');
});

test('不匹配、重复、未收录以及非四汉字输入均被拒绝且不改变对局', () => {
  const engine = new IdiomEngine(rows, { dictionaryId: 'full' });
  const game = engine.newGame('alphabeta', '一心一意');
  const original = snapshot(game);
  for (const [word, message] of [
    ['一心一意', /已经用过/],
    ['发扬光大', /需要以“意”开头/],
    ['甲甲甲甲', /未收录/],
    ['意气', /四个汉字/],
    ['abcd', /四个汉字/],
    ['意气风发！', /四个汉字/],
    [null, /四个汉字/],
  ]) {
    assert.throws(() => engine.playHuman(game, word), message);
    assert.deepEqual(game, original);
  }
});

test('同音不同字不会被视为合法衔接', () => {
  const engine = new IdiomEngine(rows, { dictionaryId: 'full' });
  const game = engine.newGame('alphabeta', '一心一意');
  assert.ok(engine.vocabulary.wordId('义不容辞') !== undefined);
  assert.throws(() => engine.validate(game, '义不容辞'), /首尾必须是同一个汉字/);
});

test('候选列表排除所有已使用成语', () => {
  const engine = new IdiomEngine(rows, { dictionaryId: 'full' });
  const used = new Set(['意气风发', '意味深长']);
  const candidates = engine.candidates('意', used);
  assert.ok(candidates.length > 0);
  assert.ok(candidates.every((item) => [...item.word][0] === '意' && !used.has(item.word)));
  assert.deepEqual([...used], ['意气风发', '意味深长']);
});

test('查看提示不改变成语历史、回合或其他对局状态', () => {
  const engine = new IdiomEngine(rows, { dictionaryId: 'full' });
  const game = engine.newGame('alphabeta', '一心一意');
  const original = snapshot(game);
  const hints = engine.hints(game);
  assert.ok(hints.length >= 1 && hints.length <= 3);
  for (const item of hints) assert.equal(engine.validate(game, item.word).word, item.word);
  assert.deepEqual(game, original);
});

test('电脑无词可接时记录断链，结束后不能继续出招或提示', () => {
  const e = fixture('天甲甲甲', '甲乙乙乙');
  const game = e.newGame('alphabeta', '天甲甲甲');
  e.playHuman(game, '甲乙乙乙');
  assert.equal(game.status, 'finished');
  assert.equal(game.endReason, 'computer_no_move');
  assert.match(game.message, /共接 1 步/);
  assert.equal(game.turn, 'finished');
  assert.equal(game.playerMoves, 1);
  assert.throws(() => e.playHuman(game, '天甲甲甲'), (error) => error instanceof GameError && error.status === 409);
  assert.throws(() => e.hints(game), /本局已结束/);
});

test('玩家无词可接时记录断链，电脑出招仍计入步数', () => {
  const e = fixture('天甲甲甲', '甲乙乙乙', '乙丙丙丙');
  const game = e.newGame('alphabeta', '天甲甲甲');
  e.playHuman(game, '甲乙乙乙');
  const id = e.vocabulary.wordId('乙丙丙丙');
  e.playComputer(game, { actionId: id, word: '乙丙丙丙', executedAlgorithm: 'alphabeta', reason: '测试', elapsedMs: 0, stats: {} });
  assert.equal(game.status, 'finished');
  assert.equal(game.endReason, 'player_no_move');
  assert.match(game.message, /共接 2 步/);
  assert.equal(game.turn, 'finished');
  assert.equal(game.history.at(-1).word, '乙丙丙丙');
  assert.equal(game.history.at(-1).actor, 'computer');
});

test('双方必须按回合顺序出招，连续提交不会改变状态', () => {
  const e = fixture('天甲甲甲', '甲乙乙乙', '乙丙丙丙', '丙丁丁丁', '丁戊戊戊');
  const game = e.newGame('alphabeta', '天甲甲甲');
  assert.throws(() => e.playComputer(game, { actionId: e.vocabulary.wordId('甲乙乙乙') }), GameError);
  e.playHuman(game, '甲乙乙乙');
  const before = snapshot(game);
  assert.throws(() => e.playHuman(game, '乙丙丙丙'), GameError);
  assert.deepEqual(game, before);
  e.playComputer(game, { actionId: e.vocabulary.wordId('乙丙丙丙'), executedAlgorithm: 'alphabeta', reason: '', elapsedMs: 0, stats: {} });
  const after = snapshot(game);
  assert.throws(() => e.playComputer(game, { actionId: e.vocabulary.wordId('丙丁丁丁') }), GameError);
  assert.deepEqual(game, after);
});

test('搜索与分页可以处理空结果、负页码和末页越界', () => {
  const engine = new IdiomEngine(rows, { dictionaryId: 'full' });
  const matches = engine.search('一心一意');
  assert.equal(matches.total, 1);
  assert.equal(matches.items[0].word, '一心一意');
  assert.equal(engine.search('不存在的长搜索词').total, 0);
  assert.equal(engine.search('', -99).page, 1);
  const end = engine.search('', 999999);
  assert.equal(end.page, Math.ceil(engine.vocabulary.size / end.pageSize));
  assert.ok(end.items.length > 0 && end.items.length <= end.pageSize);
});

test('错误算法和未知开局被拒绝', () => {
  const engine = new IdiomEngine(rows, { dictionaryId: 'full' });
  assert.throws(() => engine.newGame('impossible'), /有效算法/);
  assert.throws(() => engine.newGame('alphabeta', '甲甲甲甲'), /不在当前词库/);
});

test('旧难度字段兼容迁移到 alphabeta', () => {
  const engine = new IdiomEngine(rows, { dictionaryId: 'full' });
  const game = engine.newGame('normal', '一心一意');
  assert.equal(game.algorithm, 'alphabeta');
});

test('state 方法返回完整 usedIds 与 vocabHash', () => {
  const engine = new IdiomEngine(rows, { dictionaryId: 'full' });
  const game = engine.newGame('alphabeta', '一心一意');
  engine.playHuman(game, '意气风发');
  const state = engine.state(game);
  assert.equal(state.requiredChar, '发');
  assert.equal(state.toPlay, 1);
  assert.equal(state.vocabHash, engine.vocabulary.vocabHash);
  assert.ok(state.usedIds.length === 2);
});
