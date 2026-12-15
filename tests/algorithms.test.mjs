import test from 'node:test';
import assert from 'node:assert/strict';
import { Vocabulary } from '../vocabulary.mjs';
import { createState, legalActions, applyAction } from '../algorithms/state.mjs';
import { runAlphaBeta } from '../algorithms/alphabeta.mjs';
import { runExpectimax } from '../algorithms/expectimax.mjs';
import { runGpnMcts } from '../algorithms/gpn-mcts.mjs';
import { analyzeVocabularyGraph } from '../algorithms/graph-analysis.mjs';
import { runMcts, createMctsOptions } from '../algorithms/mcts.mjs';
import { runHybrid } from '../algorithms/hybrid.mjs';
import { tacticalCheck } from '../algorithms/tactical.mjs';
import { SearchBudget } from '../algorithms/budget.mjs';
import { decide } from '../algorithms/dispatcher.mjs';

const fixture = (...words) => Vocabulary.fromRows(words.map((word) => ({ word })));
const alphaOptions = { maxDepth: 12, timeLimitMs: Infinity };
const expectiOptions = { maxDepth: 10, timeLimitMs: Infinity };
const gpnOptions = { seed: 42, simulations: 400, rolloutDepth: 12, timeLimitMs: Infinity };
const simulationOptions = createMctsOptions(42, { simulations: 400, rolloutDepth: 8, timeLimitMs: Infinity });

function startState(vocab, toPlay = 0, requiredChar = '甲') {
  return createState({ requiredChar, usedIds: [vocab.wordId('天甲甲甲')], toPlay, vocabHash: vocab.vocabHash });
}

function exhaustive(state, vocab, extender) {
  const actions = legalActions(state, vocab);
  if (actions.length === 0) return 0;
  const scores = actions.map((action) => 1 + exhaustive(applyAction(state, action, vocab), vocab, extender));
  return state.toPlay === extender ? Math.max(...scores) : Math.min(...scores);
}

function directOrLong() {
  return fixture('天甲甲甲', '甲短终局', '甲乙乙乙', '乙丙丙丙', '丙丁丁丁', '丁戊戊戊');
}

test('有向图离线分析正确识别强连通环核与死胡同剥离层数', () => {
  const vocab = fixture('天甲甲甲', '甲环入乙', '乙环回甲', '甲死终局');
  const g = analyzeVocabularyGraph(vocab);
  const idxJia = g.charToIdx.get('甲');
  const idxYi = g.charToIdx.get('乙');
  const idxJu = g.charToIdx.get('局');
  assert.equal(g.inMainScc[idxJia], 1);
  assert.equal(g.inMainScc[idxYi], 1);
  assert.equal(g.inMainScc[idxJu], 0);
  assert.equal(g.coreLevel[idxJu], 0);
  assert.equal(g.coreLevel[idxJia], g.MAX_CORE);
});

test('核心三种本地搜索（α-β、图核 Expectimax、证明数 GPN-MCTS）均能避开一步断链并走满四步', () => {
  const vocab = directOrLong();
  for (const player of [0, 1]) {
    const state = startState(vocab, player);
    const results = [
      runAlphaBeta(state, vocab, alphaOptions),
      runExpectimax(state, vocab, expectiOptions),
      runGpnMcts(state, vocab, gpnOptions),
    ];
    for (const out of results) {
      assert.equal(vocab.word(out.actionId), '甲乙乙乙');
      assert.equal(out.stats.additionalStepsEstimate, 4);
    }
  }
});

test('α-β 根节点保留已验证的候选，剪枝上界相同时不替换它', () => {
  const vocab = fixture(
    '天甲甲甲', '甲诱人乙', '甲稳妥丙',
    '乙一入丁', '乙二入戊', '丁人见君', '君人见美', '戊无有莫',
    '丙甲入己', '丙乙入庚', '丙丙入辛', '己承天子', '庚承天子', '辛承天子', '子曰君安',
  );
  for (const player of [0, 1]) {
    const state = startState(vocab, player);
    const out = runAlphaBeta(state, vocab, alphaOptions);
    const chosen = 1 + exhaustive(applyAction(state, out.actionId, vocab), vocab, player);
    assert.equal(exhaustive(state, vocab, player), 4);
    assert.equal(chosen, 4);
    assert.equal(vocab.word(out.actionId), '甲稳妥丙');
    assert.equal(out.stats.additionalStepsEstimate, chosen);
    assert.ok(out.stats.cutoffs > 0);
    assert.ok(out.completedDepth < alphaOptions.maxDepth);
  }
});

test('GPN-MCTS 利用得分上下界与证明数在极少模拟内锁定无陷阱分支，不会被后续 rollout 冲掉', () => {
  const vocab = fixture(
    '天甲甲甲', '甲易受乙', '甲稳妥丙',
    '乙快终局', '乙久入丁', '乙长入丁', '乙省入丁', '乙慢入丁',
    '丁戊戊戊', '戊己己己', '己庚庚庚', '庚辛辛辛', '辛天见月',
    '丙路通壬', '壬路通癸',
  );
  const state = startState(vocab, 1);
  assert.equal(exhaustive(state, vocab, state.toPlay), 3);
  const gpnOut = runGpnMcts(state, vocab, { seed: 7, simulations: 20, timeLimitMs: Infinity });
  assert.equal(vocab.word(gpnOut.actionId), '甲稳妥丙');
  assert.equal(gpnOut.stats.additionalStepsEstimate, 3);
  assert.ok(gpnOut.stats.solvedNodes >= 1);
});

test('图核 Expectimax 在面对相同最坏步数但不同死胡同概率的分支时，优先选择低死胡同率路线', () => {
  // 两条分支都有一个 2 步断链陷阱（Minimax 均视为 2 步），但丙有 4 条长通路而乙只有 1 条长通路
  const vocab = fixture(
    '天甲甲甲', '甲高危乙', '甲低危丙',
    '乙陷阱一', '乙陷阱二', '乙陷阱三', '乙活路丁',
    '丙陷阱一', '丙活一丁', '丙活二丁', '丙活三丁', '丙活四丁',
    '丁戊戊戊', '戊己己己',
  );
  const state = startState(vocab, 1);
  const out = runExpectimax(state, vocab, expectiOptions);
  assert.equal(vocab.word(out.actionId), '甲低危丙');
  assert.ok(out.stats.additionalStepsEstimate > 2.5);
});

test('预算耗尽时保留已完成的迭代结果，完全未搜索时确定性回退到最小合法动作', () => {
  const vocab = directOrLong();
  const state = startState(vocab);
  const fallback = Math.min(...legalActions(state, vocab));
  const noBudget = { nodeLimit: 0, timeLimitMs: Infinity, seed: 42 };
  for (const out of [
    runAlphaBeta(state, vocab, noBudget),
    runExpectimax(state, vocab, noBudget),
    runGpnMcts(state, vocab, noBudget),
  ]) {
    assert.equal(out.actionId, fallback);
    assert.equal(out.timedOut, true);
    assert.equal(out.stats.additionalStepsEstimate, null);
  }

  const noTime = { timeLimitMs: 0, seed: 42 };
  for (const out of [
    runAlphaBeta(state, vocab, noTime),
    runExpectimax(state, vocab, noTime),
    runGpnMcts(state, vocab, noTime),
  ]) {
    assert.equal(out.timedOut, true);
    assert.equal(out.actionId, fallback);
  }
});

test('GPN-MCTS 与修复后的 UCT-MCTS 固定 seed 完全可复现', () => {
  const vocab = directOrLong();
  const state = startState(vocab);
  const g1 = runGpnMcts(state, vocab, gpnOptions);
  const g2 = runGpnMcts(state, vocab, gpnOptions);
  assert.deepEqual(g1, g2);

  const m1 = runMcts(state, vocab, simulationOptions);
  const m2 = runMcts(state, vocab, simulationOptions);
  const h0 = runHybrid(state, vocab, { ...simulationOptions, tacticalDepth: 0 });
  assert.deepEqual(m1, m2);
  assert.deepEqual(m1, h0);
});

test('浅层检查区分终局、已确定步数、深度外的步数，并固定延长方', () => {
  const vocab = fixture('天甲甲甲', '甲乙乙乙', '乙短入局', '乙长入丙', '丙丁丁丁', '丁戊戊戊');
  const budget = new SearchBudget({ timeLimitMs: Infinity });
  const tail = (char, player) => startState(vocab, player, char);
  assert.deepEqual(tacticalCheck(tail('戊', 0), vocab, 2, budget), { minPlies: 0, maxPlies: 0 });
  assert.deepEqual(tacticalCheck(tail('丁', 0), vocab, 2, budget), { minPlies: 1, maxPlies: 1 });
  assert.deepEqual(tacticalCheck(tail('乙', 1), vocab, 2, budget, null, 0), { minPlies: 1, maxPlies: 1 });
  assert.deepEqual(tacticalCheck(tail('乙', 1), vocab, 2, budget, null, 1), { minPlies: 3, maxPlies: Infinity });
});

test('dispatcher 对三种本地搜索算法返回合法未用动作与对应统计，且不污染输入状态', async () => {
  const vocab = directOrLong();
  const state = startState(vocab);
  const snapshot = JSON.stringify(state);
  for (const algorithm of ['alphabeta', 'expectimax', 'gpn_mcts']) {
    const options = {
      vocabulary: vocab,
      algorithm,
      timeLimitMs: Infinity,
      seed: 42,
      limits: { maxDepth: 10, simulations: 400, rolloutDepth: 12 },
    };
    const out = await decide({ ...options, state });
    assert.equal(out.actionId, vocab.wordId('甲乙乙乙'));
    assert.equal(out.stats.additionalStepsEstimate, 4);
    assert.match(out.reason, /再接 4 步/);
    assert.equal(Object.hasOwn(out.stats, 'simulations'), algorithm === 'gpn_mcts');
    assert.equal(Object.hasOwn(out.stats, 'completedDepth'), algorithm !== 'gpn_mcts');
    assert.equal(Object.hasOwn(out.stats, 'ttHits'), algorithm === 'expectimax');
    assert.equal(Object.hasOwn(out.stats, 'solvedNodes'), algorithm === 'gpn_mcts');
    const terminal = await decide({ ...options, state: startState(vocab, 0, '戊') });
    assert.equal(terminal.status, 'no_action');
    assert.equal(terminal.actionId, null);
  }
  assert.equal(JSON.stringify(state), snapshot);
});
