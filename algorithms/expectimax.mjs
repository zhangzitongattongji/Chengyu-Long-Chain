import { SearchContext } from './state.mjs';
import { SearchBudget, BudgetExhausted } from './budget.mjs';
import { analyzeVocabularyGraph, evaluateGraphHeuristic } from './graph-analysis.mjs';

// 教材扩展算法：图核启发式风险感知 Expectimax。
// 延长方取极大值，玩家层结合期望效用 E[V] 与风险下界 min[V]，并用有向图 SCC 核度与置换表加速。
export function runExpectimax(state, vocabulary, options = {}) {
  const {
    maxDepth = 7,
    timeLimitMs = 300,
    nodeLimit = 250000,
    riskWeight = 0.15,
    chanceBranchCap = 20,
    maxBranchCap = 36,
    signal,
  } = options;

  const budget = new SearchBudget({ timeLimitMs, nodeLimit, signal });
  const graph = analyzeVocabularyGraph(vocabulary);
  const extender = state.toPlay;
  const clampedRisk = Math.max(0, Math.min(1, riskWeight));

  const stats = {
    nodes: 0,
    completedDepth: 0,
    ttHits: 0,
    sccCoreHits: 0,
    timedOut: false,
    budgetExhausted: false,
    additionalStepsEstimate: null,
  };

  const root = new SearchContext(state, vocabulary);
  const rootActions = root.legalActions();
  if (rootActions.length === 0) {
    stats.additionalStepsEstimate = 0;
    return { actionId: null, status: 'no_action', stats, completedDepth: 0, timedOut: false, budgetExhausted: false };
  }

  let hashLo = 0;
  let hashHi = 0;
  for (const wid of root.used) {
    hashLo = (hashLo ^ graph.wordHashLo[wid]) >>> 0;
    hashHi = (hashHi ^ graph.wordHashHi[wid]) >>> 0;
  }

  function stepMake(ctx, actionId) {
    ctx.make(actionId);
    hashLo = (hashLo ^ graph.wordHashLo[actionId]) >>> 0;
    hashHi = (hashHi ^ graph.wordHashHi[actionId]) >>> 0;
  }

  function stepUnmake(ctx, actionId) {
    hashLo = (hashLo ^ graph.wordHashLo[actionId]) >>> 0;
    hashHi = (hashHi ^ graph.wordHashHi[actionId]) >>> 0;
    ctx.unmake();
  }

  // 为延长方候选动作按“避死胡同 + 对手低猝死率 + 主强连通核”打分排序
  function scoreMaxCandidate(ctx, actionId) {
    budget.visit();
    const targetIdx = graph.wordLastIdx[actionId];
    stepMake(ctx, actionId);
    let repliesCount = 0;
    try {
      repliesCount = ctx.legalActions().length;
    } finally {
      stepUnmake(ctx, actionId);
    }
    if (repliesCount === 0) return -1e6;

    const initDeg = Math.max(1, graph.initOutDeg[targetIdx]);
    const approxDeadRate = graph.initDeadReplies[targetIdx] / initDeg;
    const inCore = graph.inMainScc[targetIdx] ? 1 : 0;
    const coreNorm = graph.coreLevel[targetIdx] / graph.MAX_CORE;
    // 对手可选词较少且无静态死胡同时属于优质“安全逼着”通道
    const forcingBonus = approxDeadRate === 0 && repliesCount <= 6 ? 1.5 : 0;
    return (1 - approxDeadRate) * 4.0 + inCore * 1.5 + coreNorm * 1.2 + forcingBonus - Math.log2(1 + repliesCount) * 0.08;
  }

  function orderMaxMoves(ctx, actions, cap) {
    if (actions.length < 2) return actions;
    const scored = actions.map((actionId) => ({
      actionId,
      score: scoreMaxCandidate(ctx, actionId),
    }));
    scored.sort((a, b) => b.score - a.score || a.actionId - b.actionId);
    const ordered = scored.map((item) => item.actionId);
    return cap > 0 && ordered.length > cap ? ordered.slice(0, cap) : ordered;
  }

  // 分层均匀抽样：当机会节点合法非死胡同分支过多时，按静态质量排序后等距抽取代表样本，保持期望无偏与确定性
  function stratifyLiveMoves(actions, cap) {
    if (actions.length <= cap) return actions;
    const ranked = actions
      .map((actionId) => {
        const idx = graph.wordLastIdx[actionId];
        const quality = graph.initOutDeg[idx] + graph.inMainScc[idx] * 10;
        return { actionId, quality };
      })
      .sort((a, b) => a.quality - b.quality || a.actionId - b.actionId);

    const picked = [];
    const n = ranked.length;
    for (let i = 0; i < cap; i++) {
      const pos = Math.min(n - 1, Math.floor(((i + 0.5) * n) / cap));
      picked.push(ranked[pos].actionId);
    }
    return picked;
  }

  const transposition = new Map();
  const TT_MAX_ENTRIES = 60000;
  let hitDepthLimit = false;

  // 返回从当前 ctx 起预计还能继续接的相对步数（>= 0）
  function searchRelative(ctx, depth) {
    budget.visit();
    const actions = ctx.legalActions();
    if (actions.length === 0) return 0;

    const charIdx = graph.charToIdx.get(ctx.requiredChar) ?? 0;
    if (graph.inMainScc[charIdx]) stats.sccCoreHits++;

    const maximizing = ctx.toPlay === extender;
    if (depth <= 0) {
      hitDepthLimit = true;
      return evaluateGraphHeuristic(ctx, actions, graph, maximizing);
    }

    const ttKey = `${hashLo}:${hashHi}:${charIdx}:${ctx.toPlay}:${depth}`;
    const cached = transposition.get(ttKey);
    if (cached !== undefined) {
      stats.ttHits++;
      return cached.value;
    }

    let result;
    let exactSubtree = true;

    if (maximizing) {
      const candidates = orderMaxMoves(ctx, actions, maxBranchCap);
      if (candidates.length < actions.length) exactSubtree = false;
      let best = -Infinity;
      for (const actionId of candidates) {
        stepMake(ctx, actionId);
        let childVal;
        try {
          childVal = 1 + searchRelative(ctx, depth - 1);
        } finally {
          stepUnmake(ctx, actionId);
        }
        if (childVal > best) best = childVal;
      }
      result = best;
    } else {
      // 机会/玩家节点：先在 O(1) 级静态/一步检查中精确分离 1 步即死的死胡同动作，无需浪费深层递归
      const liveActions = [];
      let deadCount = 0;
      for (const actionId of actions) {
        const nextCharIdx = graph.wordLastIdx[actionId];
        if (graph.initOutDeg[nextCharIdx] === 0) {
          deadCount++;
          continue;
        }
        stepMake(ctx, actionId);
        let hasReply = false;
        try {
          budget.visit();
          hasReply = ctx.legalActions().length > 0;
        } finally {
          stepUnmake(ctx, actionId);
        }
        if (hasReply) liveActions.push(actionId);
        else deadCount++;
      }

      const totalCount = actions.length;
      if (liveActions.length === 0) {
        result = 1;
      } else {
        const sampledLive = stratifyLiveMoves(liveActions, chanceBranchCap);
        if (sampledLive.length < liveActions.length) exactSubtree = false;

        let liveSum = 0;
        let minVal = deadCount > 0 ? 1 : Infinity;
        for (const actionId of sampledLive) {
          stepMake(ctx, actionId);
          let childVal;
          try {
            childVal = 1 + searchRelative(ctx, depth - 1);
          } finally {
            stepUnmake(ctx, actionId);
          }
          liveSum += childVal;
          if (childVal < minVal) minVal = childVal;
        }
        const liveMean = liveSum / sampledLive.length;
        const expectedVal = (deadCount * 1 + liveActions.length * liveMean) / totalCount;
        result = (1 - clampedRisk) * expectedVal + clampedRisk * minVal;
      }
    }

    if (transposition.size < TT_MAX_ENTRIES) {
      transposition.set(ttKey, { value: result, exact: exactSubtree });
    }
    return result;
  }

  let actionId = Math.min(...rootActions);
  const maxUsableDepth = Math.max(1, Math.min(Math.floor(maxDepth), 32));

  try {
    budget.checkTime();
    let orderedRoot = orderMaxMoves(root, rootActions, 0);
    for (let depth = 1; depth <= maxUsableDepth; depth++) {
      budget.checkTime();
      hitDepthLimit = false;
      transposition.clear();

      let bestAction = orderedRoot[0];
      let bestValue = -Infinity;
      const depthScores = [];

      for (const candidate of orderedRoot) {
        stepMake(root, candidate);
        let val;
        try {
          val = 1 + searchRelative(root, depth - 1);
        } finally {
          stepUnmake(root, candidate);
        }
        depthScores.push({ actionId: candidate, val });
        if (val > bestValue) {
          bestValue = val;
          bestAction = candidate;
        }
      }

      // 用上一轮精确搜索分数重排根节点，提高下一层迭代加深在超时前的首动作质量
      depthScores.sort((a, b) => b.val - a.val || a.actionId - b.actionId);
      orderedRoot = depthScores.map((item) => item.actionId);

      actionId = bestAction;
      stats.additionalStepsEstimate = bestValue;
      stats.completedDepth = depth;
      if (!hitDepthLimit) break;
    }
  } catch (error) {
    if (!(error instanceof BudgetExhausted)) throw error;
    stats.timedOut = true;
    stats.budgetExhausted = error.reason !== 'aborted' || stats.completedDepth === 0;
  }

  stats.nodes = budget.nodes;
  return {
    actionId,
    status: stats.timedOut ? 'budget_exhausted' : 'ok',
    completedDepth: stats.completedDepth,
    stats,
    timedOut: stats.timedOut,
    budgetExhausted: stats.budgetExhausted,
  };
}
