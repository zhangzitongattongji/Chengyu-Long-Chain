import { SearchContext } from './state.mjs';
import { SearchBudget, BudgetExhausted } from './budget.mjs';
import { makeRng } from './mcts.mjs';
import { analyzeVocabularyGraph, evaluateGraphHeuristic } from './graph-analysis.mjs';

// Kowalski et al. (2024 IEEE ToG; 2025 arXiv:2506.13249)
// Generalized Proof-Number Monte-Carlo Tree Search (Score-Bounded GPN-MCTS)
// 1. Score-Bounded MCTS：维护精确步数上下界 [lower, upper]，已解节点永久锁定并执行支配剪枝；
// 2. Per-Player Proof Numbers：分别为延长方(pnExt)与缩短方(pnOpp)维护广义证明代价；
// 3. PNMax 选择偏置：无需 PNRank 排序，直接优先钻探窄分支“逼着”通道。

function createGpnNode(state, parent = null, actionFromParent = null) {
  const depth = parent ? parent.depth + 1 : 0;
  return {
    state,
    toPlay: state.toPlay,
    parent,
    actionFromParent,
    depth,
    visits: 0,
    valueSum: 0,
    mean: depth,
    lower: depth,
    upper: Infinity,
    solved: false,
    pnExt: 1,
    pnOpp: 1,
    untried: null, // pop() 取尾部，按优先级升序存放使最高优先级最先弹出
    children: new Map(),
  };
}

// 检查某个动作执行后是否直接导致下一手无合法动作（1 步终局），兼顾静态图与本局已用词去重
function hasAnyLegalReply(nodeUsedSet, actionId, vocabulary, graph) {
  const nextCharIdx = graph.wordLastIdx[actionId];
  if (graph.initOutDeg[nextCharIdx] === 0) return false;
  const nextChar = vocabulary.last(actionId);
  const candidates = vocabulary.byFirstIds.get(nextChar) || [];
  for (let i = 0; i < candidates.length; i++) {
    const cid = candidates[i];
    if (cid !== actionId && !nodeUsedSet.has(cid)) return true;
  }
  return false;
}

function initializeNodeActions(node, vocabulary, graph, extender, rng, budget) {
  const ctx = new SearchContext(node.state, vocabulary);
  const actions = ctx.legalActions();
  if (actions.length === 0) {
    node.untried = [];
    node.lower = node.depth;
    node.upper = node.depth;
    node.mean = node.depth;
    node.solved = true;
    node.pnExt = 0;
    node.pnOpp = 0;
    return;
  }

  const maximizing = node.toPlay === extender;

  if (!maximizing) {
    // 玩家（极小化界）节点：若存在任何 1 步断链动作，对抗上下界立即精确收敛到 depth + 1
    for (let i = 0; i < actions.length; i++) {
      budget.check();
      if (!hasAnyLegalReply(ctx.used, actions[i], vocabulary, graph)) {
        node.untried = [];
        node.lower = node.depth + 1;
        node.upper = node.depth + 1;
        node.mean = node.depth + 1;
        node.solved = true;
        node.pnExt = Infinity;
        node.pnOpp = 0;
        return;
      }
    }
  }

  // 为未展开动作构造带微扰优先级的弹出栈（尾部最先弹出）：
  // MAX 优先试探安全窄逼着与主核字；MIN 优先试探令延长方回复最少的紧逼动作。
  const scored = actions.map((actionId) => {
    const targetIdx = graph.wordLastIdx[actionId];
    const deg = graph.initOutDeg[targetIdx];
    const dead = graph.initDeadReplies[targetIdx];
    const jitter = rng() * 0.05;
    let priority;
    if (maximizing) {
      if (deg === 0) {
        priority = -100 + jitter;
      } else {
        const safeRate = (deg - dead) / deg;
        const forcing = dead === 0 && deg <= 5 ? 2.0 : 0;
        const core = graph.inMainScc[targetIdx] ? 1.0 : 0;
        priority = safeRate * 4.0 + forcing + core - Math.log2(1 + deg) * 0.15 + jitter;
      }
    } else {
      // MIN 优先检查出度最小、最容易困住延长方的分支
      priority = -Math.log2(1 + deg) + (graph.inMainScc[targetIdx] ? 0 : 1.5) + jitter;
    }
    return { actionId, priority };
  });

  // 升序排列，使得 pop() 每次取出 priority 最高的动作
  scored.sort((a, b) => a.priority - b.priority || b.actionId - a.actionId);
  node.untried = scored.map((item) => item.actionId);
  node.lower = node.depth + 1;
  node.upper = Infinity;
  node.pnExt = maximizing ? 1 : actions.length;
  node.pnOpp = maximizing ? actions.length : 1;
}

function recomputeBoundsAndProofNumbers(node, extender) {
  if (node.solved) return;
  const maximizing = node.toPlay === extender;
  const untriedCount = node.untried ? node.untried.length : 0;

  if (maximizing) {
    let lower = untriedCount > 0 ? node.depth + 1 : -Infinity;
    let upper = untriedCount > 0 ? Infinity : -Infinity;
    let minPnExt = untriedCount > 0 ? 1 : Infinity;
    let sumPnOpp = untriedCount;

    for (const child of node.children.values()) {
      if (child.lower > lower) lower = child.lower;
      if (child.upper > upper) upper = child.upper;
      if (!child.solved) {
        if (child.pnExt < minPnExt) minPnExt = child.pnExt;
        sumPnOpp += Number.isFinite(child.pnOpp) ? child.pnOpp : 1e6;
      }
    }

    node.lower = lower;
    node.upper = upper;
    if (node.lower >= node.upper) {
      node.lower = node.upper;
      node.solved = true;
      node.mean = node.lower;
      node.untried = [];
      node.pnExt = 0;
      node.pnOpp = 0;
    } else {
      node.pnExt = minPnExt;
      node.pnOpp = sumPnOpp;
    }
  } else {
    let lower = untriedCount > 0 ? node.depth + 1 : Infinity;
    let upper = untriedCount > 0 ? Infinity : Infinity;
    let sumPnExt = untriedCount;
    let minPnOpp = untriedCount > 0 ? 1 : Infinity;

    for (const child of node.children.values()) {
      if (child.lower < lower) lower = child.lower;
      // MIN 节点即便仍有未展开动作，任何已展开子节点的 upper 都已经构成父节点精确上界！
      if (child.upper < upper) upper = child.upper;
      if (!child.solved) {
        sumPnExt += Number.isFinite(child.pnExt) ? child.pnExt : 1e6;
        if (child.pnOpp < minPnOpp) minPnOpp = child.pnOpp;
      }
    }

    node.lower = lower;
    node.upper = upper;
    if (node.lower >= node.upper) {
      node.lower = node.upper;
      node.solved = true;
      node.mean = node.lower;
      node.untried = [];
      node.pnExt = 0;
      node.pnOpp = 0;
    } else {
      node.pnExt = sumPnExt;
      node.pnOpp = minPnOpp;
    }
  }
}

function propagateUp(leaf, sampleTotalSteps, extender) {
  let cursor = leaf;
  while (cursor !== null) {
    cursor.visits++;
    if (cursor !== leaf) {
      recomputeBoundsAndProofNumbers(cursor, extender);
    }
    if (cursor.solved) {
      cursor.mean = cursor.lower;
      cursor.valueSum = cursor.mean * cursor.visits;
    } else {
      const clamped = Math.min(cursor.upper, Math.max(cursor.lower, sampleTotalSteps));
      cursor.valueSum += clamped;
      cursor.mean = Math.min(cursor.upper, Math.max(cursor.lower, cursor.valueSum / cursor.visits));
    }
    cursor = cursor.parent;
  }
}

// GPN-MCTS 选择：结合 Score-Bounded 支配剪枝 + 动态尺度 UCB + PNMax 证明数偏置
function selectGpn(root, vocabulary, graph, extender, exploration, pnWeight, rng, budget, stats) {
  let node = root;
  while (true) {
    budget.visit();
    if (node.solved) return node;
    if (node.untried === null) {
      initializeNodeActions(node, vocabulary, graph, extender, rng, budget);
      if (node.solved) return node;
    }
    if (node.untried.length > 0 || node.children.size === 0) {
      return node;
    }

    const maximizing = node.toPlay === extender;
    // 筛选未解且未被上下界支配的子节点
    const candidates = [];
    const fallbackUnsolved = [];
    for (const child of node.children.values()) {
      if (child.solved) continue;
      fallbackUnsolved.push(child);
      if (maximizing) {
        if (child.upper > node.lower) candidates.push(child);
        else stats.boundPrunings++;
      } else {
        if (child.lower < node.upper) candidates.push(child);
        else stats.boundPrunings++;
      }
    }

    const active = candidates.length > 0 ? candidates : fallbackUnsolved;
    if (active.length === 0) {
      recomputeBoundsAndProofNumbers(node, extender);
      return node;
    }

    // 自适应局部价值极差归一化 + 计算当前行动方最大证明数以构造 PNMax 偏置
    let minMean = Infinity;
    let maxMean = -Infinity;
    let maxPn = 1;
    for (const child of active) {
      if (child.mean < minMean) minMean = child.mean;
      if (child.mean > maxMean) maxMean = child.mean;
      const pn = maximizing ? child.pnExt : child.pnOpp;
      if (Number.isFinite(pn) && pn > maxPn) maxPn = pn;
    }
    const dynamicScale = Math.max(3, maxMean - minMean);
    const logParent = Math.log(Math.max(1, node.visits));

    let best = null;
    let bestScore = -Infinity;
    for (const child of active) {
      if (child.visits === 0) {
        best = child;
        break;
      }
      const normValue = maximizing
        ? (child.mean - minMean) / dynamicScale
        : (maxMean - child.mean) / dynamicScale;
      const uctTerm = exploration * Math.sqrt(logParent / child.visits);
      const rawPn = maximizing ? child.pnExt : child.pnOpp;
      const pnRatio = Number.isFinite(rawPn) ? Math.min(1, rawPn / maxPn) : 1;
      const pnMaxBias = pnWeight * (1 - pnRatio);
      const score = normValue + uctTerm + pnMaxBias;
      if (
        score > bestScore ||
        (score === bestScore && (best === null || child.actionFromParent < best.actionFromParent))
      ) {
        bestScore = score;
        best = child;
      }
    }
    node = best;
  }
}

// 图感知轻量模拟（Graph-Guided Playout）：延长方避开明显死胡同，玩家保持均匀随机抽样
function graphGuidedPlayout(leafState, vocabulary, graph, extender, depthLimit, rng, budget) {
  const ctx = new SearchContext(leafState, vocabulary);
  let depth = 0;
  while (true) {
    budget.visit();
    const actions = ctx.legalActions();
    if (actions.length === 0) return { steps: depth, truncated: false };
    const maximizing = ctx.toPlay === extender;
    if (depth >= depthLimit) {
      return {
        steps: depth + evaluateGraphHeuristic(ctx, actions, graph, maximizing),
        truncated: true,
      };
    }

    let chosenId;
    if (maximizing && actions.length > 1) {
      // 延长方在最多 6 个随机候选中优先选非静态死胡同且死胡同回复率低的词
      const sampleCount = Math.min(actions.length, 6);
      let bestId = actions[Math.floor(rng() * actions.length)];
      let bestScore = -1e9;
      for (let i = 0; i < sampleCount; i++) {
        const aid = actions[Math.floor(rng() * actions.length)];
        const tidx = graph.wordLastIdx[aid];
        const deg = graph.initOutDeg[tidx];
        const dead = graph.initDeadReplies[tidx];
        const score = deg === 0 ? -100 : ((deg - dead) / deg) * 3 + (graph.inMainScc[tidx] ? 1 : 0);
        if (score > bestScore) {
          bestScore = score;
          bestId = aid;
        }
      }
      chosenId = bestId;
    } else {
      chosenId = actions[Math.floor(rng() * actions.length)];
    }

    ctx.make(chosenId);
    depth++;
  }
}

export function runGpnMcts(state, vocabulary, options = {}) {
  const {
    simulations = 50000,
    rolloutDepth = 36,
    exploration = 0.45,
    pnWeight = 0.35,
    timeLimitMs = 300,
    nodeLimit = Infinity,
    seed = 1,
    signal,
  } = options;

  const depthLimit = Math.max(0, Math.floor(rolloutDepth));
  const rng = makeRng(seed);
  const graph = analyzeVocabularyGraph(vocabulary);
  const budget = new SearchBudget({ timeLimitMs, nodeLimit, signal });
  const extender = state.toPlay;

  const rootCtx = new SearchContext(state, vocabulary);
  const rootLegal = rootCtx.legalActions();
  const stats = {
    simulations: 0,
    nodes: 1,
    maxTreeDepth: 0,
    truncatedRollouts: 0,
    solvedNodes: 0,
    boundPrunings: 0,
    rootLowerBound: 0,
    timedOut: false,
    additionalStepsEstimate: null,
  };

  if (rootLegal.length === 0) {
    stats.additionalStepsEstimate = 0;
    return { actionId: null, stats, timedOut: false };
  }

  const deterministicFallback = Math.min(...rootLegal);
  const root = createGpnNode(state);

  try {
    budget.checkTime();
    initializeNodeActions(root, vocabulary, graph, extender, rng, budget);

    for (let sim = 0; sim < simulations; sim++) {
      if (root.solved) break;
      budget.checkTime();

      const node = selectGpn(root, vocabulary, graph, extender, exploration, pnWeight, rng, budget, stats);
      if (node.solved) {
        propagateUp(node, node.lower, extender);
        stats.simulations++;
        continue;
      }

      if (node.untried.length === 0) {
        propagateUp(node, node.mean, extender);
        stats.simulations++;
        continue;
      }

      const actionId = node.untried.pop();
      const ctx = new SearchContext(node.state, vocabulary);
      ctx.make(actionId);
      const expanded = createGpnNode(ctx.snapshot(), node, actionId);
      initializeNodeActions(expanded, vocabulary, graph, extender, rng, budget);

      let totalSampleSteps;
      if (expanded.solved) {
        stats.solvedNodes++;
        totalSampleSteps = expanded.lower;
      } else {
        const playout = graphGuidedPlayout(expanded.state, vocabulary, graph, extender, depthLimit, rng, budget);
        if (playout.truncated) stats.truncatedRollouts++;
        totalSampleSteps = Math.max(expanded.lower, expanded.depth + playout.steps);
      }

      const wasRootSolvedBefore = root.solved;
      node.children.set(actionId, expanded);
      stats.nodes++;
      if (expanded.depth > stats.maxTreeDepth) stats.maxTreeDepth = expanded.depth;
      propagateUp(expanded, totalSampleSteps, extender);
      if (!wasRootSolvedBefore && root.solved) stats.solvedNodes++;
      stats.simulations++;
    }
  } catch (error) {
    if (error instanceof BudgetExhausted) stats.timedOut = true;
    else throw error;
  }

  if (root.children.size === 0) {
    stats.timedOut = true;
    return { actionId: deterministicFallback, stats, timedOut: true };
  }

  stats.rootLowerBound = root.lower;

  // Score-Bounded 根动作选择：
  // 1. 若根节点已精确求解，直接取达到最优精确界的子动作；
  // 2. 否则优先选择已证明安全下界更高（尤其避开 1-2 步断链陷阱，即 lower >= 3）且未被支配的分支，再综合访问次数与均值。
  let bestAction = null;
  let bestTuple = null;

  for (const [actionId, child] of root.children) {
    const notDominated = child.upper >= root.lower ? 1 : 0;
    const safeTier = child.lower >= 3 ? 2 : child.lower >= 2 && !child.solved ? 1 : 0;
    const tuple = root.solved
      ? [child.lower, child.visits, child.mean, -actionId]
      : [notDominated, safeTier, child.lower, child.visits, child.mean, -actionId];

    if (bestTuple === null) {
      bestTuple = tuple;
      bestAction = actionId;
      continue;
    }
    for (let i = 0; i < tuple.length; i++) {
      if (tuple[i] !== bestTuple[i]) {
        if (tuple[i] > bestTuple[i]) {
          bestTuple = tuple;
          bestAction = actionId;
        }
        break;
      }
    }
  }

  const chosenChild = root.children.get(bestAction);
  stats.additionalStepsEstimate = chosenChild.solved ? chosenChild.lower : chosenChild.mean;
  return { actionId: bestAction, stats, timedOut: stats.timedOut };
}
