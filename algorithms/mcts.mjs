import { SearchContext } from './state.mjs';
import { SearchBudget, BudgetExhausted } from './budget.mjs';
import { estimateRemainingSteps } from './evaluate.mjs';
import { tacticalCheck } from './tactical.mjs';

export { tacticalCheck } from './tactical.mjs';

// 共享的随机源：固定 seed 可复现，不依赖全局状态。
export function makeRng(seed) {
  let state = seed >>> 0;
  if (state === 0) state = 0x6d2b79f5;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleInPlace(items, rng) {
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = items[i];
    items[i] = items[j];
    items[j] = tmp;
  }
  return items;
}

// 价值始终使用起始方视角的接龙长度。模拟玩家选择倾向短链的分支。
function uctScore(child, parentVisits, maximizing, exploration, scale) {
  if (child.visits === 0) return Infinity;
  const exploitation = (maximizing ? child.mean : -child.mean) / scale;
  const explorationTerm = exploration * Math.sqrt(Math.log(Math.max(1, parentVisits)) / child.visits);
  return exploitation + explorationTerm;
}

function createNode(state, parent = null, actionFromParent = null) {
  return {
    state,
    toPlay: state.toPlay,
    parent,
    actionFromParent,
    depth: parent ? parent.depth + 1 : 0,
    visits: 0,
    valueSum: 0,
    mean: 0,
    untried: null,
    children: new Map(),
  };
}

// 选择阶段：仅当当前节点所有合法动作均已展开且非终局时，才按 UCT 继续向下选择。
function select(root, vocabulary, exploration, scale, rng, budget) {
  let node = root;
  while (true) {
    budget.visit();
    if (node.exactValue !== undefined) {
      return node;
    }
    if (node.untried === null) {
      const actions = new SearchContext(node.state, vocabulary).legalActions();
      // 使用固定随机源打乱未尝试动作顺序，确保全部合法动作均可被无偏探索。
      node.untried = shuffleInPlace(actions.slice(), rng);
    }
    if (node.untried.length > 0 || node.children.size === 0) {
      return node;
    }
    const maximizing = node.toPlay === root.toPlay;
    let best = null;
    let bestScore = -Infinity;
    for (const child of node.children.values()) {
      const score = uctScore(child, node.visits, maximizing, exploration, scale);
      if (score > bestScore || (score === bestScore && (best === null || child.actionFromParent < best.actionFromParent))) {
        bestScore = score;
        best = child;
      }
    }
    node = best;
  }
}

function backpropagate(leaf, totalSteps) {
  let cursor = leaf;
  while (cursor !== null) {
    cursor.visits++;
    cursor.valueSum += totalSteps;
    cursor.mean = cursor.valueSum / cursor.visits;
    cursor = cursor.parent;
  }
}

export function createMctsOptions(seed, config = {}) {
  return {
    seed,
    simulations: config.simulations ?? 25000,
    rolloutDepth: config.rolloutDepth ?? 48,
    exploration: config.exploration ?? 0.35,
    timeLimitMs: config.timeLimitMs,
    nodeLimit: config.nodeLimit,
    signal: config.signal,
  };
}

// Rollout 均匀抽样合法动作，返回从当前模拟节点还能接的步数。
function rollout(leafState, vocabulary, depthLimit, rng, budget) {
  const ctx = new SearchContext(leafState, vocabulary);
  let depth = 0;
  while (true) {
    budget.visit();
    const actions = ctx.legalActions();
    if (actions.length === 0) return { steps: depth, truncated: false };
    if (depth >= depthLimit) {
      return { steps: depth + estimateRemainingSteps(actions.length), truncated: true };
    }
    ctx.make(actions[Math.floor(rng() * actions.length)]);
    depth++;
  }
}

// MCTS 与 hybrid 共用的主循环。tacticalDepth 为 0 时行为与纯 UCT-MCTS 完全一致。
export function runMcts(state, vocabulary, options = {}, tacticalDepth = 0) {
  const { simulations = 25000, rolloutDepth = 48, exploration = 0.35 } = options;
  const depthLimit = Math.max(0, Math.floor(rolloutDepth));
  // 以实际典型续航尺度归一化 UCT 利用项，统计仍然保留原始步数。
  const scale = Math.max(8, Math.min(20, Math.floor(depthLimit / 3) + 2));
  const rng = makeRng(options.seed);
  const budget = new SearchBudget({
    timeLimitMs: options.timeLimitMs ?? 300,
    nodeLimit: options.nodeLimit ?? Infinity,
    signal: options.signal,
  });

  const rootCtx = new SearchContext(state, vocabulary);
  const rootLegal = rootCtx.legalActions();
  const stats = {
    simulations: 0,
    nodes: 1,
    maxTreeDepth: 0,
    truncatedRollouts: 0,
    tacticalChecks: 0,
    resolvedLengths: 0,
    deferredLengths: 0,
    tacticalNodes: 0,
    timedOut: false,
    additionalStepsEstimate: null,
  };

  if (rootLegal.length === 0) {
    stats.additionalStepsEstimate = 0;
    return { actionId: null, stats, timedOut: false };
  }
  const deterministicFallback = Math.min(...rootLegal);
  const root = createNode(state);
  root.untried = shuffleInPlace(rootLegal.slice(), rng);

  try {
    for (let sim = 0; sim < simulations; sim++) {
      budget.checkTime();
      const node = select(root, vocabulary, exploration, scale, rng, budget);

      if (node.exactValue !== undefined) {
        backpropagate(node, node.exactValue);
        stats.simulations++;
        continue;
      }
      if (node.untried.length === 0 && node.children.size === 0) {
        backpropagate(node, node.depth);
        stats.simulations++;
        continue;
      }

      const actionId = node.untried.pop();
      const ctx = new SearchContext(node.state, vocabulary);
      ctx.make(actionId);
      const expanded = createNode(ctx.snapshot(), node, actionId);
      const bounds = tacticalDepth > 0
        ? tacticalCheck(expanded.state, vocabulary, tacticalDepth, budget, stats, root.toPlay)
        : null;
      const exact = bounds && bounds.minPlies === bounds.maxPlies;
      const simulation = exact
        ? { steps: bounds.minPlies, truncated: false }
        : rollout(expanded.state, vocabulary, depthLimit, rng, budget);
      let remaining = simulation.steps;
      if (bounds) {
        remaining = Math.min(bounds.maxPlies, Math.max(bounds.minPlies, remaining));
        stats.tacticalChecks++;
        if (exact) {
          stats.resolvedLengths++;
          expanded.untried = [];
          expanded.exactValue = expanded.depth + remaining;
        } else {
          stats.deferredLengths++;
        }
      }

      // 模拟完成后才记录扩展。用同一条链的总步数更新所有祖先节点。
      node.children.set(actionId, expanded);
      stats.nodes++;
      stats.maxTreeDepth = Math.max(stats.maxTreeDepth, expanded.depth);
      if (simulation.truncated) stats.truncatedRollouts++;
      backpropagate(expanded, expanded.depth + remaining);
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

  // 根动作选择：访问次数最多，同次数比较步数均值，再以最小 wordId 打破平局。
  let bestAction = null;
  let bestVisits = -1;
  let bestRootValue = -Infinity;
  for (const [actionId, child] of root.children) {
    const rootValue = child.mean;
    if (
      child.visits > bestVisits ||
      (child.visits === bestVisits &&
        (rootValue > bestRootValue ||
          (rootValue === bestRootValue && (bestAction === null || actionId < bestAction))))
    ) {
      bestAction = actionId;
      bestVisits = child.visits;
      bestRootValue = rootValue;
    }
  }
  stats.additionalStepsEstimate = bestRootValue;
  return { actionId: bestAction, stats, timedOut: stats.timedOut };
}
