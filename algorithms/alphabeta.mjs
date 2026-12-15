import { SearchContext } from './state.mjs';
import { SearchBudget, BudgetExhausted } from './budget.mjs';
import { estimateRemainingSteps } from './evaluate.mjs';

// 搜索起点的行动方负责尽量延长接龙，另一方按最早能结束的接法建模。
export function runAlphaBeta(state, vocabulary, options = {}) {
  const { maxDepth = 8, timeLimitMs = 300, nodeLimit = 250000, signal } = options;
  const budget = new SearchBudget({ timeLimitMs, nodeLimit, signal });
  const extender = state.toPlay;
  const stats = {
    nodes: 0,
    completedDepth: 0,
    cutoffs: 0,
    timedOut: false,
    budgetExhausted: false,
    additionalStepsEstimate: null,
  };

  // 只调整搜索顺序。延长方优先检查后续选择多的动作，缩短方反之。
  function orderMoves(ctx, actions, maximizing) {
    if (actions.length < 2) return actions;
    const scored = actions.map((actionId) => {
      budget.visit();
      ctx.make(actionId);
      try {
        return { actionId, replies: ctx.legalActions().length };
      } finally {
        ctx.unmake();
      }
    });
    const direction = maximizing ? -1 : 1;
    scored.sort((a, b) => direction * (a.replies - b.replies) || a.actionId - b.actionId);
    return scored.map(({ actionId }) => actionId);
  }

  let hitDepthLimit = false;
  function minimax(ctx, depth, alpha, beta, ply) {
    budget.visit();
    const actions = ctx.legalActions();
    if (actions.length === 0) return ply;
    if (depth === 0) {
      hitDepthLimit = true;
      return ply + estimateRemainingSteps(actions.length);
    }

    const maximizing = ctx.toPlay === extender;
    let value = maximizing ? -Infinity : Infinity;
    for (const actionId of orderMoves(ctx, actions, maximizing)) {
      ctx.make(actionId);
      let child;
      try {
        child = minimax(ctx, depth - 1, alpha, beta, ply + 1);
      } finally {
        ctx.unmake();
      }
      if (maximizing) {
        value = Math.max(value, child);
        alpha = Math.max(alpha, value);
      } else {
        value = Math.min(value, child);
        beta = Math.min(beta, value);
      }
      if (alpha >= beta) {
        stats.cutoffs++;
        break;
      }
    }
    return value;
  }

  const root = new SearchContext(state, vocabulary);
  const actions = root.legalActions();
  if (actions.length === 0) {
    stats.additionalStepsEstimate = 0;
    return { actionId: null, status: 'no_action', stats, completedDepth: 0, timedOut: false, budgetExhausted: false };
  }

  let actionId = Math.min(...actions);
  const maxUsableDepth = Math.max(1, Math.min(Math.floor(maxDepth), 64));
  try {
    budget.checkTime();
    const orderedRoot = orderMoves(root, actions, true);
    for (let depth = 1; depth <= maxUsableDepth; depth++) {
      budget.checkTime();
      hitDepthLimit = false;
      let bestAction = orderedRoot[0];
      let bestValue = -Infinity;
      for (const action of orderedRoot) {
        root.make(action);
        let value;
        try {
          value = minimax(root, depth - 1, bestValue, Infinity, 1);
        } finally {
          root.unmake();
        }
        // 受 α 截断的返回值可能只是上界。相等时保留已经验证的根动作。
        if (value > bestValue) {
          bestValue = value;
          bestAction = action;
        }
      }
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
