import { performance } from 'node:perf_hooks';
import { runAlphaBeta } from './alphabeta.mjs';
import { runExpectimax } from './expectimax.mjs';
import { runGpnMcts } from './gpn-mcts.mjs';
import { runMcts, createMctsOptions } from './mcts.mjs';
import { runHybrid } from './hybrid.mjs';
import { legalActions } from './state.mjs';

// 统一异步决策入口：state + algorithm + timeLimitMs + seed + limits。
// 输入状态不可被搜索污染；无合法动作才返回 status=no_action。
export async function decide({
  state,
  vocabulary,
  algorithm,
  timeLimitMs,
  seed = 1,
  limits = {},
  klentClient = null,
  gumbelClient = null,
  gameId = null,
  revision = 0,
}) {
  const start = performance.now();
  const actions = legalActions(state, vocabulary);
  if (actions.length === 0) {
    return {
      actionId: null,
      word: null,
      requestedAlgorithm: algorithm,
      executedAlgorithm: algorithm,
      reason: '当前局面没有合法动作。',
      elapsedMs: 0,
      status: 'no_action',
      stats: {},
    };
  }

  if (algorithm === 'gumbel' || algorithm === 'klent') {
    const client = gumbelClient || klentClient;
    if (!client) {
      throw new Error('Gumbel 图策略网络本地推理客户端未就绪。');
    }
    return client.decide({ state, vocabulary, gameId, revision, timeLimitMs });
  }

  let result;
  switch (algorithm) {
    case 'alphabeta': {
      const out = runAlphaBeta(state, vocabulary, {
        maxDepth: limits.maxDepth,
        timeLimitMs,
        nodeLimit: limits.nodeLimit,
      });
      result = {
        actionId: out.actionId,
        status: out.status,
        completedDepth: out.completedDepth,
        stats: {
          nodes: out.stats.nodes,
          completedDepth: out.stats.completedDepth,
          cutoffs: out.stats.cutoffs,
          timedOut: out.stats.timedOut,
          additionalStepsEstimate: out.stats.additionalStepsEstimate,
        },
        timedOut: out.timedOut,
      };
      break;
    }
    case 'expectimax': {
      const out = runExpectimax(state, vocabulary, {
        maxDepth: limits.maxDepth,
        timeLimitMs,
        nodeLimit: limits.nodeLimit,
        riskWeight: limits.riskWeight,
        chanceBranchCap: limits.chanceBranchCap,
        maxBranchCap: limits.maxBranchCap,
      });
      result = {
        actionId: out.actionId,
        status: out.status,
        completedDepth: out.completedDepth,
        stats: {
          nodes: out.stats.nodes,
          completedDepth: out.stats.completedDepth,
          ttHits: out.stats.ttHits,
          sccCoreHits: out.stats.sccCoreHits,
          timedOut: out.stats.timedOut,
          additionalStepsEstimate: out.stats.additionalStepsEstimate,
        },
        timedOut: out.timedOut,
      };
      break;
    }
    case 'gpn_mcts': {
      const out = runGpnMcts(state, vocabulary, {
        simulations: limits.simulations,
        rolloutDepth: limits.rolloutDepth,
        exploration: limits.exploration,
        pnWeight: limits.pnWeight,
        timeLimitMs,
        nodeLimit: limits.nodeLimit,
        seed,
      });
      result = {
        actionId: out.actionId,
        status: out.timedOut ? 'budget_exhausted' : 'ok',
        stats: {
          simulations: out.stats.simulations,
          nodes: out.stats.nodes,
          maxTreeDepth: out.stats.maxTreeDepth,
          solvedNodes: out.stats.solvedNodes,
          boundPrunings: out.stats.boundPrunings,
          rootLowerBound: out.stats.rootLowerBound,
          truncatedRollouts: out.stats.truncatedRollouts,
          timedOut: out.stats.timedOut,
          additionalStepsEstimate: out.stats.additionalStepsEstimate,
        },
        timedOut: out.timedOut,
      };
      break;
    }
    case 'mcts': {
      const out = runMcts(
        state,
        vocabulary,
        createMctsOptions(seed, { ...limits, timeLimitMs, nodeLimit: limits.nodeLimit }),
        0,
      );
      result = {
        actionId: out.actionId,
        status: out.timedOut ? 'budget_exhausted' : 'ok',
        stats: {
          simulations: out.stats.simulations,
          nodes: out.stats.nodes,
          maxTreeDepth: out.stats.maxTreeDepth,
          truncatedRollouts: out.stats.truncatedRollouts,
          timedOut: out.stats.timedOut,
          additionalStepsEstimate: out.stats.additionalStepsEstimate,
        },
        timedOut: out.timedOut,
      };
      break;
    }
    case 'hybrid': {
      const out = runHybrid(state, vocabulary, {
        ...createMctsOptions(seed, limits),
        timeLimitMs,
        nodeLimit: limits.nodeLimit,
        tacticalDepth: limits.tacticalDepth ?? 2,
      });
      result = {
        actionId: out.actionId,
        status: out.timedOut ? 'budget_exhausted' : 'ok',
        stats: out.stats,
        timedOut: out.timedOut,
      };
      break;
    }
    default:
      throw new Error(`未知算法：${algorithm}`);
  }

  const actionId = result.actionId;
  const word = actionId === null ? null : vocabulary.word(actionId);
  const reason = buildReason(algorithm, result);
  return {
    actionId,
    word,
    requestedAlgorithm: algorithm,
    executedAlgorithm: algorithm,
    reason,
    elapsedMs: Math.round(performance.now() - start),
    status: result.status,
    stats: result.stats,
  };
}

function buildReason(algorithm, result) {
  const s = result.stats || {};
  if (result.status === 'no_action') return '当前局面没有合法动作。';
  const estimate = Number.isFinite(s.additionalStepsEstimate)
    ? `估计从当前局面可再接 ${Number(s.additionalStepsEstimate.toFixed(1))} 步（含本步）。`
    : '当前预算内未得到步数估计，按确定性规则选择一个合法动作。';
  if (algorithm === 'alphabeta') {
    return `α-β 搜索完成 ${result.completedDepth} 层，剪枝 ${s.cutoffs} 次。${estimate}`;
  }
  if (algorithm === 'expectimax') {
    return `图核 Expectimax 完成 ${result.completedDepth} 层，置换表命中 ${s.ttHits} 次。${estimate}`;
  }
  if (algorithm === 'gpn_mcts') {
    return `GPN-MCTS 完成 ${s.simulations} 次模拟，算清精确节点 ${s.solvedNodes} 个，上下界剪枝 ${s.boundPrunings} 次。${estimate}`;
  }
  if (algorithm === 'mcts') {
    return `UCT-MCTS 完成 ${s.simulations} 次模拟，最大树深 ${s.maxTreeDepth}。${estimate}`;
  }
  if (algorithm === 'hybrid') {
    return `MCTS-Minimax 完成 ${s.simulations} 次模拟，浅层检查确定步数 ${s.resolvedLengths} 次。${estimate}`;
  }
  return '本地算法决策。';
}
