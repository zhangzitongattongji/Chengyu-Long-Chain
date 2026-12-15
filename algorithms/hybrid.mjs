import { runMcts } from './mcts.mjs';

// MCTS-Minimax 混合版：与 MCTS 共用 UCT、rollout、seed 和预算。
// 每次扩展时用浅层 Minimax 确定剩余步数的范围，范围确定时跳过随机模拟。
export function runHybrid(state, vocabulary, options = {}) {
  const { tacticalDepth = 2, ...mctsOptions } = options;
  return runMcts(state, vocabulary, mctsOptions, tacticalDepth);
}
