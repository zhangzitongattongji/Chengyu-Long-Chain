import { SearchContext } from './state.mjs';

// 为剩余步数求保守的 Minimax 上下界。截断时仅确认下一步存在。
export function tacticalCheck(state, vocabulary, depth, budget, stats = null, extender = state.toPlay) {
  const ctx = new SearchContext(state, vocabulary);

  function check(remainingDepth) {
    budget.visit();
    if (stats) stats.tacticalNodes++;
    const actions = ctx.legalActions();
    if (actions.length === 0) return { minPlies: 0, maxPlies: 0 };
    if (remainingDepth <= 0) return { minPlies: 1, maxPlies: Infinity };

    const maximizing = ctx.toPlay === extender;
    let minPlies = maximizing ? 0 : Infinity;
    let maxPlies = minPlies;
    for (const action of actions) {
      ctx.make(action);
      let child;
      try {
        child = check(remainingDepth - 1);
      } finally {
        ctx.unmake();
      }
      if (maximizing) {
        minPlies = Math.max(minPlies, 1 + child.minPlies);
        maxPlies = Math.max(maxPlies, 1 + child.maxPlies);
        if (minPlies === remainingDepth + 1 && maxPlies === Infinity) break;
      } else {
        minPlies = Math.min(minPlies, 1 + child.minPlies);
        maxPlies = Math.min(maxPlies, 1 + child.maxPlies);
        if (maxPlies === 1) break;
      }
    }
    return { minPlies, maxPlies };
  }

  return check(depth);
}
