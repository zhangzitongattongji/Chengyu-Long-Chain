import { SearchContext, legalActions, applyAction } from './state.mjs';

// 搜索截断时至少还能合法接一步。备选越多，估计值越接近两步。
export function estimateRemainingSteps(legalCount) {
  return legalCount === 0 ? 0 : 1 + (legalCount - 1) / (legalCount + 3);
}

export function evaluateContext(context, check = () => {}) {
  check();
  return estimateRemainingSteps(context.legalActions().length);
}

export function evaluateState(state, vocabulary, check = () => {}) {
  return evaluateContext(new SearchContext(state, vocabulary), check);
}

export function terminalValue(state, vocabulary) {
  return legalActions(state, vocabulary).length === 0 ? 0 : null;
}

export function heuristicAfterAction(state, actionId, vocabulary) {
  return evaluateState(applyAction(state, actionId, vocabulary), vocabulary);
}
