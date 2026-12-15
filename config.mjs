// DeepSeek 官方接口，2026-11-28 核对： https://api-docs.deepseek.com/
// 仅作为历史预留源码保留；课程版四算法模式完全在本地运行，不调用外部大模型 API。
export const DEEPSEEK_BASE_URL = 'https://api.deepseek.com';
export const DEEPSEEK_ENDPOINT = `${DEEPSEEK_BASE_URL}/chat/completions`;
export const DEEPSEEK_MODEL = 'deepseek-flash';
export const DEFAULT_SETTINGS = { provider: 'local', apiKey: '' };
export const APP_VERSION = '2.2.0';
export const APP_PORT = 38766;
export const RULES_VERSION = 'idiom-chain-v1';
export const OBJECTIVE_VERSION = 'chain-length-v1';
export const DEFAULT_ALGORITHM = 'alphabeta';
export const DEFAULT_DICTIONARY = 'full';
export const SEARCH_CONFIG = Object.freeze({
  timeLimitMs: 300,
  workerTimeoutMs: 5000,
  alphabeta: { maxDepth: 8, nodeLimit: 250000 },
  expectimax: { maxDepth: 7, nodeLimit: 250000, riskWeight: 0.15, chanceBranchCap: 20, maxBranchCap: 36 },
  gpn_mcts: { simulations: 50000, rolloutDepth: 36, exploration: 0.45, pnWeight: 0.35 },
  mcts: { simulations: 25000, rolloutDepth: 48, exploration: 0.35 },
  hybrid: { simulations: 25000, rolloutDepth: 48, exploration: 0.35, tacticalDepth: 2 },
});
export const GUMBEL_CONFIG = Object.freeze({
  modelDir: 'models/gumbel-graph',
  protocolVersion: 2,
  encoderVersion: 'gumbel-graph-edge-v1',
  edgeFeatureDim: 12,
  requestTimeoutMs: 10000,
  handshakeTimeoutMs: 30000,
});
export const KLENT_CONFIG = GUMBEL_CONFIG;
