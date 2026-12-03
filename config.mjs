// DeepSeek 官方接口，2026-11-28 核对： https://api-docs.deepseek.com/
// 仅作为历史预留源码保留；课程版四算法模式完全在本地运行，不调用外部大模型 API。
export const DEEPSEEK_BASE_URL = 'https://api.deepseek.com';
export const DEEPSEEK_ENDPOINT = `${DEEPSEEK_BASE_URL}/chat/completions`;
export const DEEPSEEK_MODEL = 'deepseek-flash';
export const DEFAULT_SETTINGS = { provider: 'local', apiKey: '' };
export const APP_VERSION = '2.0.0';
export const RULES_VERSION = 'idiom-chain-v1';
export const DEFAULT_ALGORITHM = 'alphabeta';
export const DEFAULT_DICTIONARY = 'full';
export const SEARCH_CONFIG = Object.freeze({
  timeLimitMs: 300,
  workerTimeoutMs: 5000,
  alphabeta: { maxDepth: 8, nodeLimit: 250000 },
  mcts: { simulations: 1200, rolloutDepth: 48, exploration: 1.4142135623730951 },
  hybrid: { simulations: 1200, rolloutDepth: 48, exploration: 1.4142135623730951, tacticalDepth: 2 },
});
export const KLENT_CONFIG = Object.freeze({
  modelDir: 'models/klent',
  protocolVersion: 1,
  encoderVersion: 'klent-used-required-toplay-v1',
  requestTimeoutMs: 10000,
  handshakeTimeoutMs: 30000,
});
