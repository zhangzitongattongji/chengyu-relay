import { runMcts } from './mcts.mjs';

// MCTS-Minimax 混合版：与 MCTS 共用 UCT、rollout、seed 和预算。
// 每次扩展新节点后执行 2 ply 三值终局检查；tacticalDepth 作为配置。
export function runHybrid(state, vocabulary, options = {}) {
  const { tacticalDepth = 2, ...mctsOptions } = options;
  return runMcts(state, vocabulary, mctsOptions, tacticalDepth);
}
