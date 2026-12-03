import { performance } from 'node:perf_hooks';
import { runAlphaBeta } from './alphabeta.mjs';
import { runMcts, createMctsOptions } from './mcts.mjs';
import { runHybrid } from './hybrid.mjs';
import { legalActions } from './state.mjs';

// 统一异步决策入口：state + algorithm + timeLimitMs + seed + limits。
// 输入状态不可被搜索污染；无合法动作才返回 status=no_action。
export async function decide({ state, vocabulary, algorithm, timeLimitMs, seed = 1, limits = {}, klentClient = null, gameId = null, revision = 0 }) {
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

  if (algorithm === 'klent') {
    if (!klentClient) {
      throw new Error('KLENT 本地推理客户端未就绪。');
    }
    return klentClient.decide({ state, vocabulary, gameId, revision, timeLimitMs });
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
  if (algorithm === 'alphabeta') {
    if (result.status === 'budget_exhausted' && (result.completedDepth || 0) === 0) {
      return 'α-β 搜索在预算内未完成任何一层（completedDepth=0），按确定性合法规则回退，不宣称完成搜索。';
    }
    const cut = s.timedOut ? '（预算耗尽，保留最近完成层）' : '';
    return `α-β 搜索完成 ${result.completedDepth} 层，访问 ${s.nodes} 个节点，发生 ${s.cutoffs} 次剪枝。${cut}`;
  }
  if (algorithm === 'mcts') {
    return `UCT-MCTS 完成 ${s.simulations} 次模拟，构建 ${s.nodes} 个节点，最大树深 ${s.maxTreeDepth}，截断 rollout ${s.truncatedRollouts} 次。`;
  }
  if (algorithm === 'hybrid') {
    return `MCTS-Minimax 完成 ${s.simulations} 次模拟；战术检查 ${s.tacticalChecks} 次（证明胜 ${s.provenWins}、证明负 ${s.provenLosses}、未知 ${s.unknownChecks}）。`;
  }
  return '本地算法决策。';
}
