import { SearchContext } from './state.mjs';
import { SearchBudget, BudgetExhausted } from './budget.mjs';
import { evaluateContext } from './evaluate.mjs';

// 迭代加深 Negamax + α-β + 走法排序。节点值为当前行动方视角。
// 无合法动作返回 -1；递归跨玩家取负值。终局优先于深度截断。
export function runAlphaBeta(state, vocabulary, options = {}) {
  const { maxDepth = 8, timeLimitMs = 300, nodeLimit = 250000, signal } = options;
  const budget = new SearchBudget({ timeLimitMs, nodeLimit, signal });

  const stats = { nodes: 0, completedDepth: 0, cutoffs: 0, timedOut: false, budgetExhausted: false };

  // 走法排序：立即获胜优先，其次按对手接法数升序，同分按最小 wordId；只改顺序，不裁掉动作。
  function orderMoves(ctx, actionIds) {
    const scored = actionIds.map((actionId) => {
      budget.visit();
      ctx.make(actionId);
      let replies;
      let winning = false;
      try {
        const opponentActions = ctx.legalActions();
        if (opponentActions.length === 0) winning = true;
        replies = opponentActions.length;
      } finally {
        ctx.unmake();
      }
      return { actionId, winning, replies };
    });
    scored.sort((a, b) => {
      if (a.winning !== b.winning) return a.winning ? -1 : 1;
      if (a.replies !== b.replies) return a.replies - b.replies;
      return a.actionId - b.actionId;
    });
    return scored.map((x) => x.actionId);
  }

  function negamax(ctx, depth, alpha, beta) {
    budget.visit();
    const actions = ctx.legalActions();
    if (actions.length === 0) return -1; // 无合法动作：当前行动方输。
    if (depth <= 0) {
      return evaluateContext(ctx, () => budget.visit());
    }
    let value = -Infinity;
    let alphaLocal = alpha;
    for (const actionId of orderMoves(ctx, actions)) {
      ctx.make(actionId);
      let child;
      try {
        child = -negamax(ctx, depth - 1, -beta, -alphaLocal);
      } finally {
        ctx.unmake();
      }
      if (child > value) value = child;
      if (value > alphaLocal) alphaLocal = value;
      if (alphaLocal >= beta) { stats.cutoffs++; break; }
    }
    return value;
  }

  const rootCtx = new SearchContext(state, vocabulary);
  const rootActions = rootCtx.legalActions();
  if (rootActions.length === 0) {
    return { actionId: null, status: 'no_action', stats, completedDepth: 0, timedOut: false, budgetExhausted: false };
  }
  const deterministicFallback = Math.min(...rootActions);

  // 迭代加深：每次完整完成一层后保存根决策。
  let lastComplete = null;
  let completedDepth = 0;
  let timedOut = false;
  let budgetExhausted = false;
  const maxUsableDepth = Math.max(1, Math.min(maxDepth, 64));
  try {
    for (let depth = 1; depth <= maxUsableDepth; depth++) {
      budget.checkTime();
      const orderedRoot = orderMoves(rootCtx, rootActions);
      let alpha = -Infinity;
      const ranked = [];
      for (const actionId of orderedRoot) {
        rootCtx.make(actionId);
        let value;
        try {
          value = -negamax(rootCtx, depth - 1, -Infinity, -alpha);
        } finally {
          rootCtx.unmake();
        }
        if (value > alpha) alpha = value;
        ranked.push({ actionId, value });
      }
      // 当前层已完整完成；记录根决策。
      ranked.sort((a, b) => b.value - a.value || a.actionId - b.actionId);
      lastComplete = ranked[0];
      completedDepth = depth;
      // 若已证明必胜，提前结束迭代。
      if (lastComplete.value === 1) break;
    }
  } catch (error) {
    if (error instanceof BudgetExhausted) {
      timedOut = true;
      budgetExhausted = error.reason !== 'aborted';
    } else {
      throw error;
    }
  }

  stats.nodes = budget.nodes;
  stats.completedDepth = completedDepth;
  stats.timedOut = timedOut;
  stats.budgetExhausted = budgetExhausted;

  if (!lastComplete) {
    // 一层都未完成：按确定性合法规则回退（最小 wordId），不再消耗预算且不宣称完成搜索。
    return {
      actionId: deterministicFallback,
      status: 'budget_exhausted',
      completedDepth: 0,
      stats,
      timedOut: true,
      budgetExhausted: true,
    };
  }

  return {
    actionId: lastComplete.actionId,
    status: timedOut ? 'budget_exhausted' : 'ok',
    completedDepth,
    stats,
    timedOut,
    budgetExhausted,
  };
}
