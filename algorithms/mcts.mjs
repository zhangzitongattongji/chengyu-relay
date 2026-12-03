import { SearchContext } from './state.mjs';
import { SearchBudget, BudgetExhausted } from './budget.mjs';
import { evaluateContext } from './evaluate.mjs';

// 共享的随机源：固定 seed 可复现，不依赖全局状态。
export function makeRng(seed) {
  let state = seed >>> 0;
  if (state === 0) state = 0x6d2b79f5;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleInPlace(items, rng) {
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = items[i];
    items[i] = items[j];
    items[j] = tmp;
  }
  return items;
}

// 统一的 UCT 选择：-child.mean + c*sqrt(log(parent.visits)/child.visits)。
// child.mean 是 child 节点行动方（对手）视角的价值，因此父节点视角取 -child.mean。
// 未访问孩子独立优先处理，避免除零。
function uctScore(child, parentVisits, exploration) {
  if (child.visits === 0) return Infinity;
  const exploitation = -child.mean;
  const explorationTerm = exploration * Math.sqrt(Math.log(Math.max(1, parentVisits)) / child.visits);
  return exploitation + explorationTerm;
}

function createNode(state, parent = null, actionFromParent = null) {
  return {
    state,
    toPlay: state.toPlay,
    parent,
    actionFromParent,
    depth: parent ? parent.depth + 1 : 0,
    visits: 0,
    valueSum: 0,
    mean: 0,
    untried: null,
    children: new Map(),
  };
}

// 选择阶段：仅当当前节点所有合法动作均已展开且非终局时，才按 UCT 继续向下选择。
function select(root, vocabulary, exploration, rng, budget) {
  let node = root;
  while (true) {
    if (node.untried === null) {
      budget.visit();
      const actions = new SearchContext(node.state, vocabulary).legalActions();
      // 使用固定随机源打乱未尝试动作顺序，确保全部合法动作均可被无偏探索。
      node.untried = shuffleInPlace(actions.slice(), rng);
    }
    if (node.untried.length > 0 || node.children.size === 0) {
      return node;
    }
    let best = null;
    let bestScore = -Infinity;
    for (const child of node.children.values()) {
      const score = uctScore(child, node.visits, exploration);
      if (score > bestScore || (score === bestScore && (best === null || child.actionFromParent < best.actionFromParent))) {
        bestScore = score;
        best = child;
      }
    }
    node = best;
  }
}

function backpropagate(leaf, leafPerspectiveValue) {
  let cursor = leaf;
  let sign = 1;
  while (cursor !== null) {
    cursor.visits++;
    cursor.valueSum += sign * leafPerspectiveValue;
    cursor.mean = cursor.valueSum / cursor.visits;
    cursor = cursor.parent;
    sign = -sign;
  }
}

export function createMctsOptions(seed, config = {}) {
  return {
    seed,
    simulations: config.simulations ?? 1200,
    rolloutDepth: config.rolloutDepth ?? 48,
    exploration: config.exploration ?? 1.4142135623730951,
    timeLimitMs: config.timeLimitMs,
    nodeLimit: config.nodeLimit,
    signal: config.signal,
  };
}

// rollout 在合法动作中均匀采样；真实终局返回行动方视角 ±1，达到上限返回共享 h(s)。
// 返回值统一转换为 leafState.toPlay（起始模拟节点行动方）的视角。
function rollout(leafState, vocabulary, depthLimit, rng, budget) {
  const ctx = new SearchContext(leafState, vocabulary);
  let sign = 1;
  for (let depth = 0; depth < depthLimit; depth++) {
    budget.visit();
    const actions = ctx.legalActions();
    if (actions.length === 0) {
      // 当前 ctx.toPlay 无合法动作输掉（-1），换算回 leafState.toPlay 视角为 sign * (-1)。
      return { value: sign * (-1), truncated: false };
    }
    const action = actions[Math.floor(rng() * actions.length)];
    ctx.make(action);
    sign = -sign;
  }
  const leafEstimate = evaluateContext(ctx, () => budget.visit());
  return { value: sign * leafEstimate, truncated: true };
}

// 2 ply 三值终局检查：LOSS / WIN / UNKNOWN，按当前检查节点行动方视角。
export function tacticalCheck(state, vocabulary, depth, budget, stats = null) {
  const ctx = new SearchContext(state, vocabulary);
  return tacticalCheckContext(ctx, depth, budget, stats);
}

function tacticalCheckContext(ctx, depth, budget, stats) {
  budget.visit();
  if (stats) stats.tacticalNodes++;
  const actions = ctx.legalActions();
  if (actions.length === 0) return 'LOSS';
  if (depth <= 0) return 'UNKNOWN';
  let allWin = true;
  for (const action of actions) {
    ctx.make(action);
    let result;
    try {
      result = tacticalCheckContext(ctx, depth - 1, budget, stats);
    } finally {
      ctx.unmake();
    }
    if (result === 'LOSS') return 'WIN';
    if (result !== 'WIN') allWin = false;
  }
  return allWin ? 'LOSS' : 'UNKNOWN';
}

// MCTS 与 hybrid 共用的主循环。tacticalDepth 为 0 时行为与纯 UCT-MCTS 完全一致。
export function runMcts(state, vocabulary, options, tacticalDepth = 0) {
  const { simulations, rolloutDepth, exploration } = options;
  const rng = makeRng(options.seed);
  const budget = new SearchBudget({
    timeLimitMs: options.timeLimitMs ?? 300,
    nodeLimit: options.nodeLimit ?? Infinity,
    signal: options.signal,
  });

  const rootCtx = new SearchContext(state, vocabulary);
  const rootLegal = rootCtx.legalActions();
  const stats = {
    simulations: 0,
    nodes: 1,
    maxTreeDepth: 0,
    truncatedRollouts: 0,
    tacticalChecks: 0,
    provenWins: 0,
    provenLosses: 0,
    unknownChecks: 0,
    tacticalNodes: 0,
    timedOut: false,
  };

  if (rootLegal.length === 0) {
    return { actionId: null, stats, timedOut: false };
  }
  const deterministicFallback = Math.min(...rootLegal);
  const root = createNode(state, null, null);

  try {
    for (let sim = 0; sim < simulations; sim++) {
      budget.checkTime();
      const node = select(root, vocabulary, exploration, rng, budget);

      // 若选中节点无合法动作且无子节点，则为真实终局：该节点行动方输（-1），向整条祖先链回传。
      if (node.untried.length === 0 && node.children.size === 0) {
        backpropagate(node, -1);
        stats.simulations++;
        continue;
      }

      // 扩展：从未展开合法动作中取出一个创建新子节点。
      const actionId = node.untried.pop();
      const childState = (() => {
        const ctx = new SearchContext(node.state, vocabulary);
        ctx.make(actionId);
        return ctx.snapshot();
      })();
      const expanded = createNode(childState, node, actionId);
      node.children.set(actionId, expanded);
      stats.nodes++;
      if (expanded.depth > stats.maxTreeDepth) stats.maxTreeDepth = expanded.depth;

      // 评估 / 模拟（值均为 expanded.toPlay 视角）。
      let value;
      let truncated = false;
      if (tacticalDepth > 0) {
        stats.tacticalChecks++;
        const result = tacticalCheck(expanded.state, vocabulary, tacticalDepth, budget, stats);
        if (result === 'WIN') {
          value = 1;
          stats.provenWins++;
        } else if (result === 'LOSS') {
          value = -1;
          stats.provenLosses++;
        } else {
          stats.unknownChecks++;
          const rolloutResult = rollout(expanded.state, vocabulary, rolloutDepth, rng, budget);
          value = rolloutResult.value;
          truncated = rolloutResult.truncated;
        }
      } else {
        const rolloutResult = rollout(expanded.state, vocabulary, rolloutDepth, rng, budget);
        value = rolloutResult.value;
        truncated = rolloutResult.truncated;
      }
      if (truncated) stats.truncatedRollouts++;

      // 回传至根节点：每跨一层反号。
      backpropagate(expanded, value);
      stats.simulations++;
    }
  } catch (error) {
    if (error instanceof BudgetExhausted) stats.timedOut = true;
    else throw error;
  }

  if (root.children.size === 0) {
    return { actionId: deterministicFallback, stats, timedOut: true };
  }

  // 根动作选择：访问次数最多；同次数比较根玩家视角均值（-child.mean）；再以最小 wordId 打破平局。
  let bestAction = null;
  let bestVisits = -1;
  let bestRootValue = -Infinity;
  for (const [actionId, child] of root.children) {
    const rootValue = -child.mean;
    if (
      child.visits > bestVisits ||
      (child.visits === bestVisits &&
        (rootValue > bestRootValue ||
          (rootValue === bestRootValue && (bestAction === null || actionId < bestAction))))
    ) {
      bestAction = actionId;
      bestVisits = child.visits;
      bestRootValue = rootValue;
    }
  }
  return { actionId: bestAction, stats, timedOut: stats.timedOut };
}
