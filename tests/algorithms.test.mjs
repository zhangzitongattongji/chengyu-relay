import test from 'node:test';
import assert from 'node:assert/strict';
import { Vocabulary } from '../vocabulary.mjs';
import { createState, legalActions, applyAction } from '../algorithms/state.mjs';
import { runAlphaBeta } from '../algorithms/alphabeta.mjs';
import { runMcts, createMctsOptions } from '../algorithms/mcts.mjs';
import { runHybrid } from '../algorithms/hybrid.mjs';
import { tacticalCheck } from '../algorithms/tactical.mjs';
import { SearchBudget } from '../algorithms/budget.mjs';
import { decide } from '../algorithms/dispatcher.mjs';

// 四字组合均为构造图结构的虚构测试数据，不加入应用成语词库。
const fixture = (...words) => Vocabulary.fromRows(words.map((word) => ({ word, pinyin: '', explanation: '虚构测试词条' })));

function startState(vocab, opening = '天甲甲甲') {
  const openingId = vocab.wordId(opening);
  return createState({ requiredChar: vocab.last(openingId), usedIds: [openingId], toPlay: 0, vocabHash: vocab.vocabHash });
}

// 独立穷举参考求解器：完整 Minimax，无剪枝，用于核对 α-β 根值。
function exhaustive(state, vocab, depth) {
  const actions = legalActions(state, vocab);
  if (actions.length === 0) return -1;
  if (depth <= 0) {
    const m = actions.length;
    let mean = 0;
    for (const a of actions) {
      const next = applyAction(state, a, vocab);
      mean += Math.log1p(legalActions(next, vocab).length);
    }
    mean /= m;
    return 0.9 * Math.tanh((Math.log1p(m) - mean) / 4);
  }
  let best = -Infinity;
  for (const a of actions) {
    const child = -exhaustive(applyAction(state, a, vocab), vocab, depth - 1);
    if (child > best) best = child;
  }
  return best;
}

test('α-β 与独立穷举在同深度同评价下根值一致', () => {
  const v = fixture('天甲甲甲', '甲乙乙乙', '甲丙丙丙', '乙丁丁丁', '丙戊戊戊', '丁己己己', '戊庚庚庚', '己辛辛辛', '庚壬壬壬', '辛癸癸癸', '壬子子子', '癸丑丑丑', '子寅寅寅', '丑卯卯卯', '寅辰辰辰', '卯巳巳巳');
  const state = startState(v);
  const alphaBeta = runAlphaBeta(state, v, { maxDepth: 4, timeLimitMs: 1000, nodeLimit: 100000 });
  const ref = (() => {
    let best = -Infinity;
    for (const a of legalActions(state, v)) {
      const child = -exhaustive(applyAction(state, a, v), v, 3);
      if (child > best) best = child;
    }
    return best;
  })();
  const chosenValue = -exhaustive(applyAction(state, alphaBeta.actionId, v), v, 3);
  assert.ok(Math.abs(chosenValue - ref) < 1e-9, `chosenValue=${chosenValue} ref=${ref}`);
  assert.equal(alphaBeta.completedDepth, 4);
});

test('α-β 发现前 16 项之外的获胜动作', () => {
  const words = ['天甲甲甲'];
  const distractors = '乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未'.split('');
  for (let i = 0; i < 16; i++) {
    const c = distractors[i];
    words.push(`甲${c}${c}${c}`);
    words.push(`${c}天${c}${c}`);
  }
  words.push('甲杀绝杀');
  const v = fixture(...words);
  const state = startState(v);
  const out = runAlphaBeta(state, v, { maxDepth: 4, timeLimitMs: 2000, nodeLimit: 200000 });
  assert.equal(v.word(out.actionId), '甲杀绝杀');
});

test('α-β 预算耗尽时正确保留最近完整层或标注 completedDepth=0', () => {
  const v = fixture('天甲甲甲', '甲丙丙丙', '甲乙乙乙', '乙丁丁丁', '丙戊戊戊', '丁己己己', '戊庚庚庚');
  const state = startState(v);
  const zeroLayer = runAlphaBeta(state, v, { maxDepth: 6, timeLimitMs: 1000, nodeLimit: 1 });
  assert.equal(zeroLayer.completedDepth, 0);
  assert.equal(zeroLayer.status, 'budget_exhausted');
  assert.equal(zeroLayer.actionId, Math.min(...legalActions(state, v)));

  const partial = runAlphaBeta(state, v, { maxDepth: 10, timeLimitMs: 1000, nodeLimit: 8 });
  assert.ok(partial.completedDepth >= 1 && partial.completedDepth < 10);
  assert.equal(partial.status, 'budget_exhausted');
  assert.equal(partial.stats.timedOut, true);
});

test('MCTS 展开全部根动作且对手视角符号正确（可手算小博弈树）', () => {
  // 根（玩家0）有两个合法动作：
  // 1) 甲胜终局 -> 对手无词可接，玩家0立即获胜（对手视角 value = -1，根视角 +1）
  // 2) 甲败甲甲 -> 对手接 甲胜终局，玩家0必败（对手视角 value = +1，根视角 -1）
  const v = fixture('天甲甲甲', '甲胜终局', '甲败甲甲');
  const state = startState(v);
  const res = runMcts(state, v, createMctsOptions(42, { simulations: 80, rolloutDepth: 8, timeLimitMs: 2000 }), 0);
  assert.equal(v.word(res.actionId), '甲胜终局');
  assert.ok(res.stats.nodes >= 3, '根的两个孩子及后续节点均应被展开');
});

test('MCTS 固定 seed 可复现且访问统计来自四阶段', () => {
  const v = fixture('天甲甲甲', '甲乙乙乙', '甲丙丙丙', '乙丁丁丁', '丙戊戊戊', '丁己己己', '戊庚庚庚', '己辛辛辛', '庚壬壬壬', '辛癸癸癸', '壬子子子', '癸丑丑丑', '子寅寅寅', '丑卯卯卯', '寅辰辰辰', '卯巳巳巳');
  const state = startState(v);
  const opts1 = createMctsOptions(42, { simulations: 200, rolloutDepth: 16, timeLimitMs: 2000 });
  const opts2 = createMctsOptions(42, { simulations: 200, rolloutDepth: 16, timeLimitMs: 2000 });
  const r1 = runMcts(state, v, opts1, 0);
  const r2 = runMcts(state, v, opts2, 0);
  assert.equal(r1.actionId, r2.actionId);
  assert.equal(r1.stats.simulations, 200);
  assert.equal(r2.stats.simulations, 200);
  assert.deepEqual(r1.stats, r2.stats);
  assert.ok(r1.stats.nodes > 2);
});

test('三值战术检查准确区分 WIN、LOSS 与 UNKNOWN（不把深度不足当必败）', () => {
  const v = fixture('天甲甲甲', '甲乙乙乙', '乙丙丙丙', '丙丁丁丁', '丁戊戊戊');
  // 终局无动作 -> LOSS
  const lossState = createState({ requiredChar: '戊', usedIds: [0], toPlay: 0, vocabHash: v.vocabHash });
  assert.equal(tacticalCheck(lossState, v, 2, new SearchBudget({ timeLimitMs: 500 })), 'LOSS');
  // 走一步让对手无词（丁戊戊戊 后无 戊 开头词） -> WIN
  const winState = createState({ requiredChar: '丁', usedIds: [0], toPlay: 0, vocabHash: v.vocabHash });
  assert.equal(tacticalCheck(winState, v, 2, new SearchBudget({ timeLimitMs: 500 })), 'WIN');
  // 超过 2 ply 才能到终局 -> 必须返回 UNKNOWN，不能误判为 LOSS
  const unknownState = startState(v);
  assert.equal(tacticalCheck(unknownState, v, 2, new SearchBudget({ timeLimitMs: 500 })), 'UNKNOWN');
});

test('hybrid 关闭战术检查后与 MCTS 在固定 seed 下行为一致', () => {
  const v = fixture('天甲甲甲', '甲乙乙乙', '甲丙丙丙', '乙丁丁丁', '丙戊戊戊', '丁己己己', '戊庚庚庚', '己辛辛辛', '庚壬壬壬', '辛癸癸癸', '壬子子子', '癸丑丑丑', '子寅寅寅', '丑卯卯卯', '寅辰辰辰', '卯巳巳巳');
  const state = startState(v);
  const mctsOpts = createMctsOptions(7, { simulations: 150, rolloutDepth: 12, timeLimitMs: 2000 });
  const mctsResult = runMcts(state, v, mctsOpts, 0);
  const hybridResult = runHybrid(state, v, { ...createMctsOptions(7, { simulations: 150, rolloutDepth: 12, timeLimitMs: 2000 }), tacticalDepth: 0 });
  assert.equal(mctsResult.actionId, hybridResult.actionId);
  assert.deepEqual(mctsResult.stats, hybridResult.stats);
});

test('hybrid 战术检查产生三值统计且计数精确', () => {
  const v = fixture('天甲甲甲', '甲乙乙乙', '甲丙丙丙', '乙丁丁丁', '丙戊戊戊', '丁己己己', '戊庚庚庚', '己辛辛辛', '庚壬壬壬', '辛癸癸癸', '壬子子子', '癸丑丑丑', '子寅寅寅', '丑卯卯卯', '寅辰辰辰', '卯巳巳巳');
  const state = startState(v);
  const result = runHybrid(state, v, { ...createMctsOptions(11, { simulations: 150, rolloutDepth: 12, timeLimitMs: 2000 }), tacticalDepth: 2 });
  assert.ok(result.stats.tacticalChecks > 0);
  assert.ok(result.stats.tacticalNodes >= result.stats.tacticalChecks);
  assert.equal(result.stats.provenWins + result.stats.provenLosses + result.stats.unknownChecks, result.stats.tacticalChecks);
});

test('状态不可被搜索污染', () => {
  const v = fixture('天甲甲甲', '甲乙乙乙', '甲丙丙丙', '乙丁丁丁');
  const state = startState(v);
  const snapshot = JSON.stringify(state);
  runAlphaBeta(state, v, { maxDepth: 4, timeLimitMs: 1000 });
  runMcts(state, v, createMctsOptions(1, { simulations: 50, rolloutDepth: 8 }), 0);
  assert.equal(JSON.stringify(state), snapshot);
});

test('终局返回 no_action', async () => {
  const v = fixture('甲乙乙乙');
  const state = createState({ requiredChar: '丙', usedIds: [0], toPlay: 0, vocabHash: v.vocabHash });
  const d = await decide({ state, vocabulary: v, algorithm: 'alphabeta', timeLimitMs: 100 });
  assert.equal(d.status, 'no_action');
  assert.equal(d.actionId, null);
});

test('dispatcher 三种搜索算法均返回合法未用动作且仅输出各自真实统计', async () => {
  const v = fixture('天甲甲甲', '甲乙乙乙', '甲丙丙丙', '乙丁丁丁', '丙戊戊戊');
  const state = startState(v);
  for (const alg of ['alphabeta', 'mcts', 'hybrid']) {
    const d = await decide({ state, vocabulary: v, algorithm: alg, timeLimitMs: 500, seed: 3, limits: { simulations: 80, rolloutDepth: 8, maxDepth: 5 } });
    assert.ok(d.actionId !== null, alg);
    assert.equal(v.first(d.actionId), state.requiredChar);
    assert.ok(!state.usedIds.includes(d.actionId));
    if (alg === 'mcts') assert.equal(Object.hasOwn(d.stats, 'completedDepth'), false);
    if (alg === 'alphabeta') assert.equal(Object.hasOwn(d.stats, 'simulations'), false);
  }
});
