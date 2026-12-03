import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { loadVocabulary } from '../vocabulary.mjs';
import { createState, legalActions, applyAction } from '../algorithms/state.mjs';
import { decide } from '../algorithms/dispatcher.mjs';

// A/B/C 本地搜索算法对战与局面测试工具（不预填实验结果，每次运行输出真实统计）。
export async function playMatch({
  dictionaryId = 'tiny',
  openingWord = null,
  openingId = null,
  player0 = 'alphabeta',
  player1 = 'mcts',
  timeLimitMs = 100,
  seed = 1,
  maxPlies = 128,
  limits = {},
}) {
  const vocab = loadVocabulary(dictionaryId);
  let chosenOpeningId = openingId;
  if (chosenOpeningId === null || chosenOpeningId === undefined) {
    if (openingWord) {
      chosenOpeningId = vocab.wordId(openingWord);
      if (chosenOpeningId === undefined) throw new Error(`开局词不在词库 ${dictionaryId} 中：${openingWord}`);
    } else {
      chosenOpeningId = vocab.words.findIndex((_, id) => vocab.candidates(vocab.last(id), [id]).length >= 2);
    }
  }
  let state = createState({
    requiredChar: vocab.last(chosenOpeningId),
    usedIds: [chosenOpeningId],
    toPlay: 0,
    vocabHash: vocab.vocabHash,
  });

  const plies = [];
  for (let ply = 0; ply < maxPlies; ply++) {
    const actions = legalActions(state, vocab);
    if (actions.length === 0) {
      return {
        dictionaryId,
        openingWord: vocab.word(chosenOpeningId),
        winner: 1 - state.toPlay,
        winnerAlgorithm: state.toPlay === 0 ? player1 : player0,
        truncated: false,
        plies,
      };
    }
    const algorithm = state.toPlay === 0 ? player0 : player1;
    const decision = await decide({
      state,
      vocabulary: vocab,
      algorithm,
      timeLimitMs,
      seed: seed + ply * 997,
      limits,
    });
    plies.push({
      ply: ply + 1,
      toPlay: state.toPlay,
      algorithm,
      word: decision.word,
      elapsedMs: decision.elapsedMs,
      status: decision.status,
      stats: decision.stats,
    });
    state = applyAction(state, decision.actionId, vocab);
  }

  return {
    dictionaryId,
    openingWord: vocab.word(chosenOpeningId),
    winner: null,
    winnerAlgorithm: null,
    truncated: true,
    plies,
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const { values } = parseArgs({
    options: {
      profile: { type: 'string', default: 'tiny' },
      p0: { type: 'string', default: 'alphabeta' },
      p1: { type: 'string', default: 'hybrid' },
      games: { type: 'string', default: '2' },
      time: { type: 'string', default: '80' },
      seed: { type: 'string', default: '20261202' },
    },
  });
  const vocab = loadVocabulary(values.profile);
  const candidates = vocab.words
    .map((_, id) => id)
    .filter((id) => vocab.candidates(vocab.last(id), [id]).length >= 2);
  const count = Math.max(1, Number(values.games));
  const summary = { profile: values.profile, p0: values.p0, p1: values.p1, games: count, p0Wins: 0, p1Wins: 0, truncated: 0, matches: [] };
  for (let i = 0; i < count; i++) {
    const openingId = candidates[i % candidates.length];
    const match = await playMatch({
      dictionaryId: values.profile,
      openingId,
      player0: values.p0,
      player1: values.p1,
      timeLimitMs: Number(values.time),
      seed: Number(values.seed) + i * 10000,
    });
    if (match.truncated) summary.truncated++;
    else if (match.winner === 0) summary.p0Wins++;
    else if (match.winner === 1) summary.p1Wins++;
    summary.matches.push({ openingWord: match.openingWord, winner: match.winner, plies: match.plies.length, truncated: match.truncated });
  }
  console.log(JSON.stringify(summary, null, 2));
}
