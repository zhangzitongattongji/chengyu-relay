import { SearchContext, legalActions, applyAction } from './state.mjs';

// 所有截断评价共用这个有界手工基线；它既不是胜率，也不是终局证明。
export function evaluateContext(context, check = () => {}) {
  const actions = context.legalActions();
  if (actions.length === 0) return -1;
  let replyMean = 0;
  for (const actionId of actions) {
    check();
    context.make(actionId);
    let replies;
    try {
      replies = context.legalActions().length;
    } finally {
      context.unmake();
    }
    replyMean += Math.log1p(replies);
  }
  replyMean /= actions.length;
  return 0.9 * Math.tanh((Math.log1p(actions.length) - replyMean) / 4);
}

export function evaluateState(state, vocabulary, check = () => {}) {
  return evaluateContext(new SearchContext(state, vocabulary), check);
}

export function terminalValue(state, vocabulary) {
  return legalActions(state, vocabulary).length === 0 ? -1 : null;
}

export function heuristicAfterAction(state, actionId, vocabulary) {
  return evaluateState(applyAction(state, actionId, vocabulary), vocabulary);
}
