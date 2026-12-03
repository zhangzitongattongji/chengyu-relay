export const ALGORITHM_DEFINITIONS = Object.freeze([
  {
    id: 'alphabeta',
    name: 'α-β 搜索',
    description: '迭代加深 Minimax + α-β 剪枝 + 走法排序',
  },
  {
    id: 'mcts',
    name: 'UCT-MCTS',
    description: '选择、扩展、模拟、回传',
  },
  {
    id: 'hybrid',
    name: 'MCTS-Minimax',
    description: 'MCTS 新扩展节点的 2 ply 三值终局检查',
  },
  {
    id: 'klent',
    name: 'KLENT 自我对弈模型',
    description: '加载你自行训练并安装的本地模型',
  },
]);

export const ALGORITHM_IDS = Object.freeze(ALGORITHM_DEFINITIONS.map((item) => item.id));

export function buildAlgorithmsMeta(klentAvailability) {
  return ALGORITHM_DEFINITIONS.map((item) => {
    if (item.id !== 'klent') {
      return { ...item, available: true, status: 'ready' };
    }
    return {
      ...item,
      available: Boolean(klentAvailability?.available),
      status: klentAvailability?.status || 'missing_weights',
      reason: klentAvailability?.reason || '未训练／未安装权重，暂不可用',
      ...(klentAvailability?.modelId ? { modelId: klentAvailability.modelId } : {}),
      ...(klentAvailability?.dictionaryId ? { dictionaryId: klentAvailability.dictionaryId } : {}),
    };
  });
}
