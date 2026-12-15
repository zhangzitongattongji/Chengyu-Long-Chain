export const ALGORITHM_DEFINITIONS = Object.freeze([
  {
    id: 'alphabeta',
    name: 'α-β 搜索',
    description: '教材基础：迭代加深与 α-β 剪枝，按最坏对手建模评估接龙步数',
  },
  {
    id: 'expectimax',
    name: '图核 Expectimax',
    description: '教材扩展：期望对手建模，融合有向图强连通核启发式与置换表',
  },
  {
    id: 'gpn_mcts',
    name: '证明数 GPN-MCTS',
    description: '前沿论文：广义证明数 PNMax 偏置结合得分上下界剪枝的树搜索',
  },
  {
    id: 'gumbel',
    name: 'Gumbel 图策略网络',
    description: '深度强化学习：有向图边特征双头网络与 Sequential Halving 规划',
  },
]);

export const TRAINED_ALGORITHM_ID = 'gumbel';
export const ALGORITHM_IDS = Object.freeze(ALGORITHM_DEFINITIONS.map((item) => item.id));

export function buildAlgorithmsMeta(modelAvailability) {
  return ALGORITHM_DEFINITIONS.map((item) => {
    if (item.id !== TRAINED_ALGORITHM_ID) {
      return { ...item, available: true, status: 'ready' };
    }
    return {
      ...item,
      available: Boolean(modelAvailability?.available),
      status: modelAvailability?.status || 'missing_weights',
      reason: modelAvailability?.reason || '未训练／未安装权重，暂不可用',
      ...(modelAvailability?.modelId ? { modelId: modelAvailability.modelId } : {}),
      ...(modelAvailability?.dictionaryId ? { dictionaryId: modelAvailability.dictionaryId } : {}),
    };
  });
}
