// 词库汉字有向图离线结构分析：Tarjan 强连通分量（SCC）与迭代死胡同剥离（Peeling Core）。
// 按 vocabHash 缓存，29,502 词完整词库仅需计算一次（约数毫秒），供扩展搜索与图启发使用。

const analysisCache = new Map();

export function analyzeVocabularyGraph(vocabulary) {
  const cacheKey = `${vocabulary.dictionaryId}:${vocabulary.vocabHash}`;
  if (analysisCache.has(cacheKey)) {
    return analysisCache.get(cacheKey);
  }

  const chars = vocabulary.characters;
  const charCount = chars.length;
  const charToIdx = new Map(chars.map((ch, idx) => [ch, idx]));
  const wordCount = vocabulary.size;

  const wordFirstIdx = new Int32Array(wordCount);
  const wordLastIdx = new Int32Array(wordCount);
  const outWords = Array.from({ length: charCount }, () => []);
  const outTargets = Array.from({ length: charCount }, () => []);
  const inSources = Array.from({ length: charCount }, () => []);

  for (let wid = 0; wid < wordCount; wid++) {
    const u = charToIdx.get(vocabulary.first(wid));
    const v = charToIdx.get(vocabulary.last(wid));
    wordFirstIdx[wid] = u;
    wordLastIdx[wid] = v;
    outWords[u].push(wid);
    outTargets[u].push(v);
    inSources[v].push(u);
  }

  const initOutDeg = new Int32Array(charCount);
  for (let u = 0; u < charCount; u++) {
    initOutDeg[u] = outWords[u].length;
  }

  // 1. 迭代剥离死胡同（Peeling / Escape Horizon）：
  // coreLevel = 0 表示无后继死胡同；coreLevel = k 表示最多 k 步必入死胡同；
  // coreLevel = maxCore（存活在有向环核内）表示静态图上具备循环逃生通道。
  const MAX_CORE = 16;
  const remOut = Int32Array.from(initOutDeg);
  const coreLevel = new Int32Array(charCount).fill(MAX_CORE);
  let frontier = [];
  for (let u = 0; u < charCount; u++) {
    if (remOut[u] === 0) {
      coreLevel[u] = 0;
      frontier.push(u);
    }
  }
  let level = 1;
  while (frontier.length > 0 && level < MAX_CORE) {
    const nextFrontier = [];
    for (const deadChar of frontier) {
      for (const prev of inSources[deadChar]) {
        if (coreLevel[prev] !== MAX_CORE) continue;
        remOut[prev]--;
        if (remOut[prev] <= 0) {
          coreLevel[prev] = level;
          nextFrontier.push(prev);
        }
      }
    }
    frontier = nextFrontier;
    level++;
  }

  // 2. Tarjan 强连通分量（SCC）分解（非递归实现，防止深递归栈溢出）
  const index = new Int32Array(charCount).fill(-1);
  const lowlink = new Int32Array(charCount).fill(0);
  const onStack = new Uint8Array(charCount);
  const sccId = new Int32Array(charCount).fill(-1);
  const sccSizes = [];
  const tarjanStack = [];
  const callStack = [];
  let currentIndex = 0;

  for (let start = 0; start < charCount; start++) {
    if (index[start] !== -1) continue;
    index[start] = lowlink[start] = currentIndex++;
    onStack[start] = 1;
    tarjanStack.push(start);
    callStack.push({ u: start, edgeIdx: 0 });

    while (callStack.length > 0) {
      const frame = callStack[callStack.length - 1];
      const u = frame.u;
      const targets = outTargets[u];
      if (frame.edgeIdx < targets.length) {
        const v = targets[frame.edgeIdx++];
        if (index[v] === -1) {
          index[v] = lowlink[v] = currentIndex++;
          onStack[v] = 1;
          tarjanStack.push(v);
          callStack.push({ u: v, edgeIdx: 0 });
        } else if (onStack[v]) {
          if (index[v] < lowlink[u]) lowlink[u] = index[v];
        }
      } else {
        callStack.pop();
        if (callStack.length > 0) {
          const parent = callStack[callStack.length - 1].u;
          if (lowlink[u] < lowlink[parent]) lowlink[parent] = lowlink[u];
        }
        if (lowlink[u] === index[u]) {
          const id = sccSizes.length;
          let size = 0;
          while (true) {
            const w = tarjanStack.pop();
            onStack[w] = 0;
            sccId[w] = id;
            size++;
            if (w === u) break;
          }
          sccSizes.push(size);
        }
      }
    }
  }

  let mainSccId = -1;
  let mainSccSize = 0;
  for (let id = 0; id < sccSizes.length; id++) {
    if (sccSizes[id] > mainSccSize) {
      mainSccSize = sccSizes[id];
      mainSccId = id;
    }
  }

  const inMainScc = new Uint8Array(charCount);
  const initDeadReplies = new Int32Array(charCount);
  const initSafeReplies = new Int32Array(charCount);
  for (let u = 0; u < charCount; u++) {
    if (mainSccSize > 1 && sccId[u] === mainSccId) {
      inMainScc[u] = 1;
    }
    let dead = 0;
    let safe = 0;
    for (const v of outTargets[u]) {
      if (initOutDeg[v] === 0) dead++;
      else safe++;
    }
    initDeadReplies[u] = dead;
    initSafeReplies[u] = safe;
  }

  // 3. 确定性 Zobrist 哈希表（用于搜索内置换表缓存，完全复现不依赖随机数）
  const wordHashLo = new Uint32Array(wordCount);
  const wordHashHi = new Uint32Array(wordCount);
  const charHashLo = new Uint32Array(charCount);
  const charHashHi = new Uint32Array(charCount);
  let hState = 0x9e3779b9;
  const nextU32 = () => {
    hState = (hState + 0x6d2b79f5) >>> 0;
    let t = hState;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (t ^ (t >>> 14)) >>> 0;
  };
  for (let i = 0; i < wordCount; i++) {
    wordHashLo[i] = nextU32();
    wordHashHi[i] = nextU32();
  }
  for (let i = 0; i < charCount; i++) {
    charHashLo[i] = nextU32();
    charHashHi[i] = nextU32();
  }

  const graph = Object.freeze({
    charCount,
    wordCount,
    MAX_CORE,
    mainSccId,
    mainSccSize,
    charToIdx,
    wordFirstIdx,
    wordLastIdx,
    initOutDeg,
    initDeadReplies,
    initSafeReplies,
    coreLevel,
    inMainScc,
    sccId,
    wordHashLo,
    wordHashHi,
    charHashLo,
    charHashHi,
  });
  analysisCache.set(cacheKey, graph);
  return graph;
}

// 基于当前局面与静态图核结构的续航步数启发式评估（用于截断叶节点与排序）。
// 返回值严格 >= 1（调用方已确认当前节点至少存在 1 个合法后继），且控制在合理有界区间。
export function evaluateGraphHeuristic(ctx, actions, graph, maximizingTurn) {
  const count = actions.length;
  if (count === 0) return 0;

  const charIdx = graph.charToIdx.get(ctx.requiredChar);
  const coreNorm = charIdx !== undefined ? graph.coreLevel[charIdx] / graph.MAX_CORE : 0.5;
  const mainSccBonus = charIdx !== undefined && graph.inMainScc[charIdx] ? 0.45 : 0;

  // 统计当前动作集中通向非死胡同与主连通核的质量（最多抽查前 24 个动作控制常数开销）
  const sampleLimit = Math.min(count, 24);
  let deadNext = 0;
  let coreNextSum = 0;
  let maxNextReplies = 0;
  for (let i = 0; i < sampleLimit; i++) {
    const aid = actions[i];
    const nextCharIdx = graph.wordLastIdx[aid];
    // 估计末字剩余出度（扣除若自身已经消耗或与当前同字的情况）
    let approxDeg = graph.initOutDeg[nextCharIdx];
    if (ctx.used.has(aid) && graph.wordFirstIdx[aid] === nextCharIdx) approxDeg--;
    if (approxDeg <= 0) {
      deadNext++;
    } else {
      coreNextSum += graph.coreLevel[nextCharIdx] / graph.MAX_CORE + (graph.inMainScc[nextCharIdx] ? 0.5 : 0);
      if (approxDeg > maxNextReplies) maxNextReplies = approxDeg;
    }
  }

  const safeRatio = (sampleLimit - deadNext) / sampleLimit;
  const avgCoreQuality = coreNextSum / sampleLimit;

  if (maximizingTurn) {
    // 轮到延长方：只要存在至少一条通往主核的动作即可继续续航
    if (safeRatio === 0) return 1;
    const mobility = Math.min(1.6, Math.log2(1 + maxNextReplies) / 5);
    return 1 + 1.4 * safeRatio + 1.2 * avgCoreQuality + mobility + mainSccBonus;
  }

  // 轮到玩家（随机/机会层）：死胡同比例直接决定一步断链风险
  const survivalProb = safeRatio;
  const continuation = 1.5 + 1.1 * avgCoreQuality + 0.6 * coreNorm + mainSccBonus;
  return 1 + survivalProb * continuation;
}
