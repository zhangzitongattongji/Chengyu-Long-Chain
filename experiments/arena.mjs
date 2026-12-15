import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { loadVocabulary } from '../vocabulary.mjs';
import { createState, legalActions, applyAction } from '../algorithms/state.mjs';
import { decide } from '../algorithms/dispatcher.mjs';
import { GumbelClient } from '../algorithms/klent-client.mjs';
import { ALGORITHM_IDS, TRAINED_ALGORITHM_ID } from '../algorithms/registry.mjs';
import { OBJECTIVE_VERSION, SEARCH_CONFIG } from '../config.mjs';

const EXTRA_MODES = ['mcts', 'hybrid', 'random'];

function randomUnit(...keys) {
  return createHash('sha256').update(keys.join(':')).digest().readUInt32BE() / 0x100000000;
}

function pickOpponentAction(state, legal, vocabulary, opponentMode, seed, openingId, steps) {
  if (opponentMode === 'adversarial') {
    // 刁难/对抗型玩家：优先挑令电脑下一手可选词最少的成语，同分按固定随机源打破平局
    let bestAction = legal[0];
    let minReplies = Infinity;
    let bestTie = Infinity;
    for (const actionId of legal) {
      const nextState = applyAction(state, actionId, vocabulary);
      const replies = legalActions(nextState, vocabulary).length;
      const tie = randomUnit('adv', seed, openingId, steps, actionId);
      if (replies < minReplies || (replies === minReplies && tie < bestTie)) {
        minReplies = replies;
        bestTie = tie;
        bestAction = actionId;
      }
    }
    return bestAction;
  }
  return legal[Math.floor(randomUnit(state.toPlay, seed, openingId, steps) * legal.length)];
}

async function playMatch({ vocabulary, openingId, algorithm, opponentMode, timeLimitMs, seed, maxPlies, gumbelClient }) {
  let state = createState({
    requiredChar: vocabulary.last(openingId),
    usedIds: [openingId],
    toPlay: 0,
    vocabHash: vocabulary.vocabHash,
  });
  for (let steps = 0; steps <= maxPlies; steps++) {
    const legal = legalActions(state, vocabulary);
    if (!legal.length || steps === maxPlies) {
      return { openingId, steps, truncated: legal.length > 0 };
    }
    let actionId;
    if (state.toPlay === 0) {
      actionId = pickOpponentAction(state, legal, vocabulary, opponentMode, seed, openingId, steps);
    } else if (algorithm === 'random') {
      actionId = legal[Math.floor(randomUnit(state.toPlay, seed, openingId, steps) * legal.length)];
    } else {
      const result = await decide({
        state,
        vocabulary,
        algorithm,
        timeLimitMs,
        gumbelClient,
        seed: Math.floor(randomUnit('search', seed, openingId, steps) * 0xffffffff),
        limits: SEARCH_CONFIG[algorithm] || {},
      });
      actionId = result.actionId;
    }
    state = applyAction(state, actionId, vocabulary);
  }
}

function summarize(matches) {
  const lengths = matches.map((match) => match.steps).sort((a, b) => a - b);
  const middle = Math.floor(lengths.length / 2);
  const completed = matches.filter((match) => !match.truncated);
  return {
    meanSteps: lengths.reduce((sum, steps) => sum + steps, 0) / lengths.length,
    medianSteps: lengths.length % 2 ? lengths[middle] : (lengths[middle - 1] + lengths[middle]) / 2,
    shortGameRate: completed.length ? completed.filter((match) => match.steps <= 4).length / completed.length : null,
    truncatedEpisodes: matches.length - completed.length,
    matches,
  };
}

async function main() {
  const { values } = parseArgs({
    options: {
      profile: { type: 'string', default: 'tiny' },
      split: { type: 'string', default: 'test' },
      modes: { type: 'string', default: 'alphabeta,expectimax,gpn_mcts,random' },
      opponent: { type: 'string', default: 'random' },
      games: { type: 'string', default: '6' },
      time: { type: 'string', default: String(SEARCH_CONFIG.timeLimitMs) },
      seed: { type: 'string', default: '20261202' },
      'max-steps': { type: 'string', default: '256' },
    },
  });
  const modes = [...new Set(values.modes.split(',').map((mode) => mode.trim()))];
  const allowedModes = new Set([...ALGORITHM_IDS, ...EXTRA_MODES]);
  if (!modes.every((mode) => allowedModes.has(mode))) throw new Error('未知算法模式');
  if (!['validation', 'test'].includes(values.split)) throw new Error('--split 必须是 validation 或 test');
  if (!['random', 'adversarial'].includes(values.opponent)) throw new Error('--opponent 必须是 random 或 adversarial');
  const [games, timeLimitMs, seed, maxPlies] = [values.games, values.time, values.seed, values['max-steps']].map(Number);
  if (![games, timeLimitMs, seed, maxPlies].every(Number.isSafeInteger) || Math.min(games, timeLimitMs, maxPlies) < 1) {
    throw new Error('games、time、max-steps 必须为正整数，seed 必须为整数');
  }
  const vocabulary = loadVocabulary(values.profile);
  const openingPath = new URL(`../data/profiles/${vocabulary.dictionaryId}/openings_${values.split}.json`, import.meta.url);
  const openingIds = JSON.parse(readFileSync(openingPath, 'utf8'))
    .map((id) => ({ id, rank: randomUnit('opening', seed, id) }))
    .sort((a, b) => a.rank - b.rank || a.id - b.id)
    .slice(0, games)
    .map(({ id }) => id);
  if (!openingIds.length) throw new Error('没有可用的评估开局');
  const modelDir = process.env.CHENGYU_GUMBEL_MODEL_DIR || process.env.CHENGYU_KLENT_MODEL_DIR;
  const gumbelClient = modes.includes(TRAINED_ALGORITHM_ID)
    ? new GumbelClient({ modelDir })
    : null;
  const results = {};
  try {
    if (gumbelClient) await gumbelClient.ensureReady(vocabulary.dictionaryId);
    for (const algorithm of modes) {
      const matches = [];
      for (const openingId of openingIds) {
        matches.push(
          await playMatch({
            vocabulary,
            openingId,
            algorithm,
            opponentMode: values.opponent,
            timeLimitMs,
            seed,
            maxPlies,
            gumbelClient,
          }),
        );
      }
      results[algorithm] = summarize(matches);
    }
  } finally {
    gumbelClient?.shutdown();
  }
  console.log(
    JSON.stringify(
      {
        objectiveVersion: OBJECTIVE_VERSION,
        profile: values.profile,
        vocabHash: vocabulary.vocabHash,
        split: values.split,
        opponent: values.opponent,
        openingCount: openingIds.length,
        seed,
        timeLimitMs,
        maxPlies,
        shortGameMaxSteps: 4,
        results,
      },
      null,
      2,
    ),
  );
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await main();
}
