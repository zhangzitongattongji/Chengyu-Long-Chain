import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { IdiomEngine, GameError, finishGame } from './engine.mjs';
import { loadVocabulary, listProfiles } from './vocabulary.mjs';
import { SearchPool } from './algorithms/search-pool.mjs';
import { KlentClient } from './algorithms/klent-client.mjs';
import { ALGORITHM_IDS, TRAINED_ALGORITHM_ID, buildAlgorithmsMeta } from './algorithms/registry.mjs';
import { legalActions } from './algorithms/state.mjs';
import { APP_PORT, APP_VERSION, RULES_VERSION, OBJECTIVE_VERSION, DEFAULT_ALGORITHM, DEFAULT_DICTIONARY, SEARCH_CONFIG } from './config.mjs';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const LOCAL = process.env.CHENGYU_STATE_DIR || path.join(ROOT, '.local');
const PORT = Number(process.env.CHENGYU_PORT || APP_PORT);
if (!Number.isInteger(PORT) || PORT < 1024 || PORT > 65535) throw new Error('CHENGYU_PORT 必须是 1024—65535 之间的整数');
fs.mkdirSync(LOCAL, { recursive: true });

const source = JSON.parse(fs.readFileSync(path.join(ROOT, 'data', 'source.json'), 'utf8'));
const sourceRows = JSON.parse(fs.readFileSync(path.join(ROOT, 'data', 'idioms.json'), 'utf8'));
const LEGACY_DIFFICULTY = { easy: 'alphabeta', normal: 'alphabeta', hard: 'alphabeta' };

const engines = new Map();
function engineFor(dictionaryId = DEFAULT_DICTIONARY) {
  const validProfiles = listProfiles();
  const resolved = validProfiles.includes(dictionaryId) ? dictionaryId : DEFAULT_DICTIONARY;
  if (!engines.has(resolved)) {
    engines.set(resolved, new IdiomEngine(sourceRows, { dictionaryId: resolved }));
  }
  return engines.get(resolved);
}

function load(name, fallback) {
  try { return JSON.parse(fs.readFileSync(path.join(LOCAL, name), 'utf8')); }
  catch { return structuredClone(fallback); }
}
function save(name, value) {
  const target = path.join(LOCAL, name);
  const temp = target + '.tmp';
  fs.writeFileSync(temp, JSON.stringify(value, null, 2), { encoding: 'utf8', mode: 0o600 });
  fs.renameSync(temp, target);
}

const stored = load('chain-length-state.json', null);
let stats = stored?.stats || { games: 0, totalSteps: 0, bestChain: 0 };

// 保留从旧版显式导入的对局历史。续航统计从新版本开始。
export function migrateGame(raw) {
  if (!raw || typeof raw !== 'object') return null;
  const migrated = structuredClone(raw);
  const validProfiles = listProfiles();
  if (!migrated.dictionaryId || !validProfiles.includes(migrated.dictionaryId)) {
    migrated.dictionaryId = DEFAULT_DICTIONARY;
  }
  const vocab = loadVocabulary(migrated.dictionaryId);

  if (migrated.difficulty && !migrated.algorithm) {
    migrated.migratedFromDifficulty = migrated.difficulty;
    migrated.migrationNote = `已从旧版难度（${migrated.difficulty}）迁移到默认 α-β 搜索，保留原有对局历史。`;
    migrated.algorithm = LEGACY_DIFFICULTY[migrated.difficulty] || DEFAULT_ALGORITHM;
    delete migrated.difficulty;
  }
  if (!ALGORITHM_IDS.includes(migrated.algorithm)) {
    migrated.algorithm = DEFAULT_ALGORITHM;
  }
  migrated.schemaVersion = 3;
  if (!migrated.rulesVersion) migrated.rulesVersion = RULES_VERSION;
  if (!migrated.vocabHash) migrated.vocabHash = vocab.vocabHash;
  if (!migrated.charHash) migrated.charHash = vocab.charHash;
  if (migrated.revision === undefined) migrated.revision = 0;
  // 移除可能残留的静态 usedIds，统一由 history 动态派生，避免重启后状态滞后。
  delete migrated.usedIds;

  if (Array.isArray(migrated.history)) {
    for (const item of migrated.history) {
      if (item && item.id === undefined && typeof item.word === 'string') {
        const wid = vocab.wordId(item.word);
        if (wid !== undefined) item.id = wid;
      }
    }
    if (migrated.status === 'won') {
      finishGame(migrated, 'computer_no_move');
    } else if (migrated.status === 'lost') {
      finishGame(migrated, String(migrated.message).includes('认输') ? 'stopped' : 'player_no_move');
    }
  }
  if (migrated.status === 'playing') migrated.endReason = null;
  return migrated;
}

let game = migrateGame(stored?.game ?? load('game.json', null));
if (!game || !Array.isArray(game.history) || !game.history.length) {
  game = engineFor(DEFAULT_DICTIONARY).newGame(DEFAULT_ALGORITHM);
}

const pool = new SearchPool();
const modelDirEnv = process.env.CHENGYU_GUMBEL_MODEL_DIR || process.env.CHENGYU_KLENT_MODEL_DIR;
const klentClient = new KlentClient({
  modelDir: modelDirEnv ? path.resolve(modelDirEnv) : undefined,
});

function dictionariesMeta() {
  return listProfiles().map((id) => {
    const vocab = loadVocabulary(id);
    return { id, count: vocab.size, vocabHash: vocab.vocabHash };
  });
}

function persistGame(next) {
  let nextStats = stats;
  if (game.status === 'playing' && next.id === game.id && next.status === 'finished' && next.endReason !== 'stopped') {
    const steps = next.history.length - 1;
    nextStats = {
      games: stats.games + 1,
      totalSteps: stats.totalSteps + steps,
      bestChain: Math.max(stats.bestChain, steps),
    };
  }
  save('chain-length-state.json', { game: next, stats: nextStats });
  game = next;
  stats = nextStats;
}

function checkRevision(body) {
  if (body.gameId !== game.id) throw new GameError('对局已更新，请刷新后再操作。', 409);
  if (body.revision !== undefined && body.revision !== game.revision) {
    throw new GameError('局面版本已更新，请刷新后再操作。', 409);
  }
}

function json(res, status, payload) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(JSON.stringify(payload));
}

async function readBody(req) {
  if (!String(req.headers['content-type'] || '').toLowerCase().startsWith('application/json')) throw new GameError('请求需要使用 JSON 格式。', 415);
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > 16384) throw new GameError('请求内容过长。', 413);
    chunks.push(chunk);
  }
  try {
    const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
    if (!body || typeof body !== 'object' || Array.isArray(body)) throw new Error();
    return body;
  } catch { throw new GameError('请求数据格式不正确。'); }
}

let serial = Promise.resolve();
let lastActivity = Date.now();

function shutdownAllAndExit(code = 0) {
  pool.shutdown();
  klentClient.shutdown();
  server.close(() => process.exit(code));
}

const server = http.createServer(async (req, res) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'no-referrer');
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'");
  try {
    const host = req.headers.host;
    const hosts = new Set([`127.0.0.1:${PORT}`, `localhost:${PORT}`]);
    if (!hosts.has(host)) throw new GameError('仅允许本机访问。', 403);
    if (req.headers.origin && ![`http://127.0.0.1:${PORT}`, `http://localhost:${PORT}`].includes(req.headers.origin)) throw new GameError('不接受其他网站发起的请求。', 403);
    const url = new URL(req.url, `http://127.0.0.1:${PORT}`);
    lastActivity = Date.now();
    if (req.method === 'GET') {
      if (url.pathname === '/api/health') return json(res, 200, { app: 'chengyu-relay', version: APP_VERSION });
      if (url.pathname === '/api/meta') {
        const activeEngine = engineFor(game.dictionaryId);
        return json(res, 200, {
          dictionarySize: activeEngine.vocabulary.size,
          dictionaryId: game.dictionaryId,
          version: APP_VERSION,
          rulesVersion: RULES_VERSION,
          objectiveVersion: OBJECTIVE_VERSION,
          source,
          stats: { ...stats, averageSteps: stats.games ? stats.totalSteps / stats.games : 0 },
          algorithms: buildAlgorithmsMeta(klentClient.inspectStatus()),
          dictionaries: dictionariesMeta(),
        });
      }
      if (url.pathname === '/api/game') return json(res, 200, game);
      if (url.pathname === '/api/dictionary') {
        const requestedProfile = url.searchParams.get('dictionaryId') || game.dictionaryId;
        const activeEngine = engineFor(requestedProfile);
        return json(res, 200, activeEngine.search(url.searchParams.get('q') || '', Number(url.searchParams.get('page') || 1)));
      }
      const files = { '/': 'index.html', '/index.html': 'index.html', '/app.js': 'app.js', '/styles.css': 'styles.css', '/favicon.svg': 'favicon.svg' };
      const file = files[url.pathname];
      if (!file) throw new GameError('页面不存在。', 404);
      const types = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.svg': 'image/svg+xml' };
      const content = fs.readFileSync(path.join(ROOT, 'public', file));
      res.writeHead(200, { 'Content-Type': types[path.extname(file)], 'Cache-Control': 'no-cache' });
      return res.end(content);
    }
    if (req.method !== 'POST') throw new GameError('不支持此操作。', 405);
    const body = await readBody(req);
    const action = async () => {
      switch (url.pathname) {
        case '/api/game/new': {
          // 兼容旧 difficulty 参数映射，新界面统一发送 algorithm。
          const algorithm = body.algorithm || (body.difficulty ? LEGACY_DIFFICULTY[body.difficulty] : DEFAULT_ALGORITHM);
          const dictionaryId = body.dictionaryId || DEFAULT_DICTIONARY;
          if (!ALGORITHM_IDS.includes(algorithm)) throw new GameError('请选择有效算法。');
          if (!listProfiles().includes(dictionaryId)) throw new GameError('未知词库 profile。');
          if (algorithm === TRAINED_ALGORITHM_ID) {
            try {
              await klentClient.ensureReady(dictionaryId);
            } catch (error) {
              throw new GameError(`Gumbel 图策略网络暂不可用：${error.message}`, 409);
            }
          }
          if (body.opening !== undefined && (typeof body.opening !== 'string' || body.opening.length > 20)) throw new GameError('开局成语格式不正确。');
          const nextEngine = engineFor(dictionaryId);
          persistGame(nextEngine.newGame(algorithm, body.opening?.trim()));
          return game;
        }
        case '/api/game/move': {
          checkRevision(body);
          const activeEngine = engineFor(game.dictionaryId);
          const next = structuredClone(game);
          activeEngine.playHuman(next, body.word);
          if (next.status === 'playing') {
            const vocab = activeEngine.vocabulary;
            const state = activeEngine.state(next);
            if (legalActions(state, vocab).length > 0) {
              // 统一异步调度器：A/B/C 走 worker，D 走常驻 Python 推理进程；完全绕过旧 settings.provider。
              let decision;
              try {
                if (next.algorithm === TRAINED_ALGORITHM_ID) {
                  decision = await klentClient.decide({
                    state,
                    vocabulary: vocab,
                    gameId: next.id,
                    revision: next.revision,
                    timeLimitMs: SEARCH_CONFIG.timeLimitMs,
                  });
                } else {
                  decision = await pool.decide({
                    dictionaryId: next.dictionaryId,
                    state,
                    algorithm: next.algorithm,
                    timeLimitMs: SEARCH_CONFIG.timeLimitMs,
                    seed: (next.revision || 0) + 1,
                  });
                }
              } catch (error) {
                // 决策异常：不留下只提交玩家动作的一半历史，也不静默切换到其他算法。
                throw new GameError(`算法决策失败，本次出招已回滚：${error.message}`, 502);
              }
              activeEngine.playComputer(next, decision);
            }
          }
          persistGame(next);
          return game;
        }
        case '/api/game/hint': {
          checkRevision(body);
          const activeEngine = engineFor(game.dictionaryId);
          const hints = activeEngine.hints(game);
          persistGame({ ...game, hintsUsed: (game.hintsUsed || 0) + 1, revision: (game.revision || 0) + 1 });
          return { hints, requiredChar: game.requiredChar, revision: game.revision };
        }
        case '/api/game/resign': {
          checkRevision(body);
          if (game.status !== 'playing') throw new GameError('本局已经结束。', 409);
          const next = { ...game, revision: (game.revision || 0) + 1 };
          finishGame(next, 'stopped');
          persistGame(next);
          return game;
        }
        case '/api/settings': {
          throw new GameError('课程四算法版本已禁用在线大模型配置与外部调用，所有算法均在本机运行。', 410);
        }
        default: throw new GameError('接口不存在。', 404);
      }
    };
    const result = serial.then(action);
    serial = result.catch(() => {});
    json(res, 200, await result);
  } catch (error) {
    if (!res.headersSent) json(res, error.status || 500, { error: error instanceof GameError ? error.message : '本机服务遇到问题，请重新启动应用。' });
    else res.end();
    if (!(error instanceof GameError)) console.error(new Date().toISOString(), error.name, error.code || 'internal');
  }
});
server.requestTimeout = 35000;
server.headersTimeout = 10000;
server.on('error', (error) => { console.error(error.code === 'EADDRINUSE' ? `端口 ${PORT} 被占用，请关闭占用该端口的程序后重试。` : `启动失败：${error.code || 'unknown'}`); process.exit(1); });

const isDirectEntry = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isDirectEntry) {
  server.listen(PORT, '127.0.0.1', () => {
    console.log(`成语接龙就绪：http://127.0.0.1:${PORT}`);
    // 若已安装本地 KLENT 权重，服务启动后立即在后台预热常驻 Python 进程，消除首次点击等待。
    if (klentClient.inspectStatus().available) {
      klentClient.ensureReady().catch(() => {});
    }
  });
  const idleTimer = setInterval(() => {
    if (Date.now() - lastActivity > 20 * 60 * 1000) shutdownAllAndExit(0);
  }, 60000);
  idleTimer.unref();
  for (const signal of ['SIGINT', 'SIGTERM']) {
    process.on(signal, () => shutdownAllAndExit(0));
  }
}
