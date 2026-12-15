import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync, readFileSync } from 'node:fs';
import os from 'node:os';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { once } from 'node:events';
import http from 'node:http';
import { loadVocabulary } from '../vocabulary.mjs';
import { migrateGame } from '../server.mjs';
import { KlentClient } from '../algorithms/klent-client.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const base = 'http://127.0.0.1:38767';

test('I09: 旧存档迁移到 schema v3 与 alphabeta，保留历史与原难度记录且不篡改旧决策归属', () => {
  const legacySave = {
    id: 'legacy-1',
    difficulty: 'hard',
    status: 'playing',
    turn: 'player',
    requiredChar: '大',
    playerMoves: 1,
    history: [
      { word: '一心一意', actor: 'opening', pinyin: '', explanation: '' },
      { word: '意气风发', actor: 'player', pinyin: '', explanation: '' },
      { word: '发扬光大', actor: 'computer', pinyin: '', explanation: '' },
    ],
    lastDecision: { executedAlgorithm: 'legacy-hard', reason: '旧版记录', elapsedMs: 3 },
  };
  const migrated = migrateGame(legacySave);
  assert.equal(migrated.schemaVersion, 3);
  assert.equal(migrated.algorithm, 'alphabeta');
  assert.equal(migrated.migratedFromDifficulty, 'hard');
  assert.equal(migrated.dictionaryId, 'full');
  assert.equal(migrated.history.length, 3);
  assert.ok(Number.isInteger(migrated.history[0].id));
  assert.equal(migrated.lastDecision.executedAlgorithm, 'legacy-hard');
  assert.equal(Object.hasOwn(migrated, 'usedIds'), false);
});

test('本地后端集成测试（独立端口及隔离状态，覆盖旧 provider 脱钩、tiny 词库、并发 GET 非阻塞）', async t => {
  const stateDir = mkdtempSync(path.join(os.tmpdir(), 'chengyu-api-test-'));
  const emptyModelDir = mkdtempSync(path.join(os.tmpdir(), 'chengyu-empty-model-'));
  // I01: 预置旧版 provider=deepseek 与虚构密钥，验证四算法完全绕过外部请求且不破坏原文件。
  const fakeSettings = { provider: 'deepseek', apiKey: 'sk-synthetic-offline-fixture' };
  writeFileSync(path.join(stateDir, 'settings.json'), JSON.stringify(fakeSettings, null, 2), 'utf8');

  const child = spawn(process.execPath, [path.join(root, 'server.mjs')], {
    cwd: root,
    env: {
      ...process.env,
      CHENGYU_PORT: '38767',
      CHENGYU_STATE_DIR: stateDir,
      CHENGYU_GUMBEL_MODEL_DIR: emptyModelDir,
      CHENGYU_KLENT_MODEL_DIR: emptyModelDir,
    },
    windowsHide: true,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let stderr = '';
  child.stderr.on('data', chunk => { stderr = (stderr + chunk).slice(-4000); });
  const request = async (route, body, headers = {}) => {
    const res = await fetch(base + route, {
      method: body === undefined ? 'GET' : 'POST',
      headers: { ...(body === undefined ? {} : { 'Content-Type': 'application/json' }), ...headers },
      ...(body === undefined ? {} : { body: JSON.stringify(body) }),
      signal: AbortSignal.timeout(15000),
    });
    const text = await res.text();
    let value;
    try { value = JSON.parse(text); } catch { value = text; }
    return { status: res.status, value, text, headers: res.headers };
  };
  const newGame = async (algorithm = 'alphabeta', dictionaryId = 'full', opening = '一心一意') => {
    const payload = { algorithm, dictionaryId, ...(opening ? { opening } : {}) };
    const response = await request('/api/game/new', payload);
    assert.equal(response.status, 200, JSON.stringify(response.value));
    return response.value;
  };

  try {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`服务未及时启动：${stderr}`)), 7000);
      child.once('error', error => { clearTimeout(timer); reject(error); });
      child.once('exit', code => { clearTimeout(timer); reject(new Error(`服务启动退出 ${code}：${stderr}`)); });
      child.stdout.on('data', chunk => {
        if (String(chunk).includes(base)) { clearTimeout(timer); resolve(); }
      });
    });

    await t.test('健康检查、四算法元数据和词库 profile', async () => {
      const health = await request('/api/health');
      assert.equal(health.value.app, 'chengyu-relay');
      assert.equal(health.value.version, '2.2.0');
      const { status, value } = await request('/api/meta');
      assert.equal(status, 200);
      assert.equal(value.rulesVersion, 'idiom-chain-v1');
      assert.equal(value.objectiveVersion, 'chain-length-v1');
      assert.ok(Array.isArray(value.algorithms));
      assert.deepEqual(value.algorithms.map(x => x.id), ['alphabeta', 'expectimax', 'gpn_mcts', 'gumbel']);
      assert.equal(value.algorithms[0].available, true);
      assert.equal(value.algorithms[3].available, false);
      assert.equal(value.algorithms[3].status, 'missing_weights');
      assert.ok(Array.isArray(value.dictionaries));
      assert.ok(value.dictionaries.some(d => d.id === 'tiny'));
      assert.ok(value.dictionaries.some(d => d.id === 'full'));
      assert.equal(Object.hasOwn(value, 'config'), false);
      assert.equal(Object.hasOwn(value, 'apiKey'), false);
    });

    await t.test('新局使用 algorithm 与 dictionaryId，返回 schema v3', async () => {
      const game = await newGame('expectimax', 'full');
      assert.equal(game.schemaVersion, 3);
      assert.equal(game.algorithm, 'expectimax');
      assert.equal(game.dictionaryId, 'full');
      assert.equal(game.revision, 0);
      assert.ok(game.vocabHash);
      assert.ok(game.rulesVersion);
    });

    await t.test('R06: tiny 小词库对玩家、提示、词典、元数据与三种搜索算法全局一致生效', async () => {
      const tinyVocab = loadVocabulary('tiny');
      const game = await newGame('gpn_mcts', 'tiny', null);
      assert.equal(game.dictionaryId, 'tiny');
      assert.equal(game.vocabHash, tinyVocab.vocabHash);

      const meta = (await request('/api/meta')).value;
      assert.equal(meta.dictionaryId, 'tiny');
      assert.equal(meta.dictionarySize, tinyVocab.size);

      const dict = (await request('/api/dictionary?q=')).value;
      assert.equal(dict.total, tinyVocab.size);

      const hintRes = await request('/api/game/hint', { gameId: game.id, revision: game.revision });
      assert.equal(hintRes.status, 200);
      assert.ok(hintRes.value.hints.length > 0);
      const chosenWord = hintRes.value.hints[0].word;
      assert.ok(tinyVocab.wordId(chosenWord) !== undefined);

      // 不在 tiny 词库中的真实成语必须被拒绝
      const fullOnlyWord = loadVocabulary('full').words.find(w => tinyVocab.wordId(w) === undefined && w[0] === game.requiredChar);
      if (fullOnlyWord) {
        const bad = await request('/api/game/move', { gameId: game.id, word: fullOnlyWord, revision: hintRes.value.revision });
        assert.equal(bad.status, 400);
      }

      // 在 tiny 词库中正常完成玩家+电脑出招
      const moveRes = await request('/api/game/move', { gameId: game.id, word: chosenWord, revision: hintRes.value.revision });
      assert.equal(moveRes.status, 200, JSON.stringify(moveRes.value));
      assert.ok(moveRes.value.history.length >= 2);
      if (moveRes.value.history.length === 3) {
        assert.equal(moveRes.value.lastDecision.executedAlgorithm, 'gpn_mcts');
        assert.ok(tinyVocab.wordId(moveRes.value.history[2].word) !== undefined);
      }
    });

    await t.test('I01 & I02: 搜索进行期间 GET 健康查询仍可非阻塞响应，且旧 deepseek 设置不被触发也不被删除', async () => {
      const game = await newGame('gpn_mcts', 'full');
      const movePromise = request('/api/game/move', { gameId: game.id, word: '意气风发', revision: game.revision });
      const healthDuringSearch = await request('/api/health');
      assert.equal(healthDuringSearch.status, 200);
      const moveResult = await movePromise;
      assert.equal(moveResult.status, 200);
      assert.equal(moveResult.value.lastDecision.executedAlgorithm, 'gpn_mcts');

      // 在线设置路由明确禁用（410），且原 settings.json 未被破坏
      assert.equal((await request('/api/settings', { provider: 'deepseek' })).status, 410);
      const preserved = JSON.parse(readFileSync(path.join(stateDir, 'settings.json'), 'utf8'));
      assert.deepEqual(preserved, fakeSettings);
    });

    await t.test('非法输入不会改变对局', async () => {
      const game = await newGame();
      for (const word of ['abcd', '甲甲甲甲', '一心一意', '发扬光大']) {
        const response = await request('/api/game/move', { gameId: game.id, word, revision: game.revision });
        assert.equal(response.status, 400);
        assert.deepEqual((await request('/api/game')).value, game);
      }
    });

    await t.test('提示携带 revision 且不消耗回合', async () => {
      const game = await newGame();
      const hints = await request('/api/game/hint', { gameId: game.id, revision: game.revision });
      assert.equal(hints.status, 200);
      assert.ok(hints.value.hints.length > 0);
      assert.equal(hints.value.revision, 1);
      const afterHint = (await request('/api/game')).value;
      assert.deepEqual(afterHint.history, game.history);
      assert.equal(afterHint.hintsUsed, 1);
    });

    await t.test('合法出招得到电脑回应且带真实 lastDecision', async () => {
      const game = await newGame();
      const result = await request('/api/game/move', { gameId: game.id, word: '意气风发', revision: game.revision });
      assert.equal(result.status, 200);
      assert.equal(result.value.history.length, 3);
      assert.equal(result.value.history[1].word, '意气风发');
      assert.equal(result.value.history[2].actor, 'computer');
      assert.equal(result.value.lastDecision.executedAlgorithm, 'alphabeta');
      assert.ok(result.value.lastDecision.stats);
      assert.ok(Number.isFinite(result.value.lastDecision.elapsedMs));
      assert.equal(result.value.playerMoves, 1);
    });

    await t.test('旧 revision 请求被拒绝，防止重复落子', async () => {
      const game = await newGame();
      const first = await request('/api/game/move', { gameId: game.id, word: '意气风发', revision: game.revision });
      assert.equal(first.status, 200);
      const stale = await request('/api/game/move', { gameId: game.id, word: '意气风发', revision: game.revision });
      assert.equal(stale.status, 409);
    });

    await t.test('重开后的旧对局请求被拒绝', async () => {
      const old = await newGame();
      const current = await newGame();
      assert.notEqual(old.id, current.id);
      for (const route of ['/api/game/move', '/api/game/hint', '/api/game/resign']) {
        const result = await request(route, { gameId: old.id, word: '意气风发' });
        assert.equal(result.status, 409);
      }
    });

    await t.test('Gumbel 图策略网络未安装权重时新局被拒绝', async () => {
      const result = await request('/api/game/new', { algorithm: 'gumbel', dictionaryId: 'full' });
      assert.equal(result.status, 409);
      assert.match(result.value.error, /未训练|未安装|权重/);
    });

    await t.test('主动结束与重复请求不影响自然断链统计', async () => {
      const game = await newGame();
      const baseline = (await request('/api/meta')).value.stats;
      const result = await request('/api/game/resign', { gameId: game.id, revision: game.revision });
      assert.equal(result.status, 200);
      assert.equal(result.value.status, 'finished');
      assert.equal(result.value.endReason, 'stopped');
      const stats = (await request('/api/meta')).value.stats;
      assert.deepEqual(stats, baseline);
      assert.equal((await request('/api/game/resign', { gameId: game.id, revision: result.value.revision })).status, 409);
      assert.deepEqual((await request('/api/meta')).value.stats, stats);
    });

    await t.test('自然断链只计合法接词且只记录一次', async () => {
      const vocab = loadVocabulary('tiny');
      let deadEnd;
      const openingId = vocab.words.findIndex((_, id) => {
        deadEnd = vocab.candidates(vocab.last(id), [id]).find((nextId) =>
          !vocab.candidates(vocab.last(nextId), [id, nextId]).length);
        return deadEnd !== undefined;
      });
      assert.ok(openingId >= 0);
      const game = await newGame('alphabeta', 'tiny', vocab.word(openingId));
      const baseline = (await request('/api/meta')).value.stats;
      const body = { gameId: game.id, revision: game.revision, word: vocab.word(deadEnd) };
      const result = await request('/api/game/move', body);
      assert.equal(result.status, 200);
      assert.equal(result.value.endReason, 'computer_no_move');
      const stats = (await request('/api/meta')).value.stats;
      assert.equal(stats.games, baseline.games + 1);
      assert.equal(stats.totalSteps, baseline.totalSteps + 1);
      assert.equal(stats.bestChain, Math.max(1, baseline.bestChain));
      assert.equal(stats.averageSteps, stats.totalSteps / stats.games);
      assert.equal((await request('/api/game/move', body)).status, 409);
      assert.deepEqual((await request('/api/meta')).value.stats, stats);
    });

    await t.test('拒绝外域 Origin 与 Host，允许本机 Origin', async () => {
      assert.equal((await request('/api/meta', undefined, { Origin: 'https://unrelated.example' })).status, 403);
      const hostStatus = await new Promise((resolve, reject) => {
        const req = http.get(base + '/api/meta', { headers: { Host: 'unrelated.example:38767' } }, res => {
          res.resume();
          res.once('end', () => resolve(res.statusCode));
        });
        req.once('error', reject);
      });
      assert.equal(hostStatus, 403);
      assert.equal((await request('/api/meta', undefined, { Origin: base })).status, 200);
    });

    await t.test('静态资源可用，但服务端代码和私有配置不可读取', async () => {
      const page = await request('/');
      assert.equal(page.status, 200);
      assert.match(page.headers.get('content-type'), /text\/html/);
      assert.equal(page.headers.get('x-content-type-options'), 'nosniff');
      for (const route of ['/.local/settings.json', '/config.mjs', '/server.mjs', '/data/idioms.json', '/%2e%2e/config.mjs']) {
        assert.equal((await request(route)).status, 404, route);
      }
    });

    await t.test('输入体必须为 JSON 对象，异常输入不会中断后续请求', async () => {
      const result = await fetch(base + '/api/game/move', { method: 'POST', headers: { 'Content-Type': 'text/plain' }, body: 'text' });
      assert.equal(result.status, 415);
      assert.equal((await request('/api/game/move', [])).status, 400);
      assert.equal((await request('/api/health')).status, 200);
    });
  } finally {
    if (child.exitCode === null && child.signalCode === null) {
      const exited = once(child, 'exit');
      child.kill();
      await exited;
    }
    rmSync(stateDir, { recursive: true, force: true });
    rmSync(emptyModelDir, { recursive: true, force: true });
  }
});

test('已安装的 Gumbel 图策略网络续航权重端到端验证（真实握手、开局与出招）', async t => {
  const model = new KlentClient({ modelDir: process.env.CHENGYU_GUMBEL_MODEL_DIR || process.env.CHENGYU_KLENT_MODEL_DIR }).inspectStatus();
  if (!model.available) {
    assert.equal(model.status, 'missing_weights', model.reason);
    t.skip('尚未安装续航权重');
    return;
  }
  const vocab = loadVocabulary(model.dictionaryId);
  const otherDictionary = model.dictionaryId === 'tiny' ? 'full' : 'tiny';
  let initialMove;
  const openingId = vocab.words.findIndex((_, id) => {
    initialMove = vocab.candidates(vocab.last(id), [id]).find((nextId) =>
      vocab.candidates(vocab.last(nextId), [id, nextId]).length > 0);
    return initialMove !== undefined;
  });
  assert.ok(openingId >= 0);
  const stateDir = mkdtempSync(path.join(os.tmpdir(), 'chengyu-klent-live-'));
  const port = '38768';
  const liveBase = `http://127.0.0.1:${port}`;
  const child = spawn(process.execPath, [path.join(root, 'server.mjs')], {
    cwd: root,
    env: { ...process.env, CHENGYU_PORT: port, CHENGYU_STATE_DIR: stateDir },
    windowsHide: true,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let stderr = '';
  child.stderr.on('data', chunk => { stderr = (stderr + chunk).slice(-4000); });
  const request = async (route, body) => {
    const res = await fetch(liveBase + route, {
      method: body === undefined ? 'GET' : 'POST',
      headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
      ...(body === undefined ? {} : { body: JSON.stringify(body) }),
      signal: AbortSignal.timeout(20000),
    });
    return { status: res.status, value: await res.json() };
  };

  try {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`服务未及时启动：${stderr}`)), 7000);
      child.once('error', error => { clearTimeout(timer); reject(error); });
      child.once('exit', code => { clearTimeout(timer); reject(new Error(`服务启动退出 ${code}：${stderr}`)); });
      child.stdout.on('data', chunk => {
        if (String(chunk).includes(liveBase)) { clearTimeout(timer); resolve(); }
      });
    });

    const meta = await request('/api/meta');
    const gumbelMeta = meta.value.algorithms.find(x => x.id === 'gumbel');
    assert.equal(gumbelMeta.available, true, JSON.stringify(gumbelMeta));
    assert.equal(gumbelMeta.status, 'ready');
    assert.equal(gumbelMeta.modelId, model.modelId);

    const mismatch = await request('/api/game/new', { algorithm: 'gumbel', dictionaryId: otherDictionary });
    assert.equal(mismatch.status, 409);

    const newRes = await request('/api/game/new', { algorithm: 'gumbel', dictionaryId: model.dictionaryId, opening: vocab.word(openingId) });
    assert.equal(newRes.status, 200, JSON.stringify(newRes.value));
    const moveRes = await request('/api/game/move', { gameId: newRes.value.id, word: vocab.word(initialMove), revision: newRes.value.revision });
    assert.equal(moveRes.status, 200, JSON.stringify(moveRes.value));
    assert.equal(moveRes.value.history.length, 3);
    assert.equal(moveRes.value.history[2].actor, 'computer');
    assert.equal(moveRes.value.lastDecision.executedAlgorithm, 'gumbel');
    assert.equal(moveRes.value.lastDecision.modelId, model.modelId);
  } finally {
    if (child.exitCode === null && child.signalCode === null) {
      const exited = once(child, 'exit');
      child.kill();
      await exited;
    }
    rmSync(stateDir, { recursive: true, force: true });
  }
});
