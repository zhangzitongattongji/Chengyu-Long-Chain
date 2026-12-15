import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { IdiomEngine } from '../engine.mjs';
import { chooseWithDeepSeek, testConnection } from '../deepseek.mjs';
import { DEEPSEEK_ENDPOINT, DEEPSEEK_MODEL } from '../config.mjs';

const engine = new IdiomEngine(JSON.parse(readFileSync(new URL('../data/idioms.json', import.meta.url), 'utf8')));
const fakeKey = 'sk-test-only-not-a-real-api-key';
const makeGame = () => {
  const game = engine.newGame('normal', '一心一意');
  engine.playHuman(game, '意气风发');
  return game;
};
const contentResponse = content => new Response(JSON.stringify({ choices: [{ message: { content } }] }), { status: 200, headers: { 'Content-Type': 'application/json' } });

// 所有请求由 Node 测试 mock 拦截；不读取真实密钥，不连接 DeepSeek。
test('DeepSeek 请求使用预填接口和模型，合法候选通过校验', async t => {
  const game = makeGame();
  const before = structuredClone(game);
  let selected;
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, 'https://api.deepseek.com/chat/completions');
    assert.equal(url, DEEPSEEK_ENDPOINT);
    assert.equal(options.method, 'POST');
    assert.equal(options.headers.Authorization, `Bearer ${fakeKey}`);
    assert.equal(options.headers['Content-Type'], 'application/json');
    const payload = JSON.parse(options.body);
    assert.equal(payload.model, 'deepseek-flash');
    assert.equal(payload.model, DEEPSEEK_MODEL);
    assert.equal(payload.stream, false);
    assert.deepEqual(payload.thinking, { type: 'disabled' });
    assert.deepEqual(payload.response_format, { type: 'json_object' });
    assert.ok(options.signal instanceof AbortSignal);
    const state = JSON.parse(payload.messages.find(x => x.role === 'user').content);
    assert.equal(state.required_char, '发');
    assert.ok(state.candidates.length > 0 && state.candidates.length <= 32);
    assert.ok(state.candidates.every(x => x.word.startsWith('发')));
    assert.equal(options.body.includes(fakeKey), false);
    selected = state.candidates[0];
    return contentResponse(JSON.stringify({ word: selected.word }));
  });
  const decision = await chooseWithDeepSeek(engine, game, fakeKey);
  assert.equal(decision.item.word, selected.word);
  assert.equal(decision.strategy, 'deepseek');
  assert.ok(decision.reason.includes(String(selected.opponent_options)));
  assert.deepEqual(game, before);
});

test('模型返回不在合法候选内的成语会被拒绝', async t => {
  t.mock.method(globalThis, 'fetch', async () => contentResponse('{"word":"一心一意"}'));
  await assert.rejects(chooseWithDeepSeek(engine, makeGame(), fakeKey), /未从合法候选中选择/);
});

test('模型返回普通文字而不是 JSON 会被拒绝', async t => {
  t.mock.method(globalThis, 'fetch', async () => contentResponse('我接：发扬光大。'));
  await assert.rejects(chooseWithDeepSeek(engine, makeGame(), fakeKey), /格式不符合要求/);
});

test('缺少有效内容会被拒绝', async t => {
  t.mock.method(globalThis, 'fetch', async () => contentResponse(''));
  await assert.rejects(chooseWithDeepSeek(engine, makeGame(), fakeKey), /未返回有效内容/);
});

test('HTTP 错误仅给出安全提示，不暴露响应体或密钥', async t => {
  let status = 401;
  t.mock.method(globalThis, 'fetch', async () => new Response(`upstream echoed secret ${fakeKey}`, { status }));
  for (const [code, expected] of [[401, /API Key 无效/], [402, /余额不足/], [403, /访问被拒绝/], [429, /过于频繁/], [500, /HTTP 500/]]) {
    status = code;
    await assert.rejects(testConnection(fakeKey), error => {
      assert.match(error.message, expected);
      assert.equal(error.message.includes(fakeKey), false);
      assert.equal(error.message.includes('upstream'), false);
      return true;
    });
  }
});

test('连接测试发起短请求并返回成功状态', async t => {
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, DEEPSEEK_ENDPOINT);
    const body = JSON.parse(options.body);
    assert.equal(body.max_tokens, 24);
    assert.equal(body.response_format, undefined);
    assert.match(body.messages[0].content, /OK/);
    return contentResponse('OK');
  });
  assert.equal((await testConnection(fakeKey)).ok, true);
});
