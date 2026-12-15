import { parentPort, workerData } from 'node:worker_threads';
import { loadVocabulary } from '../vocabulary.mjs';
import { decide } from './dispatcher.mjs';

// A/B/C 的 worker 入口：按 profile 缓存词库，处理主线程异步决策请求。
const { dictionaryId } = workerData || {};
const vocabulary = loadVocabulary(dictionaryId || 'full');

parentPort.on('message', async (message) => {
  if (message?.type === 'shutdown') {
    process.exit(0);
  }
  if (message?.type !== 'decide') {
    parentPort.postMessage({ id: message?.id, error: { code: 'BAD_REQUEST', message: '未知 worker 请求类型。' } });
    return;
  }
  try {
    const decision = await decide({
      state: message.state,
      vocabulary,
      algorithm: message.algorithm,
      timeLimitMs: message.timeLimitMs,
      seed: message.seed,
      limits: message.limits || {},
    });
    parentPort.postMessage({ id: message.id, decision });
  } catch (error) {
    parentPort.postMessage({ id: message.id, error: { code: error.code || 'SEARCH_ERROR', message: error.message || '搜索失败。' } });
  }
});
