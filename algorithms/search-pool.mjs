import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';
import { SEARCH_CONFIG } from '../config.mjs';

const ROOT = path.dirname(fileURLToPath(import.meta.url));

// 每个 profile 一个常驻 worker，避免每步复制整份词库或重复启动线程。
export class SearchPool {
  constructor() {
    this.workers = new Map();
    this.nextId = 1;
    this.pending = new Map();
  }

  workerFor(dictionaryId) {
    if (!this.workers.has(dictionaryId)) {
      const worker = new Worker(path.join(ROOT, 'search-worker.mjs'), {
        workerData: { dictionaryId },
      });
      worker.on('message', (message) => {
        const entry = this.pending.get(message.id);
        if (!entry) return;
        this.pending.delete(message.id);
        clearTimeout(entry.timeout);
        if (message.error) entry.reject(new Error(message.error.message));
        else entry.resolve(message.decision);
      });
      worker.on('error', (error) => {
        for (const [id, entry] of this.pending) {
          if (entry.dictionaryId === dictionaryId) {
            clearTimeout(entry.timeout);
            this.pending.delete(id);
            entry.reject(error);
          }
        }
        this.workers.delete(dictionaryId);
      });
      worker.on('exit', () => {
        for (const [id, entry] of this.pending) {
          if (entry.dictionaryId === dictionaryId) {
            clearTimeout(entry.timeout);
            this.pending.delete(id);
            entry.reject(new Error('搜索 worker 异常退出。'));
          }
        }
        this.workers.delete(dictionaryId);
      });
      this.workers.set(dictionaryId, worker);
    }
    return this.workers.get(dictionaryId);
  }

  async decide({ dictionaryId, state, algorithm, timeLimitMs, seed }) {
    const worker = this.workerFor(dictionaryId);
    const id = this.nextId++;
    const limits = {
      ...(SEARCH_CONFIG[algorithm] || {}),
    };
    return new Promise((resolve, reject) => {
      const timeout = setTimeout(() => {
        const entry = this.pending.get(id);
        if (!entry) return;
        this.pending.delete(id);
        // 终止卡死的 worker，后续请求会自动重建新 worker。
        const currentWorker = this.workers.get(dictionaryId);
        if (currentWorker === worker) {
          this.workers.delete(dictionaryId);
          try { worker.terminate(); } catch {}
        }
        reject(new Error('本地算法计算超时，请刷新局面后重试。'));
      }, SEARCH_CONFIG.workerTimeoutMs);
      this.pending.set(id, { resolve, reject, dictionaryId, timeout });
      worker.postMessage({ type: 'decide', id, state, algorithm, timeLimitMs, seed, limits });
    });
  }

  shutdown() {
    for (const entry of this.pending.values()) {
      clearTimeout(entry.timeout);
      entry.reject(new Error('服务已关闭。'));
    }
    this.pending.clear();
    for (const worker of this.workers.values()) {
      try { worker.postMessage({ type: 'shutdown' }); } catch {}
      try { worker.terminate(); } catch {}
    }
    this.workers.clear();
  }
}
