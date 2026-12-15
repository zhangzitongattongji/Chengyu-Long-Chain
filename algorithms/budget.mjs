import { performance } from 'node:perf_hooks';

export class BudgetExhausted extends Error {
  constructor(reason) {
    super(reason === 'nodes' ? '搜索达到节点上限。' : reason === 'aborted' ? '搜索已取消。' : '搜索达到时间上限。');
    this.name = 'BudgetExhausted';
    this.reason = reason;
  }
}

export class SearchBudget {
  constructor(options = {}) {
    const limits = options.limits || {};
    this.timeLimitMs = options.timeLimitMs ?? limits.timeLimitMs ?? 300;
    if (this.timeLimitMs !== Infinity && (!Number.isFinite(this.timeLimitMs) || this.timeLimitMs < 0)) {
      throw new TypeError('timeLimitMs 必须是非负数或 Infinity。');
    }
    this.nodeLimit = options.nodeLimit ?? limits.nodeLimit ?? Infinity;
    if (this.nodeLimit !== Infinity && (!Number.isInteger(this.nodeLimit) || this.nodeLimit < 0)) {
      throw new TypeError('nodeLimit 必须是非负整数或 Infinity。');
    }
    this.signal = options.signal || limits.signal;
    this.deadline = this.timeLimitMs === Infinity ? Infinity : performance.now() + this.timeLimitMs;
    this.nodes = 0;
    this.checks = 0;
    this.reason = null;
  }

  check(forceTimeCheck = false) {
    this.checks++;
    if (this.signal?.aborted) return this.stop('aborted');
    if (this.nodes > this.nodeLimit) return this.stop('nodes');
    if (forceTimeCheck || this.checks % 32 === 0) {
      if (performance.now() >= this.deadline) return this.stop('time');
    }
  }

  visit() {
    if (this.nodes >= this.nodeLimit) return this.stop('nodes');
    this.nodes++;
    this.check();
  }

  checkTime() {
    this.check(true);
  }

  stop(reason) {
    this.reason = reason;
    throw new BudgetExhausted(reason);
  }
}
