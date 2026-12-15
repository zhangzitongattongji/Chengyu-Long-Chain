import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { spawn, spawnSync } from 'node:child_process';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { loadVocabulary, listProfiles } from '../vocabulary.mjs';
import { legalActions, normalizeState } from './state.mjs';
import { GUMBEL_CONFIG, OBJECTIVE_VERSION, RULES_VERSION } from '../config.mjs';

const PROJECT_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

export class KlentBridgeError extends Error {
  constructor(message, code = 'load_error') {
    super(message);
    this.name = 'KlentBridgeError';
    this.code = code;
  }
}
export const GumbelBridgeError = KlentBridgeError;

let detectedPython;
function detectPythonExecutable(explicitPython) {
  if (explicitPython !== undefined && explicitPython !== null && explicitPython !== '') {
    if (path.isAbsolute(explicitPython) || explicitPython.includes(path.sep) || explicitPython.includes('/')) {
      return fs.existsSync(explicitPython) ? explicitPython : null;
    }
    const probe = spawnSync(explicitPython, ['--version'], { windowsHide: true, timeout: 2500 });
    return probe.error || probe.status !== 0 ? null : explicitPython;
  }

  if (detectedPython) return detectedPython;
  const candidates = [
    path.join(PROJECT_ROOT, '.venv', 'Scripts', 'python.exe'),
    path.join(PROJECT_ROOT, '.venv', 'bin', 'python'),
    path.join(PROJECT_ROOT, '.venv-klent', 'Scripts', 'python.exe'),
    path.join(PROJECT_ROOT, '.venv-klent', 'bin', 'python'),
  ];
  candidates.push('python', 'python3');
  if (process.platform === 'win32') {
    const roots = new Set([path.parse(process.execPath).root, 'C:\\', 'D:\\']);
    for (const driveRoot of roots) {
      const condaPython = path.join(driveRoot, 'anaconda', 'python.exe');
      candidates.push(condaPython);
    }
  }
  for (const cmd of candidates) {
    if (path.isAbsolute(cmd) && !fs.existsSync(cmd)) continue;
    const probe = spawnSync(cmd, ['-c', "import importlib.util,sys; sys.exit(importlib.util.find_spec('torch') is None)"], { windowsHide: true, timeout: 3000 });
    if (probe.status === 0) {
      detectedPython = cmd;
      return cmd;
    }
  }
  return null;
}

export class KlentClient {
  constructor(options = {}) {
    this.projectRoot = options.projectRoot || PROJECT_ROOT;
    const envDir = process.env.CHENGYU_GUMBEL_MODEL_DIR || process.env.CHENGYU_KLENT_MODEL_DIR;
    const rawDir = options.modelDir ?? envDir;
    this.modelDir = rawDir
      ? path.resolve(rawDir)
      : path.join(this.projectRoot, GUMBEL_CONFIG.modelDir);
    this.explicitPython = options.pythonExecutable ?? process.env.CHENGYU_PYTHON;
    this.spawnSpec = options.spawnSpec || null; // 测试协议替身可注入 { command, args, cwd }
    this.protocolVersion = options.protocolVersion ?? GUMBEL_CONFIG.protocolVersion;
    this.encoderVersion = options.encoderVersion ?? GUMBEL_CONFIG.encoderVersion;
    this.requestTimeoutMs = options.requestTimeoutMs ?? GUMBEL_CONFIG.requestTimeoutMs;
    this.handshakeTimeoutMs = options.handshakeTimeoutMs ?? GUMBEL_CONFIG.handshakeTimeoutMs;
    this.algorithmId = options.algorithmId || 'gumbel';
    this.loadVocabularyFn = options.loadVocabulary || loadVocabulary;
    this.listProfilesFn = options.listProfiles || listProfiles;

    this.proc = null;
    this.rl = null;
    this.handshakeInfo = null;
    this.startingPromise = null;
    this.nextRequestId = 1;
    this.pending = new Map();
    this.lastLoadFailure = null;
    this.stderrTail = '';
  }

  _validateManifestObject(manifest, targetDictionaryId) {
    if (!manifest || typeof manifest !== 'object' || Array.isArray(manifest)) {
      return { available: false, status: 'load_error', reason: '模型清单格式无效' };
    }
    if (manifest.protocolVersion !== this.protocolVersion) {
      return { available: false, status: 'incompatible', reason: `模型协议版本不兼容（需要 ${this.protocolVersion}）` };
    }
    if (manifest.encoderVersion !== this.encoderVersion) {
      return { available: false, status: 'incompatible', reason: `模型状态编码版本不兼容（需要 ${this.encoderVersion}）` };
    }
    if (manifest.rulesVersion !== RULES_VERSION) {
      return { available: false, status: 'incompatible', reason: `模型规则版本不兼容（需要 ${RULES_VERSION}）` };
    }
    if (manifest.objectiveVersion !== OBJECTIVE_VERSION) {
      return { available: false, status: 'incompatible', reason: '权重训练目标不兼容，请安装新版接龙续航权重' };
    }
    const dictionaryId = manifest.dictionaryId;
    if (!dictionaryId || !this.listProfilesFn().includes(dictionaryId)) {
      return { available: false, status: 'incompatible', reason: `模型绑定的词库 profile 不存在：${dictionaryId || '未知'}` };
    }
    if (targetDictionaryId && dictionaryId !== targetDictionaryId) {
      return {
        available: false,
        status: 'incompatible',
        dictionaryId,
        reason: `当前模型绑定词库为 ${dictionaryId}，不能在 ${targetDictionaryId} 词库下混用`,
      };
    }
    let vocab;
    try {
      vocab = this.loadVocabularyFn(dictionaryId);
    } catch (error) {
      return { available: false, status: 'load_error', reason: `词库加载失败：${error.message}` };
    }
    if (manifest.vocabHash !== vocab.vocabHash || manifest.charHash !== vocab.charHash) {
      return { available: false, status: 'incompatible', dictionaryId, reason: '模型哈希与当前冻结词库或字符表不一致' };
    }
    const net = manifest.network;
    if (
      manifest.wordCount !== vocab.size ||
      manifest.characterCount !== vocab.characters.length ||
      !net ||
      typeof net !== 'object' ||
      net.featureDim !== GUMBEL_CONFIG.edgeFeatureDim ||
      !Number.isInteger(net.embedDim) ||
      net.embedDim <= 0 ||
      !Number.isInteger(net.hiddenDim) ||
      net.hiddenDim <= 0
    ) {
      return { available: false, status: 'incompatible', dictionaryId, reason: '模型图特征或网络形状与当前版本不匹配' };
    }
    if (typeof manifest.modelId !== 'string' || !manifest.modelId.trim()) {
      return { available: false, status: 'incompatible', dictionaryId, reason: '模型清单缺少有效 modelId' };
    }
    return {
      available: true,
      status: 'ready',
      dictionaryId,
      modelId: manifest.modelId,
      vocab,
      manifest,
    };
  }

  inspectStatus(targetDictionaryId = null) {
    const manifestPath = path.join(this.modelDir, 'model_manifest.json');
    const weightsPath = path.join(this.modelDir, 'model_weights.pt');
    if (!fs.existsSync(manifestPath) || !fs.existsSync(weightsPath)) {
      return { available: false, status: 'missing_weights', reason: '未训练／未安装权重，暂不可用' };
    }

    let manifest;
    try {
      manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
    } catch (error) {
      return { available: false, status: 'load_error', reason: `无法读取 model_manifest.json：${error.message}` };
    }

    const check = this._validateManifestObject(manifest, targetDictionaryId);
    if (!check.available) return check;

    if (!this.spawnSpec) {
      const pythonCmd = detectPythonExecutable(this.explicitPython ?? process.env.CHENGYU_PYTHON);
      if (!pythonCmd) {
        return {
          available: false,
          status: 'missing_runtime',
          dictionaryId: check.dictionaryId,
          reason: '未找到可用的 Python 运行环境（可通过 CHENGYU_PYTHON 指定解释器）',
        };
      }
    }

    if (this.lastLoadFailure) {
      return {
        available: false,
        status: this.lastLoadFailure.code === 'incompatible' ? 'incompatible' : 'load_error',
        dictionaryId: check.dictionaryId,
        reason: this.lastLoadFailure.message,
      };
    }

    return {
      available: true,
      status: 'ready',
      dictionaryId: check.dictionaryId,
      modelId: check.modelId,
      reason: this.handshakeInfo
        ? `本地常驻推理已握手就绪（${check.modelId} · ${check.dictionaryId}）`
        : `模型文件与词库校验通过（${check.modelId} · ${check.dictionaryId}）`,
    };
  }

  async ensureReady(targetDictionaryId = null) {
    // 若此前因首次冷启动超时等瞬时原因失败，允许在新请求时重新尝试启动握手。
    if (this.lastLoadFailure && !this.proc && !this.startingPromise) {
      this.lastLoadFailure = null;
    }
    const precheck = this.inspectStatus(targetDictionaryId);
    if (!precheck.available) {
      throw new KlentBridgeError(precheck.reason, precheck.status);
    }

    if (this.proc && this.handshakeInfo) {
      if (targetDictionaryId && this.handshakeInfo.dictionaryId !== targetDictionaryId) {
        throw new KlentBridgeError(
          `当前模型绑定词库为 ${this.handshakeInfo.dictionaryId}，不能在 ${targetDictionaryId} 词库下混用`,
          'incompatible',
        );
      }
      return this.handshakeInfo;
    }

    if (this.startingPromise) {
      return this.startingPromise;
    }

    this.startingPromise = this._spawnAndHandshake(targetDictionaryId).finally(() => {
      this.startingPromise = null;
    });
    return this.startingPromise;
  }

  async _spawnAndHandshake(targetDictionaryId) {
    const manifest = JSON.parse(fs.readFileSync(path.join(this.modelDir, 'model_manifest.json'), 'utf8'));
    const check = this._validateManifestObject(manifest, targetDictionaryId);
    if (!check.available) {
      throw new KlentBridgeError(check.reason, check.status);
    }

    let command;
    let args;
    let cwd = this.projectRoot;
    if (this.spawnSpec) {
      command = this.spawnSpec.command;
      args = this.spawnSpec.args || [];
      if (this.spawnSpec.cwd) cwd = this.spawnSpec.cwd;
    } else {
      command = detectPythonExecutable(this.explicitPython ?? process.env.CHENGYU_PYTHON);
      if (!command) {
        throw new KlentBridgeError('未找到可用的 Python 运行环境', 'missing_runtime');
      }
      args = ['-m', 'training.infer', '--model-dir', this.modelDir];
    }

    this.stderrTail = '';
    const child = spawn(command, args, {
      cwd,
      windowsHide: true,
      stdio: ['pipe', 'pipe', 'pipe'],
      env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
    });
    this.proc = child;

    child.stderr.setEncoding('utf8');
    child.stderr.on('data', (chunk) => {
      this.stderrTail = (this.stderrTail + chunk).slice(-2000);
    });

    const rl = readline.createInterface({ input: child.stdout, crlfDelay: Infinity });
    this.rl = rl;

    return new Promise((resolve, reject) => {
      let settled = false;
      const timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        const err = new KlentBridgeError('KLENT 推理子进程启动握手超时', 'load_error');
        this.lastLoadFailure = err;
        this._teardownProcess();
        reject(err);
      }, this.handshakeTimeoutMs);

      const failHandshake = (code, message) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        const err = new KlentBridgeError(message, code);
        this.lastLoadFailure = err;
        this._teardownProcess();
        reject(err);
      };

      const onStartupExit = (exitCode) => {
        const extra = this.stderrTail.trim() ? `（${this.stderrTail.trim().split(/\r?\n/).at(-1)}）` : '';
        failHandshake('load_error', `KLENT 推理进程启动失败，退出码 ${exitCode ?? 'unknown'}${extra}`);
      };

      child.once('error', (error) => {
        const code = error.code === 'ENOENT' ? 'missing_runtime' : 'load_error';
        failHandshake(code, `无法启动 Python 推理进程：${error.message}`);
      });
      child.once('exit', onStartupExit);

      const onFirstLine = (line) => {
        const trimmed = line.trim();
        if (!trimmed) return;
        rl.off('line', onFirstLine);
        child.off('exit', onStartupExit);

        let msg;
        try {
          msg = JSON.parse(trimmed);
        } catch {
          failHandshake('load_error', 'KLENT 握手阶段收到非 JSON 输出');
          return;
        }

        if (msg?.type === 'handshake_error' || msg?.error) {
          const rawCode = msg?.error?.code || 'load_error';
          const mapped = ['missing_weights', 'incompatible', 'missing_runtime'].includes(rawCode) ? rawCode : 'load_error';
          failHandshake(mapped, msg?.error?.message || 'KLENT 模型加载失败');
          return;
        }

        const info = msg?.info;
        if (
          msg?.type !== 'handshake' ||
          msg?.ready !== true ||
          !info ||
          info.protocolVersion !== this.protocolVersion ||
          info.encoderVersion !== this.encoderVersion ||
          info.rulesVersion !== RULES_VERSION ||
          info.objectiveVersion !== OBJECTIVE_VERSION ||
          info.vocabHash !== check.vocab.vocabHash ||
          info.charHash !== check.vocab.charHash ||
          info.modelId !== check.modelId
        ) {
          failHandshake('incompatible', 'KLENT 子进程握手身份与本地词库或清单不一致');
          return;
        }

        settled = true;
        clearTimeout(timer);
        this.lastLoadFailure = null;
        this.handshakeInfo = { ...info, dictionaryId: check.dictionaryId };
        this._attachRuntimeListeners(child, rl);
        resolve(this.handshakeInfo);
      };

      rl.on('line', onFirstLine);
    });
  }

  _attachRuntimeListeners(child, rl) {
    rl.on('line', (line) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      let msg;
      try {
        msg = JSON.parse(trimmed);
      } catch {
        // 协议被非 JSON 输出污染：拒绝所有挂起请求并重启干净进程。
        this._failAllPending(new KlentBridgeError('KLENT 推理进程返回了损坏的 JSON 协议消息', 'protocol_error'));
        this._teardownProcess();
        return;
      }

      const requestId = msg?.requestId;
      if (requestId === undefined || requestId === null || !this.pending.has(requestId)) {
        // 未知请求 ID 或已超时的过期响应：直接丢弃，绝不推进任何对局。
        return;
      }

      const entry = this.pending.get(requestId);
      this.pending.delete(requestId);
      clearTimeout(entry.timer);

      if (msg.error) {
        entry.reject(new KlentBridgeError(msg.error.message || 'KLENT 推理返回错误', msg.error.code || 'infer_error'));
        return;
      }
      entry.resolve(msg);
    });

    child.on('exit', (code, signal) => {
      if (this.proc === child) {
        this.proc = null;
        this.rl = null;
        this.handshakeInfo = null;
      }
      this._failAllPending(
        new KlentBridgeError(`KLENT 推理子进程异常退出（code=${code ?? 'null'}, signal=${signal ?? 'null'}）`, 'process_exit'),
      );
    });

    child.on('error', (error) => {
      this._failAllPending(new KlentBridgeError(`KLENT 推理子进程错误：${error.message}`, 'process_error'));
      this._teardownProcess();
    });
  }

  _failAllPending(error) {
    for (const [id, entry] of this.pending) {
      clearTimeout(entry.timer);
      this.pending.delete(id);
      entry.reject(error);
    }
  }

  _teardownProcess() {
    if (this.rl) {
      try { this.rl.close(); } catch {}
      this.rl = null;
    }
    if (this.proc) {
      const proc = this.proc;
      this.proc = null;
      this.handshakeInfo = null;
      try { proc.kill(); } catch {}
    }
  }

  async decide({ state, vocabulary, gameId = null, revision = 0, timeLimitMs }) {
    const start = performance.now();
    const normalized = normalizeState(state, vocabulary);
    const legal = legalActions(normalized, vocabulary);
    if (legal.length === 0) {
      return {
        actionId: null,
        word: null,
        requestedAlgorithm: this.algorithmId,
        executedAlgorithm: this.algorithmId,
        reason: '当前局面没有合法动作。',
        elapsedMs: 0,
        status: 'no_action',
        stats: {},
      };
    }

    const info = await this.ensureReady(vocabulary.dictionaryId);
    const requestId = `req-${this.nextRequestId++}`;
    const timeoutMs = Math.max(200, timeLimitMs ? Math.max(timeLimitMs, this.requestTimeoutMs) : this.requestTimeoutMs);

    const response = await new Promise((resolve, reject) => {
      if (!this.proc || !this.proc.stdin.writable) {
        reject(new KlentBridgeError('KLENT 推理进程管道不可写', 'process_exit'));
        return;
      }
      const timer = setTimeout(() => {
        if (!this.pending.delete(requestId)) return;
        // 超时后销毁当前子进程，防止阻塞或后续滞后消息干扰状态。
        this._teardownProcess();
        reject(new KlentBridgeError('KLENT 本地模型推理超时', 'timeout'));
      }, timeoutMs);

      this.pending.set(requestId, { resolve, reject, timer });
      const payload = JSON.stringify({
        type: 'infer',
        requestId,
        gameId,
        revision,
        state: normalized,
      }) + '\n';
      this.proc.stdin.write(payload, 'utf8', (err) => {
        if (err && this.pending.delete(requestId)) {
          clearTimeout(timer);
          reject(new KlentBridgeError(`写入推理请求失败：${err.message}`, 'write_error'));
        }
      });
    });

    if (response.gameId !== undefined && response.gameId !== null && gameId !== null && response.gameId !== gameId) {
      throw new KlentBridgeError('KLENT 响应的 gameId 与当前请求不匹配', 'stale_response');
    }
    if (response.revision !== undefined && response.revision !== null && response.revision !== revision) {
      throw new KlentBridgeError('KLENT 响应的局面 revision 与当前请求不匹配', 'stale_response');
    }

    const actionId = response.actionId;
    if (!Number.isInteger(actionId) || !legal.includes(actionId)) {
      throw new KlentBridgeError(`KLENT 返回了非法或越界动作：${String(actionId)}`, 'illegal_action');
    }
    const expectedWord = vocabulary.word(actionId);
    if (response.word && response.word !== expectedWord) {
      throw new KlentBridgeError('KLENT 返回的成语文本与词表 ID 不一致', 'word_mismatch');
    }

    const elapsedMs = Math.round(performance.now() - start);
    const modelId = response.modelId || info.modelId;
    const stats = {
      legalCandidates: legal.length,
      ...(Number.isFinite(response.halvingEvaluated) ? { halvingEvaluated: response.halvingEvaluated } : {}),
      ...(Number.isFinite(response.topQ) ? { topQ: response.topQ } : {}),
      ...(Number.isFinite(response.inferMs) ? { inferMs: response.inferMs } : {}),
    };
    const halvingNote = Number.isFinite(response.halvingEvaluated)
      ? `经 Sequential Halving 前瞻评估 ${response.halvingEvaluated} 个高潜力分支`
      : '按图特征策略与价值打分';

    return {
      actionId,
      word: expectedWord,
      requestedAlgorithm: this.algorithmId,
      executedAlgorithm: this.algorithmId,
      reason: `Gumbel 图策略网络（${modelId}）在 ${legal.length} 个合法候选中${halvingNote}完成决策。`,
      elapsedMs,
      status: 'ok',
      stats,
      modelId,
    };
  }

  shutdown() {
    this._failAllPending(new KlentBridgeError('服务正在关闭', 'shutdown'));
    if (this.proc && this.proc.stdin?.writable) {
      try {
        this.proc.stdin.write(JSON.stringify({ type: 'shutdown', requestId: 'shutdown' }) + '\n');
      } catch {}
    }
    this._teardownProcess();
  }
}

export const GumbelClient = KlentClient;
