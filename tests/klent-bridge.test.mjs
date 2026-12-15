import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { loadVocabulary } from '../vocabulary.mjs';
import { createState, legalActions, applyAction, isTerminal } from '../algorithms/state.mjs';
import { GumbelClient } from '../algorithms/klent-client.mjs';
import { GUMBEL_CONFIG, OBJECTIVE_VERSION, RULES_VERSION } from '../config.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function makeValidTinyManifest(overrides = {}) {
  const tiny = loadVocabulary('tiny');
  return {
    formatVersion: 2,
    modelId: 'test-gumbel-tiny',
    protocolVersion: GUMBEL_CONFIG.protocolVersion,
    encoderVersion: GUMBEL_CONFIG.encoderVersion,
    rulesVersion: RULES_VERSION,
    objectiveVersion: OBJECTIVE_VERSION,
    dictionaryId: 'tiny',
    vocabHash: tiny.vocabHash,
    charHash: tiny.charHash,
    wordCount: tiny.size,
    characterCount: tiny.characters.length,
    network: {
      arch: 'gumbel-graph-v1',
      wordCount: tiny.size,
      characterCount: tiny.characters.length,
      featureDim: GUMBEL_CONFIG.edgeFeatureDim,
      embedDim: 24,
      hiddenDim: 64,
      dualRoleHeads: true,
    },
    ...overrides,
  };
}

test('I04: Gumbel 模型状态准确区分 missing_weights、missing_runtime、incompatible、load_error 与 ready', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gumbel-status-test-'));
  try {
    const cMissing = new GumbelClient({ modelDir: tmpDir });
    assert.equal(cMissing.inspectStatus().status, 'missing_weights');

    fs.writeFileSync(path.join(tmpDir, 'model_weights.pt'), 'dummy');
    fs.writeFileSync(path.join(tmpDir, 'model_manifest.json'), '{bad json');
    const cCorrupt = new GumbelClient({ modelDir: tmpDir });
    assert.equal(cCorrupt.inspectStatus().status, 'load_error');

    fs.writeFileSync(path.join(tmpDir, 'model_manifest.json'), JSON.stringify(makeValidTinyManifest({ vocabHash: '0'.repeat(64) })));
    const cBadHash = new GumbelClient({ modelDir: tmpDir });
    assert.equal(cBadHash.inspectStatus().status, 'incompatible');

    fs.writeFileSync(path.join(tmpDir, 'model_manifest.json'), JSON.stringify(makeValidTinyManifest({ objectiveVersion: undefined })));
    assert.match(cBadHash.inspectStatus().reason, /训练目标不兼容/);

    fs.writeFileSync(path.join(tmpDir, 'model_manifest.json'), JSON.stringify(makeValidTinyManifest()));
    const cProfileMismatch = new GumbelClient({ modelDir: tmpDir });
    assert.equal(cProfileMismatch.inspectStatus('full').status, 'incompatible');

    const cNoPython = new GumbelClient({ modelDir: tmpDir, pythonExecutable: path.join(tmpDir, 'no-such-python.exe') });
    assert.equal(cNoPython.inspectStatus('tiny').status, 'missing_runtime');

    const cReady = new GumbelClient({ modelDir: tmpDir, spawnSpec: { command: process.execPath, args: ['-v'] } });
    const ok = cReady.inspectStatus('tiny');
    assert.equal(ok.available, true);
    assert.equal(ok.status, 'ready');
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('I05: 常驻子进程协议替身验证（进程复用、过期响应忽略、异常与超时拒绝）', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gumbel-proto-test-'));
  const tiny = loadVocabulary('tiny');
  const manifest = makeValidTinyManifest();
  fs.writeFileSync(path.join(tmpDir, 'model_weights.pt'), 'fixture-placeholder');
  fs.writeFileSync(path.join(tmpDir, 'model_manifest.json'), JSON.stringify(manifest));

  const mockScript = path.join(tmpDir, 'mock-infer.mjs');
  fs.writeFileSync(
    mockScript,
    `
import readline from 'node:readline';
const info = ${JSON.stringify({
      protocolVersion: manifest.protocolVersion,
      modelId: manifest.modelId,
      vocabHash: manifest.vocabHash,
      charHash: manifest.charHash,
      rulesVersion: manifest.rulesVersion,
      objectiveVersion: manifest.objectiveVersion,
      encoderVersion: manifest.encoderVersion,
    })};
process.stdout.write(JSON.stringify({ type: 'handshake', ready: true, info }) + '\\n');
const rl = readline.createInterface({ input: process.stdin });
rl.on('line', (line) => {
  const req = JSON.parse(line);
  if (req.type === 'shutdown') { process.exit(0); }
  process.stdout.write(JSON.stringify({ requestId: 'stale-999', actionId: 999999, word: '无效噪音' }) + '\\n');
  if (req.gameId === 'trigger-illegal') {
    process.stdout.write(JSON.stringify({ requestId: req.requestId, gameId: req.gameId, revision: req.revision, actionId: 0, word: '${tiny.word(0)}', modelId: info.modelId }) + '\\n');
    return;
  }
  if (req.gameId === 'trigger-hang') {
    return;
  }
  const legalId = Number(process.env.MOCK_LEGAL_ID);
  const legalWord = process.env.MOCK_LEGAL_WORD;
  process.stdout.write(JSON.stringify({
    requestId: req.requestId,
    gameId: req.gameId,
    revision: req.revision,
    actionId: legalId,
    word: legalWord,
    modelId: info.modelId,
    status: 'ok',
    inferMs: 1.4,
    halvingEvaluated: 6,
  }) + '\\n');
});
`,
    'utf8',
  );

  const openingId = tiny.words.findIndex((_, id) => {
    const cands = tiny.candidates(tiny.last(id), [id]);
    return cands.length > 0 && !cands.includes(0);
  });
  const state = createState({
    requiredChar: tiny.last(openingId),
    usedIds: [openingId],
    toPlay: 0,
    vocabHash: tiny.vocabHash,
  });
  const legalId = tiny.candidates(state.requiredChar, state.usedIds)[0];
  process.env.MOCK_LEGAL_ID = String(legalId);
  process.env.MOCK_LEGAL_WORD = tiny.word(legalId);

  const client = new GumbelClient({
    modelDir: tmpDir,
    requestTimeoutMs: 250,
    spawnSpec: { command: process.execPath, args: [mockScript] },
  });

  try {
    const d1 = await client.decide({ state, vocabulary: tiny, gameId: 'g-1', revision: 1, timeLimitMs: 250 });
    const pid1 = client.proc?.pid;
    assert.ok(pid1, '子进程应保持常驻');
    assert.equal(d1.actionId, legalId);
    assert.equal(d1.word, tiny.word(legalId));
    assert.equal(d1.executedAlgorithm, 'gumbel');
    assert.equal(d1.modelId, 'test-gumbel-tiny');
    assert.equal(d1.stats.halvingEvaluated, 6);

    const d2 = await client.decide({ state, vocabulary: tiny, gameId: 'g-1', revision: 3, timeLimitMs: 250 });
    assert.equal(client.proc?.pid, pid1);
    assert.equal(d2.actionId, legalId);

    await assert.rejects(
      () => client.decide({ state, vocabulary: tiny, gameId: 'trigger-illegal', revision: 5, timeLimitMs: 250 }),
      /非法或越界动作/,
    );

    await assert.rejects(
      () => client.decide({ state, vocabulary: tiny, gameId: 'trigger-hang', revision: 7, timeLimitMs: 200 }),
      /超时/,
    );
    assert.equal(client.proc, null);
  } finally {
    client.shutdown();
    delete process.env.MOCK_LEGAL_ID;
    delete process.env.MOCK_LEGAL_WORD;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('R04: Node 与 Python 对相同 tiny 词库 fixture 的合法动作、后继与终局完全一致', (t) => {
  const python = process.env.CHENGYU_PYTHON || (fs.existsSync('D:\\anaconda\\python.exe') ? 'D:\\anaconda\\python.exe' : 'python');
  const probe = spawnSync(python, ['--version'], { windowsHide: true });
  if (probe.status !== 0 && !process.env.CHENGYU_PYTHON) {
    t.skip('未找到 Python，设置 CHENGYU_PYTHON 后可运行跨语言测试');
    return;
  }
  assert.equal(probe.status, 0, 'CHENGYU_PYTHON 需要指向可运行的 Python');

  const tiny = loadVocabulary('tiny');
  const openings = JSON.parse(fs.readFileSync(path.join(ROOT, 'data', 'profiles', 'tiny', 'openings_validation.json'), 'utf8')).slice(0, 5);

  const nodeTraces = openings.map((openingId) => {
    let s = createState({ requiredChar: tiny.last(openingId), usedIds: [openingId], toPlay: 0, vocabHash: tiny.vocabHash });
    const steps = [];
    for (let ply = 0; ply < 4; ply++) {
      const legal = legalActions(s, tiny);
      const terminal = isTerminal(s, tiny);
      steps.push({ state: s, legal, terminal });
      if (terminal) break;
      s = applyAction(s, legal.at(-1), tiny);
    }
    return { openingId, steps };
  });

  const pyCode = `
import json, sys
from training.env import IdiomDictionary
d = IdiomDictionary('data/profiles/tiny')
traces = json.loads(sys.stdin.read())
for item in traces:
    for step in item['steps']:
        st = d.state_from_dict(step['state'])
        py_legal = d.legal_actions(st)
        py_term = (len(py_legal) == 0)
        assert py_legal == step['legal'], f"legal mismatch: {py_legal} != {step['legal']}"
        assert py_term == step['terminal'], f"terminal mismatch"
print("R04_OK")
`;
  const run = spawnSync(python, ['-c', pyCode], {
    cwd: ROOT,
    input: JSON.stringify(nodeTraces),
    encoding: 'utf8',
    env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
    windowsHide: true,
  });
  assert.equal(run.status, 0, run.stderr);
  assert.match(run.stdout, /R04_OK/);
});
