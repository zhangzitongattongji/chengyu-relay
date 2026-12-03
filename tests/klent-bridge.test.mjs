import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { loadVocabulary } from '../vocabulary.mjs';
import { createState, legalActions, applyAction, isTerminal } from '../algorithms/state.mjs';
import { KlentClient } from '../algorithms/klent-client.mjs';
import { KLENT_CONFIG, RULES_VERSION } from '../config.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function makeValidTinyManifest(overrides = {}) {
  const tiny = loadVocabulary('tiny');
  return {
    formatVersion: 1,
    modelId: 'test-klent-tiny',
    protocolVersion: KLENT_CONFIG.protocolVersion,
    encoderVersion: KLENT_CONFIG.encoderVersion,
    rulesVersion: RULES_VERSION,
    dictionaryId: 'tiny',
    vocabHash: tiny.vocabHash,
    charHash: tiny.charHash,
    wordCount: tiny.size,
    characterCount: tiny.characters.length,
    network: {
      wordCount: tiny.size,
      characterCount: tiny.characters.length,
      inputSize: tiny.size + tiny.characters.length + 1,
      hiddenLayers: [32],
      activation: 'relu',
    },
    ...overrides,
  };
}

test('I04: KLENT 状态准确区分 missing_weights、missing_runtime、incompatible、load_error 与 ready', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'klent-status-test-'));
  try {
    // 1. 缺少权重文件 -> missing_weights
    const cMissing = new KlentClient({ modelDir: tmpDir });
    assert.equal(cMissing.inspectStatus().status, 'missing_weights');

    // 2. 损坏的 JSON -> load_error
    fs.writeFileSync(path.join(tmpDir, 'model_weights.pt'), 'dummy');
    fs.writeFileSync(path.join(tmpDir, 'model_manifest.json'), '{bad json');
    const cCorrupt = new KlentClient({ modelDir: tmpDir });
    assert.equal(cCorrupt.inspectStatus().status, 'load_error');

    // 3. 哈希或词库不匹配 -> incompatible
    fs.writeFileSync(path.join(tmpDir, 'model_manifest.json'), JSON.stringify(makeValidTinyManifest({ vocabHash: '0'.repeat(64) })));
    const cBadHash = new KlentClient({ modelDir: tmpDir });
    assert.equal(cBadHash.inspectStatus().status, 'incompatible');

    // 4. 清单合法但绑定 tiny，请求在 full 词库使用 -> incompatible
    fs.writeFileSync(path.join(tmpDir, 'model_manifest.json'), JSON.stringify(makeValidTinyManifest()));
    const cProfileMismatch = new KlentClient({ modelDir: tmpDir });
    assert.equal(cProfileMismatch.inspectStatus('full').status, 'incompatible');

    // 5. 清单合法但找不到 Python 运行时 -> missing_runtime
    const cNoPython = new KlentClient({ modelDir: tmpDir, pythonExecutable: path.join(tmpDir, 'no-such-python.exe') });
    assert.equal(cNoPython.inspectStatus('tiny').status, 'missing_runtime');

    // 6. 清单与运行时均就绪 -> ready
    const cReady = new KlentClient({ modelDir: tmpDir, spawnSpec: { command: process.execPath, args: ['-v'] } });
    const ok = cReady.inspectStatus('tiny');
    assert.equal(ok.available, true);
    assert.equal(ok.status, 'ready');
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('I05: KLENT 常驻子进程协议替身验证（进程复用、过期响应忽略、异常与超时拒绝）', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'klent-proto-test-'));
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
      encoderVersion: manifest.encoderVersion,
    })};
process.stdout.write(JSON.stringify({ type: 'handshake', ready: true, info }) + '\\n');
const rl = readline.createInterface({ input: process.stdin });
rl.on('line', (line) => {
  const req = JSON.parse(line);
  if (req.type === 'shutdown') { process.exit(0); }
  // 先故意发一条未知 requestId 的过期噪音响应，验证客户端会忽略它。
  process.stdout.write(JSON.stringify({ requestId: 'stale-999', actionId: 999999, word: '无效噪音' }) + '\\n');
  if (req.gameId === 'trigger-illegal') {
    process.stdout.write(JSON.stringify({ requestId: req.requestId, gameId: req.gameId, revision: req.revision, actionId: 0, word: '${tiny.word(0)}', modelId: info.modelId }) + '\\n');
    return;
  }
  if (req.gameId === 'trigger-hang') {
    return; // 模拟超时不响应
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
    inferMs: 1.2,
  }) + '\\n');
});
`,
    'utf8',
  );

  // 找一个在 tiny 中有合法后继的开局（且合法动作非 0，方便测试非法动作拦截）。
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

  const client = new KlentClient({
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
    assert.equal(d1.executedAlgorithm, 'klent');
    assert.equal(d1.modelId, 'test-klent-tiny');

    // 第二次请求必须复用同一个常驻子进程 PID，且忽略 stale-999。
    const d2 = await client.decide({ state, vocabulary: tiny, gameId: 'g-1', revision: 3, timeLimitMs: 250 });
    assert.equal(client.proc?.pid, pid1);
    assert.equal(d2.actionId, legalId);

    // 返回非法动作必须被 Node 二次校验拦截。
    await assert.rejects(
      () => client.decide({ state, vocabulary: tiny, gameId: 'trigger-illegal', revision: 5, timeLimitMs: 250 }),
      /非法或越界动作/,
    );

    // 请求超时必须拒绝并清理卡死子进程。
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

test('R04: Node 与 Python 对相同 tiny 词库 fixture 的合法动作、后继与终局完全一致', () => {
  const probe = spawnSync('python', ['--version'], { windowsHide: true });
  assert.equal(probe.status, 0, '本机应可调用 Python 标准库运行 training.env');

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
      // 故意选择最后一个合法动作，构造乱序 wordId，验证跨语言 usedIds 一致性。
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
  const run = spawnSync('python', ['-c', pyCode], {
    cwd: ROOT,
    input: JSON.stringify(nodeTraces),
    encoding: 'utf8',
    windowsHide: true,
  });
  assert.equal(run.status, 0, run.stderr);
  assert.match(run.stdout, /R04_OK/);
});
