/* 从 index.html 抽出内联脚本，用最小 DOM 桩加载，供单元测试与参数扫描复用。 */
const fs = require('node:fs');
const path = require('node:path');

const DEFAULT_INPUTS = {
  gpu: 'b200', gpuPerNode: 8, nodes: 128, nodesPerDomain: 32, rdmaBW: 320, nvBW: 1800, pcieBW: 120, ddrBW: 960,
  memUtil: 90, model: 'glm53', wq: 'fp8', kq: 'fp8', scenario: 'coding',
  histLen: 47600, newLen: 8400, outLen: 700, ttftTarget: 2240, tpsTarget: 80,
  busyFrom: 10, busyTo: 17, busyLoad: 100, idleLoad: 30,
  pd: false, pdMode: 'split', g1On: true, g2On: true, g25On: true, g4On: true,
  g2GB: 384, g25GB: 640, g4CapTB: 384, g4Bw: 240, g4N: 6, nodeStoreBw: 80,
  wsHours: 2, freshSessionPct: 0, kvHitDist: 'uniform',
  dwpd: 1, lifeYr: 5, slaPct: '95',
  inflight: 0, tpForce: 0, ppForce: 0
};

function makeElement(id) {
  const listeners = {};
  const el = {
    id,
    value: '',
    checked: false,
    disabled: false,
    textContent: '',
    innerHTML: '',
    _listeners: listeners,
    classList: {
      _s: new Set(),
      toggle(c, on) { if (on === undefined) on = !this._s.has(c); on ? this._s.add(c) : this._s.delete(c); },
      add(c) { this._s.add(c); },
      remove(c) { this._s.delete(c); },
      contains(c) { return this._s.has(c); }
    },
    addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
    querySelectorAll() { return []; },
    querySelector() { return null; }
  };
  return el;
}

function loadCalculator(htmlPath = path.join(__dirname, '..', 'index.html')) {
  const html = fs.readFileSync(htmlPath, 'utf8');
  const m = /<script>([\s\S]*?)<\/script>/.exec(html);
  if (!m) throw new Error('index.html 中找不到 <script> 块');
  const code = m[1];
  const els = new Map();
  const document = {
    getElementById(id) {
      if (!els.has(id)) els.set(id, makeElement(id));
      return els.get(id);
    },
    addEventListener() {},
    querySelectorAll() { return []; }
  };
  // 脚本里的 $() 在调用时才读全局 document，因此测试期间保持挂载
  globalThis.document = document;
  const api = new Function(
    code +
    '\n;return {compute, readCfg, computeTier, shapeCandidates, instancePerf, ' +
    'throughputOf, loadRatio, ttftOf, shapeLabel, bytes, fmt, fmtBw, msf, pb, clamp, ' +
    'kvProfile, fixedStateBytesOf, hasLinearState, kvShardOf, stateShardOf, slotsForShape, ' +
    'MODELS, GPUS, SCENARIOS, CAL, B_P, B_LABEL, makeKVTiers, ' +
    'weightFootprint, render, renderDeploy, renderTables, renderLatency, renderHbm, renderModelHint, ' +
    'renderKV, renderAlerts, renderMethod, computeAuto, renderGPU, ' +
    'evalCacheCoverage, evalCacheForCandidate, buildCacheTiers, convergeCacheHit, activeKvBytesPerInst, ' +
    'solvePlainShape, kvReadersOf, ' +
    'decodeConcurrencyFactor, prefillConcurrencyFactor, ttftQueueMs, syncModelWeight, syncModelKv, setObjective, syncScenario, syncLoadInputs, handleLoadInput, setTTFTManual, buildCacheTiers, fastestWriteLayer, kvHitFraction, kvNormCdf, TRACE_HIT_CURVE, recommendG4N, flushLayerCompare, shapeAttnDp, shapeAttnTp, shapeDeployErrors, pdParallelCompatible, modelConfigIssues, kvAlertSeverity, g4SizingInfo, syncDecodeTarget, defaultDecodeTarget, syncGpuNvBw, syncGpuPcieBw, syncPcieToNvBw, gpuSpecOf, rpm, gpuWeightParamsOf, ngramHostBytesOf};'
  )();

  function setInputs(overrides = {}) {
    const all = Object.assign({}, DEFAULT_INPUTS, overrides);
    if(!("pdMode" in overrides)) all.pdMode = all.pd ? 'pd' : 'split';
    for (const [id, v] of Object.entries(all)) {
      const el = document.getElementById(id);
      if (el && (id === 'pd' || id === 'g1On' || id === 'g2On' || id === 'g25On' || id === 'g4On')) el.checked = !!v;
      else if (el && (v == null || v === '')) el.value = '';
      else if (el) el.value = String(v);
    }
    return all;
  }

  // 每次取一份干净的默认配置并施加覆盖；slaPct 由 render() 注入，这里手动带上
  function cfg(overrides = {}) {
    const { slaPct, ...rest } = Object.assign({}, DEFAULT_INPUTS, overrides);
    if(!("pdMode" in overrides)) rest.pdMode = rest.pd ? 'pd' : 'split';
    // 兼容旧测试的 kvOn/forceRecompute 参数：转换为 G1 HBM 缓存勾选状态
    if('kvOn' in rest){
      rest.g1On = !!rest.kvOn;
      delete rest.kvOn;
    }
    if('forceRecompute' in rest){
      rest.g1On = !rest.forceRecompute;
      delete rest.forceRecompute;
    }
    for (const k of Object.keys(rest)) {
      const el = document.getElementById(k);
      if (!el) continue;
      if (k === 'pd' || k === 'g1On' || k === 'g2On' || k === 'g25On' || k === 'g4On') el.checked = !!rest[k];
      else if (rest[k] == null || rest[k] === '') el.value = '';
      else el.value = String(rest[k]);
    }
    const c = api.readCfg();
    c.slaPct = String(slaPct);
    return c;
  }

  function compute(overrides = {}) {
    const c = cfg(overrides);
    return c.pdMode === 'auto' ? api.computeAuto(c) : api.compute(c);
  }

  return { api, cfg, compute, setInputs, document };
}

module.exports = { loadCalculator, DEFAULT_INPUTS };
