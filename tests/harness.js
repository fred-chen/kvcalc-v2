/* 从 index.html 抽出内联脚本，用最小 DOM 桩加载，供单元测试与参数扫描复用。 */
const fs = require('node:fs');
const path = require('node:path');

const DEFAULT_INPUTS = {
  gpu: 'b200', gpuPerNode: 8, nodes: 128, nodesPerDomain: 32, rdmaBW: 320, nvBW: 1800, pcieBW: 120, ddrBW: 960,
  memUtil: 90, model: 'glm53', wq: 'fp8', kq: 'fp8', scenario: 'coding',
  histLen: 47600, newLen: 8400, outLen: 700, ttftTarget: 2240, tpsTarget: 80,
  busyFrom: 10, busyTo: 17, busyLoad: 100, idleLoad: 30,
  workWindow: 'hour',
  pd: false, pdMode: 'split', forceRecompute: false, g2On: false, g25On: false, g4On: false, concView: '',
  g2GB: 512, g25GB: 1024, g4CapTB: 384, g4Bw: 240, g4N: 10, nodeStoreBw: 80,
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
    'weightFootprint, render, renderDeploy, renderTables, renderLatency, renderHbm, ' +
    'renderKV, renderAlerts, renderCompare, renderMethod, computeAuto, renderGPU, ' +
    'evalCacheCoverage, evalCacheForCandidate, buildCacheTiers, convergeCacheHit, activeKvBytesPerInst, ' +
    'solvePlainShape, kvReadersOf, ' +
    'decodeConcurrencyFactor, prefillConcurrencyFactor, ttftQueueMs, syncModelWeight, syncModelKv, setObjective, syncScenario, syncLoadInputs, handleLoadInput, setTTFTManual, buildCacheTiers, fastestWriteLayer, ' +
    'UNIFIED_NREF_HOURLY, WORK_WINDOWS, workWindowInfo, evalUnifiedPoolCoverage};'
  )();

  function setInputs(overrides = {}) {
    const all = Object.assign({}, DEFAULT_INPUTS, overrides);
    if(!("pdMode" in overrides)) all.pdMode = all.pd ? 'pd' : 'split';
    for (const [id, v] of Object.entries(all)) {
      const el = document.getElementById(id);
      if (el && (id === 'pd' || id === 'forceRecompute' || id === 'g2On' || id === 'g25On' || id === 'g4On')) el.checked = !!v;
      else if (el && (v == null || v === '')) el.value = '';
      else if (el) el.value = String(v);
    }
    return all;
  }

  // 每次取一份干净的默认配置并施加覆盖；slaPct 由 render() 注入，这里手动带上
  function cfg(overrides = {}) {
    const { slaPct, ...rest } = Object.assign({}, DEFAULT_INPUTS, overrides);
    if(!("pdMode" in overrides)) rest.pdMode = rest.pd ? 'pd' : 'split';
    // 兼容旧测试的 kvOn 参数：内部 kvOn 由完全重算开关取反得到
    if('kvOn' in rest){
      rest.forceRecompute = !rest.kvOn;
      delete rest.kvOn;
    }
    for (const k of Object.keys(rest)) {
      const el = document.getElementById(k);
      if (!el) continue;
      if (k === 'pd' || k === 'kvOn' || k === 'forceRecompute' || k === 'g2On' || k === 'g25On' || k === 'g4On') el.checked = !!rest[k];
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
