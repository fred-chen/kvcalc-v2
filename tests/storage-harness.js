/* 从 storage.html 抽出内联脚本，用最小 DOM 桩加载 storage-only 计算器。 */
const fs = require('node:fs');
const path = require('node:path');

const DEFAULT_INPUTS = {
  model: 'glm53', wq: 'fp8', kq: 'fp8', scenario: 'coding',
  histLen: 123840, newLen: 5160, outLen: 200, freshSessionPct: 5,
  reqRate: 100, reqUnit: 'hour',
  hitInterval: 2, hitIntervalUnit: 'hour', g25On: true, g25SharePct: 20, totalBwReq: 0,
  g25CapTB: 6, g25Bw: 1536, g4CapTB: 384, g4Bw: 240, dwpd: 1, lifeYr: 5
};

function makeElement(id) {
  const listeners = {};
  return {
    id,
    value: '',
    checked: false,
    disabled: false,
    textContent: '',
    innerHTML: '',
    hidden: false,
    _listeners: listeners,
    tagName: 'INPUT',
    addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
    querySelectorAll() { return []; },
    querySelector() { return null; },
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } }
  };
}

function loadStorageCalculator(htmlPath = path.join(__dirname, '..', 'storage.html')) {
  const html = fs.readFileSync(htmlPath, 'utf8');
  const m = /<script>([\s\S]*?)<\/script>/.exec(html);
  if (!m) throw new Error('storage.html 中找不到 <script> 块');
  const els = new Map();
  const document = {
    getElementById(id) {
      if (!els.has(id)) els.set(id, makeElement(id));
      return els.get(id);
    },
    addEventListener() {},
    querySelectorAll() { return []; },
    querySelector() { return null; }
  };
  globalThis.document = document;
  // 测试环境没有 window，脚本不会自动 init；由测试显式设置 DOM 输入后调用 readCfg/computeStorage
  const api = new Function(
    m[1] +
    '\n;return {computeStorage, readCfg, kvProfile, MODELS, SCENARIOS, B_P, B_LABEL, ' +
    'bytes, fmt, fmtBw, renderResults, runRecommendation};'
  )();

  function setInputs(overrides = {}) {
    const all = Object.assign({}, DEFAULT_INPUTS, overrides);
    for (const [id, v] of Object.entries(all)) {
      const el = document.getElementById(id);
      if (!el) continue;
      if (id === 'g25On') {
        el.checked = (v === true || v === 'true' || v === 1 || v === '1');
      } else {
        el.value = String(v);
      }
    }
    return all;
  }

  function cfg(overrides = {}) {
    setInputs(overrides);
    return api.readCfg();
  }

  function compute(overrides = {}) {
    return api.computeStorage(cfg(overrides));
  }

  return { api, cfg, compute, setInputs, document };
}

module.exports = { loadStorageCalculator, DEFAULT_INPUTS };
