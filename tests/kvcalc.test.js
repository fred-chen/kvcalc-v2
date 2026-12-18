const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { loadCalculator } = require('./harness.js');

const h = loadCalculator();
const api = h.api;

function finite(x){ return typeof x === 'number' && Number.isFinite(x); }

function checkShape(shape, m){
  assert.ok(shape.PP >= 1 && shape.TP >= 1, 'TP/PP positive');
  assert.equal(m.layers % shape.PP, 0, `PP${shape.PP} must divide ${m.layers} layers`);
  if(shape.dpa){
    assert.ok((m.total / m.active) > 2 || (m.kvh || 1) === 1, 'DPA only for MoE or MLA');
    assert.ok(shape.TP > 1, 'DPA needs TP>1');
  } else if(m.qheads){
    assert.equal(m.qheads % shape.TP, 0, `qheads ${m.qheads} % TP ${shape.TP}`);
  }
  if(shape.epDeg && shape.epDeg > 1){
    assert.ok(m.experts % shape.epDeg === 0, `experts ${m.experts} % EP ${shape.epDeg}`);
  }
}

test('readCfg: 命中率由 histLen/newLen 推导，不是固定 85%', () => {
  for(const [hist, nw] of [[47600, 8400], [40, 360], [0, 56000], [170000, 30000]]){
    const c = h.cfg({ histLen: hist, newLen: nw });
    assert.equal(c.hitRate, Math.round(hist / Math.max(1, hist + nw) * 100));
    assert.equal(c.inLen, hist + nw);
  }
  const c = h.cfg({ histLen: 40, newLen: 360 });
  assert.equal(c.hitRate, 10);
});

test('render: 只读命中率显示跟随输入', () => {
  h.cfg({ histLen: 40, newLen: 360 });
  h.document.getElementById('slaPct').value = '95';
  api.render();
  assert.equal(h.document.getElementById('hitShow').value, '10%');
});

test('模型数据经过 config/官方资料核对', () => {
  const M = api.MODELS;
  assert.equal(M.qwen38.heads, 64);
  assert.equal(M.qwen38.qheads, 64);
  assert.equal(M.qwen38.moeTopk, 10);
  assert.equal(M.qwen38.experts, 512);
  assert.equal(M.glm53.experts, 256);
  assert.equal(M.glm53.moeTopk, 8);
  assert.equal(M.glm53flash.hidden, 4096);
  assert.equal(M.glm53flash.experts, 288);
  assert.equal(M.dsv41.total, 763.205315794);
  assert.equal(M.dsv41.active, 16);
  assert.equal(M.dsv41.activePrefill, 8);
  assert.equal(M.dsv41.moeTopk, 6);
  assert.equal(M.dsv41.fixedBpe, 2);
  assert.equal(M.dsv41.experts, 384);
  assert.equal(M.qwen27b.hidden, 5120);
  assert.equal(M.qwen27b.heads, 24);
  assert.equal(M.qwen27b.qheads, 24);
  assert.equal(M.qwen27b.fixedElem, 39.22e6);
  assert.equal(M.kimi31.moeTopk, 16);
  assert.equal(M.kimi31.experts, 896);
  assert.equal(M.kimi31.attnDim, 320);
  assert.ok(Math.abs(M.glm53.total - 753.32994048) < 1e-6);
  assert.ok(Math.abs(M.glm53.active - 41.081816832) < 1e-6);
  assert.ok(M.glm53.attnParams > 13e9, 'attention includes DSA indexer');
  assert.ok(M.qwen38.attnParams > 39e9, 'attention includes GDN + GQA weights');
  for(const m of Object.values(M)){
    if(m.moeTopk) assert.ok(m.moeTopk <= m.experts, `${m.n}: topk <= experts`);
    assert.ok(m.embedParams > 0, `${m.n}: embedParams`);
    assert.ok(m.fixedBpe >= 2, `${m.n}: fixedBpe`);
  }
});

test('权重占用：DPA 按 TP 复制 attention，EP<TP 时专家权重复制', () => {
  const glm = api.MODELS.glm53;
  const fp8 = 1;
  const wBytes = glm.total * 1e9 * fp8;
  const attnW = glm.attnParams * fp8;
  const expertW = glm.expertParams * 1e9 * fp8;
  const dpaShape = { TP: 64, PP: 2, gpus: 128, dpa: true, epDeg: 64 };
  const fp = api.weightFootprint(dpaShape, wBytes, attnW, expertW);
  const expected = 64 * attnW + expertW + (wBytes - attnW - expertW);
  assert.ok(Math.abs(fp - expected) / expected < 1e-9, `DPA footprint ${fp} vs ${expected}`);
  // PP 不应再次放大 attention 复制（PP 只切层）
  const fpPP1 = api.weightFootprint({ TP: 64, PP: 1, gpus: 64, dpa: true, epDeg: 64 }, wBytes, attnW, expertW);
  assert.equal(fp, fpPP1);

  const flash = api.MODELS.glm53flash;
  const wB = flash.total * 1e9, aW = flash.attnParams, eW = flash.expertParams * 1e9;
  const noDpa = api.weightFootprint({ TP: 64, PP: 1, gpus: 64, dpa: false, epDeg: 32 }, wB, aW, eW);
  const expectedFlash = aW + eW * 2 + (wB - aW - eW);
  assert.ok(Math.abs(noDpa - expectedFlash) / expectedFlash < 1e-9);
});

test('候选形态：TP attention 要 qheads 整除；DPA 可超 qheads；PP 整除层数；EP 整除专家数', () => {
  const g = api.GPUS.b200;
  const cfg = h.cfg({ model: 'kimi31' });
  const m = api.MODELS.kimi31;
  const shapes = api.shapeCandidates(g, cfg, m.total * 1e9, 1e9, 1024);
  assert.ok(!shapes.some(s => s.TP === 64 && !s.dpa), 'Kimi qheads=96 不允许 TP64 attention');
  assert.ok(shapes.some(s => s.TP === 64 && s.dpa), 'Kimi 允许 DP64 attention');
  assert.ok(shapes.filter(s => s.dpa && s.TP === 64).every(s => s.epDeg === 64));
  for(const s of shapes){
    assert.equal(m.layers % s.PP, 0);
    if(s.epDeg > 1) assert.equal(m.experts % s.epDeg, 0);
  }

  const c38 = h.cfg({ model: 'qwen38' });
  const m38 = api.MODELS.qwen38;
  const s38 = api.shapeCandidates(g, c38, m38.total * 1e9, 1e9, 1024);
  assert.ok(!s38.some(s => s.PP === 3), 'Qwen38 92 层不能被 PP3 整除');

  const flash = h.cfg({ model: 'glm53flash' });
  const mF = api.MODELS.glm53flash;
  const sF = api.shapeCandidates(g, flash, mF.total * 1e9, 1e9, 1024);
  assert.ok(sF.filter(s => s.TP === 64).every(s => s.epDeg === 32), '288 专家在 TP64 下只能 EP32');
});

test('标定点：27B / 2×4090 / INT4 / TP2 / ctx 56000 / 命中 0', () => {
  const r = h.compute({
    gpu: 'rt4090', nvBW: 32, gpuPerNode: 2, nodes: 1, nodesPerDomain: 1,
    model: 'qwen27b', wq: 'int4', histLen: 0, newLen: 56000, outLen: 700,
    ttftTarget: 30000, tpsTarget: 80, tpForce: 2, ppForce: 1
  });
  assert.ok(!r.error, 'should be feasible');
  assert.equal(r.shape.TP, 2);
  assert.equal(r.shape.PP, 1);
  assert.ok(r.ttft.ttftMiss > 11500 && r.ttft.ttftMiss < 12600, `TTFT ${r.ttft.ttftMiss}`);
  assert.ok(r.perf.decodePerStream > 84 && r.perf.decodePerStream < 92, `decode ${r.perf.decodePerStream}`);
  assert.ok(Math.abs(r.perf.prefillTps - 4634) / 4634 < 0.03, `prefill ${r.perf.prefillTps}`);
});

test('SLA 优先：单流达标选 TP2；全部不达标时也不推荐更差的形态', () => {
  const base = {
    gpu: 'rt4090', nvBW: 32, gpuPerNode: 2, nodes: 1, nodesPerDomain: 1,
    model: 'qwen27b', wq: 'int4', histLen: 0, newLen: 56000, outLen: 700,
    ttftTarget: 30000, tpsTarget: 80
  };
  const r = h.compute(base);
  assert.ok(!r.error);
  assert.equal(r.shape.TP, 2, '应选 TP2，而不是 TP1×2');
  assert.equal(r.nopd.slaOk, true, 'B=1 时没有别的请求的 prefill 干扰，decode 88.3 达标');
  assert.equal(r.nopd.bRes, 1);

  const bad = h.compute(Object.assign({}, base, { tpsTarget: 100 }));
  assert.ok(!bad.error);
  assert.equal(bad.nopd.slaOk, false, '目标 100 tok/s 没有形状能达到');
  assert.equal(bad.shape.TP, 2, '退回时按 SLA 裕度选 TP2，而不是并发更大的 TP1×2');
});

test('HBM 在途是硬上限：b 不超过槽位，KV 只增加下层容量', () => {
  const base = {
    model: 'glm53', histLen: 850000, newLen: 150000, outLen: 700,
    ttftTarget: 40000, tpsTarget: 80, kvOn: false
  };
  const r = h.compute(base);
  assert.ok(r.nopd.bRes <= r.nopd.slots, `b=${r.nopd.bRes} slots=${r.nopd.slots}`);
  assert.equal(r.nopd.hbmEvict, false);
  assert.match(r.nopd.concBind, /HBM|SLA/);
  const rate = r.nopd.tInst / (r.cfg.inLen + r.cfg.outLen);
  const expected = rate * (r.nopd.ttftMean / 1000 + r.cfg.outLen / r.nopd.perf.decodePerStream);
  assert.ok(Math.abs(r.nopd.concPerInst - expected) < 1e-9, '单实例并发按到达率 × 平均停留时间');
  assert.ok(r.nopd.effHit <= r.cfg.hitRate / 100 + 1e-9, '有效命中不超过历史前缀占比');

  const rk = h.compute(Object.assign({}, base, { kvOn: true }));
  assert.ok(rk.nopd.bRes <= rk.nopd.slots);
  assert.equal(rk.nopd.hbmEvict, false);
  assert.ok(rk.nopd.effHit >= r.nopd.effHit, 'KV 分层不会降低有效命中');
  assert.ok(rk.kv && rk.kv.tiers.length > 0);
  assert.ok(rk.nopd.concurrency >= r.nopd.concurrency);
});

test('KV 读回带宽：单请求受并行读者/节点带宽/阵列公平份额约束', () => {
  const r = h.compute({
    model: 'glm53', histLen: 850000, newLen: 150000, outLen: 700,
    ttftTarget: 40000, tpsTarget: 80, kvOn: true
  });
  const tiers = r.kv.tiers;
  const g4 = tiers.find(t => t.k.includes('G4'));
  assert.ok(g4, '有全闪层');
  assert.ok(g4.readBw < 2400, `G4 单请求不能吃满阵列：${g4.readBw}`);
  assert.ok(g4.readBw <= g4.aggBw / r.nopd.nInst + 1e-6, '不超过每实例公平份额');
  assert.ok(g4.readBw <= g4.pathBw + 1e-6, '不超过并行读者总带宽');
});

test('SLA 口径：越严（P99）并发不高于越松（P95/P50）', () => {
  const order = ['99', '95', '75', '50', 'mean'];
  const conc = order.map(p => {
    const r = h.compute({ slaPct: p, tpForce: 32, ppForce: 2 });
    assert.ok(!r.error);
    assert.equal(r.shape.TP, 32);
    assert.equal(r.shape.PP, 2);
    return r.nopd.concurrency;
  });
  for(let i = 1; i < conc.length; i++){
    assert.ok(conc[i] >= conc[i - 1], `${order[i]} ${conc[i]} >= ${order[i - 1]} ${conc[i - 1]}`);
  }
});

test('PD 分离：由 Little\'s law 给出在途用户，P/D 形态合法', () => {
  const r = h.compute({ pd: true });
  assert.ok(r.usePD);
  const pd = r.pd;
  assert.ok(pd.best.nP > 0 && pd.best.nD > 0);
  assert.ok(pd.best.pInstances > 0 && pd.best.dInstances > 0);
  assert.ok(pd.best.gpusUsed <= 1024);
  checkShape(pd.pShape, api.MODELS.glm53);
  checkShape(pd.dShape, api.MODELS.glm53);
  for(const x of pd.pMix) checkShape(x.shape, api.MODELS.glm53);
  for(const x of pd.dMix) checkShape(x.shape, api.MODELS.glm53);
  const pCap = pd.pMix.reduce((a,x) => a + x.n * x.pReq, 0);
  const dCap = pd.dMix.reduce((a,x) => a + x.n * x.dReq, 0);
  const pNum = pd.pMix.reduce((a,x) => a + x.n * x.conc, 0);
  const dNum = pd.dMix.reduce((a,x) => a + x.n * x.conc, 0);
  assert.ok(Math.abs(pd.best.rate - Math.min(pCap, dCap)) < 1e-9);
  const expected = Math.min(pCap, dCap) * (pNum / pCap + dNum / dCap);
  assert.ok(Math.abs(pd.best.conc - expected) / expected < 1e-9);
  assert.ok(r.sla.ttftVal <= r.cfg.ttftTarget + 1e-6);
  assert.equal(r.hbm.deployedGpus, pd.best.gpusUsed);
  assert.ok(Math.abs(r.hbm.hbmTotal - r.hbm.deployedGpus * r.budget) < 1e-6);
  assert.equal(pd.best.gpusUsed, 1024, '剩余 GPU 应通过混合实例补满');
});

test('自动模式：先看 SLA，再在达标形态中取并发更大者', () => {
  // 页面默认工况：H200 / GLM-5.3 / BF16，PD 并发更高
  let r = h.compute({ gpu: 'h200', wq: 'bf16', kq: 'fp8',
                      ttftTarget: 1680, nvBW: 900, pdMode: 'auto' });
  assert.ok(!r.error);
  assert.equal(r.autoMode, true);
  assert.ok(r.usePD, 'PD 并发更高时应自动选 PD');
  assert.ok(r.pd.best.conc > r.nopd.concurrency);
  assert.equal(r.auto.pick, 'pd');

  // B200 FP8、2240ms：当前并发效率模型下，一体化略高于 PD 的并发
  r = h.compute({ gpu: 'b200', wq: 'fp8', kq: 'fp8',
                  ttftTarget: 2240, nvBW: 1800, pdMode: 'auto' });
  assert.ok(!r.error);
  assert.ok(r.auto.splitConc > r.auto.pdConc);
  assert.equal(r.auto.pick, 'split');
  assert.ok(!r.usePD);

  // 数学短提示 + H200：PD 并发更高，但 TTFT 未达 16ms，不能盲选
  r = h.compute({ gpu: 'h200', model: 'glm53', scenario: 'math',
                  nodes: 8, gpuPerNode: 8, nodesPerDomain: 32, nvBW: 900,
                  histLen: 40, newLen: 360, outLen: 4000,
                  ttftTarget: 16, tpsTarget: 80, pdMode: 'auto' });
  assert.ok(!r.error);
  assert.ok(!r.usePD, 'PD 未达 SLA 时，即使并发更高也不自动选 PD');
  assert.equal(r.auto.pick, 'split');
  assert.equal(r.auto.pdSlaOk, false);
  assert.ok(r.auto.pdConc > r.auto.splitConc);
});

test('部署形态可手动固定，自动模式不会覆盖手动选择', () => {
  const pd = h.compute({ gpu: 'b200', wq: 'fp8', kq: 'fp8',
                         ttftTarget: 2240, nvBW: 1800, pdMode: 'pd' });
  assert.ok(pd.usePD, '手动 PD 即使在非 PD 并发更高时也保留 PD');
  const split = h.compute({ gpu: 'h200', wq: 'bf16', kq: 'fp8',
                            ttftTarget: 1680, nvBW: 900, pdMode: 'split' });
  assert.ok(!split.usePD, '手动不分离即使 PD 并发更高也保留不分离');
});


test('KV A/B 与求解器一致；有效命中不超过历史占比', () => {
  const base = {
    model: 'glm53', histLen: 850000, newLen: 150000, outLen: 700,
    ttftTarget: 40000, tpsTarget: 80
  };
  const off = h.compute({ ...base, kvOn: false });
  const onHbm = h.compute({ ...base, kvOn: true, g25GB: 0, g2GB: 0, g4N: 0 });
  const on  = h.compute({ ...base, kvOn: true, g25GB: 200000, g2GB: 0, g4N: 0 });
  assert.ok(!off.error && !on.error);
  assert.ok(Math.abs(onHbm.kv.base.conc - off.nopd.concurrency) < 1e-6, '纯 HBM 基准与关闭 KV 的求解一致');
  assert.ok(Math.abs(onHbm.kv.withKV.conc - off.nopd.concurrency) < 1e-6, '无下层介质时 HBM 前缀不改变吞吐');
  assert.equal(on.kv.withKV.conc, on.nopd.concurrency);
  assert.ok(on.kv.penaltyMs < on.kv.recomputeMs, '高带宽池下读回应快于整段重算');
  assert.equal(on.kv.recomputeMs, on.cfg.histLen / on.perf.prefillStreamTpsCold * 1000);
  assert.ok(on.nopd.concurrency >= off.nopd.concurrency);
  assert.ok(on.kv.effHit <= on.kv.histShare + 1e-9);
  assert.ok(on.kv.dataStill >= on.kv.effHit - 1e-9);
  assert.ok(on.kv.tiers.length > 0);
  assert.equal(on.kv.hbmPrefixHbm, on.hbm.prefixHbm);
  assert.equal(on.kv.hbmPrefixSlots, on.hbm.prefixSlots);
});


test('吞吐口径一致：计算吞吐 = prefill 新算 + decode；模式对比用真实另一模式求解', () => {
  const r = h.compute({});
  assert.ok(!r.error);
  assert.ok(Math.abs(r.computeTok - (r.prefillTok + r.decodeTok)) < 1e-6);
  assert.ok(Math.abs(r.nopd.prefillTok + r.nopd.decodeTok - r.computeTok) < 1e-6);
  const pd = h.compute({ pd: true });
  assert.ok(!pd.error);
  assert.ok(Math.abs(pd.computeTok - (pd.prefillTok + pd.decodeTok)) < 1e-6);
  const alt = h.compute({ pd: false });
  assert.ok(Math.abs(pd.altTok - alt.computeTok) / Math.max(1, alt.computeTok) < 1e-9);
  assert.ok(Math.abs(pd.altConc - alt.nopd.concurrency) < 1e-9);
  assert.equal(pd.altSlaOk, true);
});

test('渲染：所有模式不出现 undefined / NaN', () => {
  const cases = [
    {}, { pd: true }, { kvOn: true }, { kvOn: true, pd: true },
    { pdMode: 'auto' }, { pdMode: 'auto', kvOn: true },
    { model: 'dsv41' }, { model: 'kimi31' },
    { gpu: 'rt4090', nvBW: 32, nodes: 1, gpuPerNode: 2, nodesPerDomain: 1,
      model: 'qwen27b', wq: 'int4', histLen: 0, newLen: 56000, outLen: 700, ttftTarget: 30000 },
    { gpu: 'h200', nodes: 4, model: 'glm53', histLen: 170000, newLen: 30000, ttftTarget: 8000 }
  ];
  for(const o of cases){
    h.cfg(o);
    h.document.getElementById('slaPct').value = '95';
    api.render();
    const html = h.document.getElementById('out').innerHTML;
    assert.ok(html.length > 1000);
    assert.ok(!/undefined/.test(html), `${JSON.stringify(o)}: undefined`);
    assert.ok(!/NaN/.test(html), `${JSON.stringify(o)}: NaN`);
    assert.ok(!/Infinity/.test(html), `${JSON.stringify(o)}: Infinity`);
  }
});

test('带宽显示使用 GB/s 或 TB/s，不出现 k GB/s', () => {
  assert.equal(api.fmtBw(4800), '4.8 TB/s');
  assert.equal(api.fmtBw(1800), '1.8 TB/s');
  assert.equal(api.fmtBw(900), '900 GB/s');
  api.renderGPU(api.GPUS.h200);
  const html = h.document.getElementById('gpuSpec').innerHTML;
  assert.ok(html.includes('4.8 TB/s'));
  assert.ok(!html.includes('900 GB/s'), '域内互联由输入决定，不再从 GPU 卡片读取');
  assert.ok(!html.includes('4.8k'));
  const page = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
  assert.ok(page.includes('RDMA 点到点带宽'));
  assert.ok(page.includes('GB/s / 节点'));
  assert.ok(page.includes('超节点域内节点数'));
});


test('H200 1024 GPU / GLM-5.3 BF16：DPA 权重占用与页面默认一致', () => {
  const r = h.compute({ gpu: 'h200', nodes: 128, gpuPerNode: 8, nodesPerDomain: 32,
                        nvBW: 900, wq: 'bf16' });
  assert.ok(!r.error);
  assert.equal(r.shape.TP, 16);
  assert.equal(r.shape.PP, 2);
  assert.equal(r.shape.dpa, true);
  // 16 rank 复制 attention + 专家 EP16 不复制 + 其他权重
  assert.ok(Math.abs(r.wFootprint / 1e12 - 1.89872) < 0.01, `foot ${r.wFootprint / 1e12}`);
  assert.ok(r.perGPUMem > 55e9 && r.perGPUMem < 66e9);
  assert.equal(r.nopd.nInst, 32);
});


test('推荐配置卡片：P/D 两卡或一体化一卡，展示节点数/形态/供给', () => {
  h.cfg({});
  h.document.getElementById('slaPct').value = '95';
  api.render();
  let html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('推荐配置'));
  assert.ok(html.includes('推荐实例 · 一体化'));
  assert.ok(html.includes('128 × 1'));
  assert.ok(html.includes('DP8 × EP8'));

  h.cfg({ pd: true });
  h.document.getElementById('slaPct').value = '95';
  api.render();
  html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('推荐 P 池 · 吞'));
  assert.ok(html.includes('推荐 D 池 · 吐'));
  assert.ok(html.includes('5 × 64卡'));
  assert.ok(html.includes('1 × 64卡'));
  assert.ok(html.includes('80 × 8卡'));
  assert.ok(html.includes('DP64 × EP64'));
  assert.ok(html.includes('DP32 × PP2 × EP32'));
  assert.ok(html.includes('DP4 × PP2 × EP4'));
  assert.ok(html.includes('满配'));
});

test('并发 MFU 曲线：默认留空关闭；固定每实例 B 不改变推荐形态，TTFT 不低于单流下界', () => {
  const base = {
    gpu: 'h200', nvBW: 900, gpuPerNode: 8, nodes: 1, nodesPerDomain: 1,
    model: 'glm53', wq: 'fp8', kq: 'fp8', histLen: 0, newLen: 56000,
    outLen: 700, ttftTarget: 60000, tpsTarget: 80, kvOn: false,
    tpForce: 8, ppForce: 1
  };
  const page = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
  assert.ok(page.includes('id="concView"'), '并发输入框存在');
  assert.ok(!page.includes('id="singleReq"'), '旧单请求复选框已移除');
  const c0 = h.cfg({});
  assert.equal(h.document.getElementById('concView').value, '', '输入框默认留空');
  assert.equal(c0.concOverride, null, '留空时固定并发关闭');
  assert.equal(h.cfg({ concView: 4 }).concOverride, 4);
  assert.equal(h.cfg({ concView: 0 }).concOverride, 1, '非法小数/0 夹到 1');

  // prefill aggregate MFU 从单流 η₁ 线性填充到多流平台 η∞；decode 附加争用因子单调下降。
  assert.ok(Math.abs(api.prefillConcurrencyMFU(1, true) - api.CAL.etaPrefillSingleMoE) < 1e-12);
  let lastEta = 0;
  for(const B of [1,2,4,8]){
    const eta = api.prefillConcurrencyMFU(B, true);
    assert.ok(eta > lastEta, `η(${B}) > η(previous)`);
    assert.ok(eta <= api.CAL.etaPrefillMoE + 1e-12);
    lastEta = eta;
  }
  assert.ok(Math.abs(api.prefillConcurrencyMFU(8, true) - api.CAL.etaPrefillMoE) < 0.002);
  assert.equal(api.prefillConcurrencyMFU(2, true), api.CAL.etaPrefillSingleMoE * 2, 'B=2 恰好是单流两倍');
  assert.equal(api.prefillConcurrencyMFU(16, true), api.CAL.etaPrefillMoE, '饱和后不再放大 MFU');
  assert.equal(api.prefillConcurrencyMFU(1, false), api.CAL.etaPrefillSingleDense);
  assert.equal(api.prefillConcurrencyMFU(8, false), api.CAL.etaPrefill, '稠密单流已触顶');
  assert.equal(api.decodeConcurrencyFactor(1), 1);
  let lastF = 1;
  for(const B of [2,4,8,16,32]){
    const f = api.decodeConcurrencyFactor(B);
    assert.ok(f < lastF && f > 0, `decode 争用因子(${B}) 单调下降`);
    lastF = f;
  }
  assert.ok(Math.abs(api.decodeConcurrencyFactor(8) - 0.553) < 1e-9);

  // 默认（留空）仍按并发上限与 SLA 求解；内部每个候选 B 都用同一并发曲线。
  const rec = h.compute(base);
  assert.ok(!rec.error);
  assert.equal(rec.cfg.concOverride, null);
  assert.equal(rec.shape.TP, 8);
  assert.equal(rec.shape.PP, 1);
  assert.equal(rec.shape.dpa, true, '推荐形态由常规求解决定');
  assert.ok(rec.nopd.bRes > 1 && rec.nopd.bRes <= rec.nopd.slots);
  assert.ok(rec.perf.etaPref > api.CAL.etaPrefillSingleMoE && rec.perf.etaPref <= api.CAL.etaPrefillMoE);
  assert.ok(rec.nopd.ttftMean > 5500, '默认推荐也遵守单流 TTFT 下界，不能因聚合 MFU 更快');
  assert.ok(rec.perf.decodePerStream < api.instancePerf(
    rec.g, rec.cfg, rec.tier, rec.shape, rec.kvTok, rec.actBytes, 1, rec.kvPerReq, 'plain').decodePerStream * 1.2);

  const fixed = {};
  for(const B of [1,2,4,8,16]){
    const r = h.compute(Object.assign({}, base, { concView: B }));
    fixed[B] = r;
    assert.ok(!r.error, `fixed B=${B} feasible: ${r.error || ''}`);
    assert.deepEqual(r.shape, rec.shape, '固定推荐形态/DPA 选择不变');
    assert.equal(r.nopd.nInst, rec.nopd.nInst, '实例数不变');
    assert.equal(r.nopd.bRes, B, '观察并发即输入 B');
    assert.equal(r.nopd.concPerInst, B);
    assert.equal(r.nopd.concurrency, B * r.nopd.nInst);
    assert.equal(r.nopd.concBind, '指定并发');
  }
  assert.ok(Math.abs(fixed[1].nopd.ttftMean - 5600) < 60, `5.6s 实测标定点 ${fixed[1].nopd.ttftMean}`);
  assert.equal(fixed[1].perf.etaPref, api.CAL.etaPrefillSingleMoE);
  assert.ok(Math.abs(fixed[2].nopd.ttftMean - fixed[1].nopd.ttftMean) < 1e-6);
  assert.ok(Math.abs(fixed[4].nopd.ttftMean - fixed[1].nopd.ttftMean) < 1e-6);
  assert.ok(Math.abs(fixed[8].nopd.ttftMean - fixed[1].nopd.ttftMean) < 1e-6, '填满空闲算力不降低单条延迟');
  assert.ok(fixed[16].nopd.ttftMean > fixed[8].nopd.ttftMean * 1.5, '超出填充平台后每条请求被分摊变慢');
  assert.ok(fixed[16].nopd.ttftMean < fixed[8].nopd.ttftMean * 2.2);
  assert.ok(Math.abs(fixed[2].perf.prefillTps / fixed[1].perf.prefillTps - 2) < 1e-6);
  assert.ok(Math.abs(fixed[4].perf.prefillTps / fixed[1].perf.prefillTps - 4) < 1e-6);
  assert.ok(Math.abs(fixed[8].perf.prefillTps / fixed[1].perf.prefillTps - 8) < 0.02);
  assert.ok(fixed[16].perf.prefillTps < fixed[8].perf.prefillTps * 1.01, '预填充平台封顶');

  const d1 = fixed[1].perf.decodePerStream;
  assert.ok(fixed[2].perf.decodePerStream < d1 && fixed[4].perf.decodePerStream < fixed[2].perf.decodePerStream);
  assert.ok(fixed[8].perf.decodePerStream < fixed[4].perf.decodePerStream && fixed[16].perf.decodePerStream < fixed[8].perf.decodePerStream);
  const r2 = fixed[2].perf.decodePerStream / d1, r4 = fixed[4].perf.decodePerStream / d1;
  const r8 = fixed[8].perf.decodePerStream / d1, r16 = fixed[16].perf.decodePerStream / d1;
  assert.ok(r2 > 0.83 && r2 < 0.93, `B2/B1 ${r2}`);
  assert.ok(r4 > 0.56 && r4 < 0.66, `B4/B1 ${r4}`);
  assert.ok(r8 > 0.47 && r8 < 0.59, `B8/B1 ${r8}`);
  assert.ok(r16 > 0.38 && r16 < 0.49, `B16/B1 ${r16}`);
  for(const B of [2,4,8,16]) assert.ok(fixed[B].perf.decodeAggTps > fixed[B/2].perf.decodeAggTps);
  assert.ok(fixed[16].perf.decodeAggTps < fixed[8].perf.decodeAggTps * 2, '聚合 decode 次线性增长');

  // 超过当前形态 HBM 槽位和 PD 形态都应明确报错，不能悄悄夹到别的形态。
  const tooBig = h.compute(Object.assign({}, base, { concView: 128 }));
  assert.ok(tooBig.fixedConcError);
  assert.match(tooBig.error, /固定并发/);
  const pdFixed = h.compute({ pd: true, pdMode: 'pd', concView: 4 });
  assert.match(pdFixed.error, /固定并发/);

  // 界面口径：留空是常规 SLA；填写后是固定并发观察，两者渲染均无 NaN/undefined。
  h.cfg(base);
  h.document.getElementById('slaPct').value = '95';
  api.render();
  let html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('SLA 口径'));
  assert.ok(!html.includes('固定并发观察口径'));
  assert.ok(!/undefined|NaN/.test(html));
  h.cfg(Object.assign({}, base, { concView: 4 }));
  api.render();
  html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('固定并发观察口径'));
  assert.ok(html.includes('每实例 B=4'));
  assert.ok(!/undefined|NaN/.test(html));
  h.cfg(Object.assign({}, base, { concView: 128 }));
  api.render();
  html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('固定并发观察不可用'));
  assert.ok(!/undefined|NaN/.test(html));
});


test('SSD 寿命按 DWPD × 5 年额定写入量折算（并发模型下的容量形态不再固定）', () => {
  const r = h.compute({ kvOn: true, gpu: 'h200', nodes: 128, gpuPerNode: 8,
                        nodesPerDomain: 32, nvBW: 900, wq: 'bf16' });
  assert.ok(!r.error);
  assert.equal(r.cfg.lifeYr, 5);
  const expected = 5 * r.kv.g4OnlyGB * r.cfg.dwpd / r.kv.writeGBPerDay;
  assert.ok(Math.abs(r.kv.lifeYr - expected) / expected < 1e-9, `life ${r.kv.lifeYr} vs ${expected}`);
  assert.ok(r.kv.lifeYr > 0 && r.kv.lifeYr < 10, `H200 BF16 默认工况寿命应有限且落在合理量级，实际 ${r.kv.lifeYr}`);
});


test('G2.5 RDMA 容量按每节点计，总量 = 每节点 × 节点数', () => {
  const r = h.compute({ kvOn: true, gpu: 'h200', nodes: 128, gpuPerNode: 8,
                        nodesPerDomain: 32, nvBW: 900, wq: 'bf16' });
  assert.ok(!r.error);
  const t = r.kv.tiers.find(x => x.k.includes('G2.5'));
  assert.ok(t, 'G2.5 tier exists');
  assert.equal(t.capGB, 1024 * 128);
});

test('复用间隔表：7 档边界与超过 24h 封顶', () => {
  assert.equal(api.reuseCdf('coding', 0), 0);
  assert.ok(Math.abs(api.reuseCdf('coding', 5 / 60) - 0.75) < 1e-9);
  assert.ok(Math.abs(api.reuseCdf('coding', 1) - 0.92) < 1e-9);
  assert.equal(api.reuseCdf('coding', 24), 0.99);
  assert.equal(api.reuseCdf('coding', 100), 1);
  assert.ok(Math.abs(api.reuseCdf('math', 1) - 0.70) < 1e-9);
  assert.equal(api.reuseCdf('unknown', 24), 0.99);
});

test('拓扑：TP 组限制在域内，PP 可跨域；RDMA 按每节点计', () => {
  const r = h.compute({ gpu: 'h200', wq: 'bf16', kq: 'fp8', nvBW: 900,
                        nodes: 128, gpuPerNode: 8, nodesPerDomain: 32 });
  assert.ok(!r.error);
  const cands = api.shapeCandidates(r.g, r.cfg, r.wBytes, r.kvInstance, r.gpuTotal);
  const domainGpus = r.cfg.gpuPerNode * r.cfg.nodesPerDomain;
  assert.ok(cands.length > 0);
  assert.ok(cands.every(s => s.TP <= domainGpus), 'TP 组不能跨域');
  const sh = cands.find(s => s.TP === 64 && s.PP === 13);
  assert.ok(sh, '78 层模型应支持 PP13');
  const perf = api.instancePerf(r.g, r.cfg, r.tier, sh, r.kvTok, r.actBytes, 1, r.kvInstance, 'plain');
  assert.equal(perf.tpCross, false);
  assert.equal(perf.stagesPerDomain, 4);
  assert.equal(perf.ppCrossEdges, 3, '13 级在 PP2 跨域 3 次');
  assert.ok(Math.abs(perf.rdmaNodeBW - r.cfg.rdmaBW * api.CAL.rdmaEff * 1e9) < 1e-6);
  assert.ok(Math.abs(perf.rdmaGpuBW - perf.rdmaNodeBW / r.cfg.gpuPerNode) < 1e-6);

  const cross = h.compute({ gpu: 'h200', wq: 'bf16', kq: 'fp8', nvBW: 900,
                            nodes: 128, gpuPerNode: 8, nodesPerDomain: 2, tpForce: 64 });
  assert.ok(cross.error, '强制跨域 TP 应判为不可装下');
  assert.equal(cross.shape, undefined);
  assert.ok(cross.error);
});

test('G2 私有、G2.5/G4 共享：容量按实例切分方式不同', () => {
  const r = h.compute({ gpu: 'h200', wq: 'bf16', kq: 'fp8', nvBW: 900, kvOn: true });
  const g2 = r.kv.tiers.find(t => t.k.includes('G2  host'));
  const g25 = r.kv.tiers.find(t => t.k.includes('G2.5'));
  assert.ok(g2 && g25);
  assert.ok(Math.abs(g2.capPerInst - g2.capGB / r.nopd.nInst) < 1e-6, 'G2 容量除以实例数');
  assert.ok(Math.abs(g25.capPerInst - g25.capGB) < 1e-6, 'G2.5 容量是全集群共享');
  assert.equal(g25.capGB, 1024 * r.cfg.nodes);
  assert.ok(g25.slotsCluster >= g25.slotsPerInst);
});

test('混合形态补满 GPU：默认 PD 与 H200 两种工况都占满 1024 卡', () => {
  const cases = [
    { pd: true },
    { pd: true, gpu: 'h200', wq: 'bf16', kq: 'fp8', ttftTarget: 1680, nvBW: 900 },
    { pd: true, gpu: 'h200', wq: 'bf16', kq: 'fp8', ttftTarget: 1680, nvBW: 900, kvOn: true }
  ];
  for(const c of cases){
    const r = h.compute(c);
    assert.ok(r.usePD && r.pd && r.pd.best);
    assert.equal(r.pd.best.gpusUsed, 1024, JSON.stringify(c));
    assert.equal(r.pd.best.gpusIdle, 0);
    assert.equal(r.hbm.deployedGpus, 1024);
    assert.ok(r.pd.pMix.length + r.pd.dMix.length >= 2, '至少一种池出现混合形态');
    assert.ok(r.pd.pMix.every(x => x.n > 0) && r.pd.dMix.every(x => x.n > 0));
    assert.ok(r.pd.pSlaOk && r.pd.dSlaOk);
  }
});

test('手动/自动选择 PD 时 KV 开关生效，P 缓存包含 D 输出写入', () => {
  const r = h.compute({ pdMode: 'pd', pd: true, kvOn: true });
  assert.ok(r.usePD, '显式选择 PD 时应保留 PD 形态');
  assert.ok(r.kv && r.kv.cache, 'PD 模式下必须输出 P 缓存');
  assert.ok(r.kv.tiers.length > 0);
  assert.ok(r.kv.effHit > 0.5);
  assert.ok(r.kv.hbmEffHit > 0 && r.kv.effHit > r.kv.hbmEffHit, '下层命中应高于纯 HBM');
  assert.ok(r.pd.pCache && r.pd.pCache === r.kv.cache);
  const shared = r.pd.pCache.layers.find(l => l.name.includes('G2.5') || l.name.includes('G4'));
  assert.ok(shared && shared.writeBw > 0, 'D 输出写入共享层');
  assert.equal(r.kv.mode, 'PD P 前缀缓存');
});

test('PD 模式渲染 KV 分层缓存：面板不被隐藏，且按 P 池口径展示', () => {
  h.cfg({ pd: true, kvOn: true });
  h.document.getElementById('slaPct').value = '95';
  api.render();
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('KV 分层缓存'), 'PD 模式也要显示缓存面板');
  assert.ok(html.includes('PD P 前缀缓存'));
  assert.ok(html.includes('P 前缀槽位（总）'));
  assert.ok(html.includes('D 输出写入共享层'));
  assert.ok(html.includes('P 前缀缓存命中收益'));
  assert.ok(html.includes('SSD 寿命'));
  assert.ok(!/undefined|NaN|Infinity/.test(html));
});

test('参数扫描：关键输出有限、形态合法', () => {
  const gpus = Object.keys(api.GPUS).filter(k => k !== 'custom');
  const models = Object.keys(api.MODELS);
  const loads = ['coding', 'math', 'sci', 'doc'];
  let n = 0;
  for(const gpu of gpus){
    for(const model of models){
      for(const load of loads){
        for(const pd of [false, true]){
          for(const kvOn of [false, true]){
            const o = { gpu, model, pd, kvOn, scenario: load };
            if(gpu === 'rt4090'){ o.gpuPerNode = 2; o.nodes = 1; o.nodesPerDomain = 1; o.nvBW = 32; o.wq = 'int4'; o.ttftTarget = 30000; }
            else { o.nodes = gpu === 'h200' ? 16 : 8; o.nvBW = api.GPUS[gpu].nv; }
            let r;
            assert.doesNotThrow(() => { r = h.compute(o); }, `${JSON.stringify(o)}`);
            n++;
            if(r.error){ continue; }
            checkShape(r.shape, api.MODELS[model]);
            for(const v of [r.nopd.bRes, r.nopd.slots, r.nopd.concurrency,
                            r.perf.prefillTps, r.perf.prefillTpsCold,
                            r.perf.decodePerStream, r.perf.tpsP99, r.perf.tpotP99,
                            r.sla.ttftVal, r.sla.tpsVal, r.perf.memStepUs, r.perf.stepUs]){
              assert.ok(finite(v), `${JSON.stringify(o)}: non-finite ${v}`);
            }
            assert.ok(r.nopd.bRes >= 1 && r.nopd.slots >= 1);
            assert.ok(r.perf.prefillTps > 0 && r.perf.prefillTpsCold > 0);
            assert.ok(r.perf.decodePerStream > 0);
            if(kvOn && r.kv){
              for(const t of r.kv.tiers){
                assert.ok(finite(t.readBw) && t.readBw > 0);
                assert.ok(finite(t.latMs) && t.latMs >= 0);
              }
            }
          }
        }
      }
    }
  }
  assert.ok(n > 200, `只跑了 ${n} 组`);
});
