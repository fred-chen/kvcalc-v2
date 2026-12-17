const test = require('node:test');
const assert = require('node:assert/strict');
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
  assert.equal(M.dsv41.total, 552);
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

test('允许排队：b 可超过 HBM 槽位，并发按求解结果计', () => {
  const base = {
    model: 'glm53', histLen: 850000, newLen: 150000, outLen: 700,
    ttftTarget: 40000, tpsTarget: 80, kvOn: false
  };
  const r = h.compute(base);
  assert.ok(r.nopd.bRes > r.nopd.slots, `b=${r.nopd.bRes} slots=${r.nopd.slots}`);
  assert.equal(r.nopd.concurrency, r.nopd.bRes * r.nopd.nInst);
  assert.match(r.nopd.concBind, /换出重算/);
  assert.equal(r.nopd.hbmEvict, true);

  const rk = h.compute(Object.assign({}, base, { kvOn: true }));
  assert.ok(rk.nopd.bRes > rk.nopd.slots);
  assert.equal(rk.nopd.concurrency, rk.nopd.bRes * rk.nopd.nInst);
  assert.match(rk.nopd.concBind, /读回/);
  assert.ok(rk.kv && rk.kv.tiers.length > 0);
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
  assert.ok(pd.best.nP * pd.pShape.gpus + pd.best.nD * pd.dShape.gpus <= 1024);
  checkShape(pd.pShape, api.MODELS.glm53);
  checkShape(pd.dShape, api.MODELS.glm53);
  const perReq = r.cfg.ttftTarget / 1000 + r.cfg.outLen / pd.dPerf.decodePerStream;
  const expected = pd.best.rate * perReq;
  assert.ok(Math.abs(pd.best.conc - expected) / expected < 1e-9);
  assert.ok(r.sla.ttftVal <= r.cfg.ttftTarget + 1e-6);
  assert.equal(r.hbm.deployedGpus, pd.best.gpusUsed);
  assert.ok(Math.abs(r.hbm.hbmTotal - r.hbm.deployedGpus * r.budget) < 1e-6);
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

  // B200 FP8、2240ms：不分离并发更高
  r = h.compute({ gpu: 'b200', wq: 'fp8', kq: 'fp8',
                  ttftTarget: 2240, nvBW: 1800, pdMode: 'auto' });
  assert.ok(!r.error);
  assert.ok(!r.usePD, '不分离并发更高时应自动选不分离');
  assert.ok(r.auto.splitConc > r.auto.pdConc);
  assert.equal(r.auto.pick, 'split');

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


test('KV A/B 与求解器一致；溢出重算按整段上下文计', () => {
  const base = {
    model: 'glm53', histLen: 850000, newLen: 150000, outLen: 700,
    ttftTarget: 40000, tpsTarget: 80
  };
  const off = h.compute({ ...base, kvOn: false });
  const on  = h.compute({ ...base, kvOn: true, g25GB: 200000, g2GB: 0 });
  assert.ok(!off.error && !on.error);
  assert.ok(on.kv.base.conc >= off.nopd.concurrency - 1e-9);
  assert.equal(on.kv.withKV.conc, on.nopd.concurrency);
  assert.ok(on.kv.penaltyMs < on.kv.recomputeMs, '高带宽池下读回应快于整段重算');
  assert.equal(on.kv.recomputeMs, on.cfg.inLen / on.perf.prefillTpsCold * 1000);
  assert.ok(on.nopd.concurrency >= off.nopd.concurrency);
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
  assert.ok(html.includes('900 GB/s'));
  assert.ok(!html.includes('4.8k'));
});


test('H200 1024 GPU / GLM-5.3 BF16：DPA 权重占用与页面默认一致', () => {
  const r = h.compute({ gpu: 'h200', nodes: 128, gpuPerNode: 8, nodesPerDomain: 32,
                        nvBW: 900, wq: 'bf16' });
  assert.ok(!r.error);
  assert.equal(r.shape.TP, 64);
  assert.equal(r.shape.PP, 2);
  assert.equal(r.shape.dpa, true);
  // 64 rank 复制 attention + 专家 EP64 不复制 + 其他权重
  assert.ok(Math.abs(r.wFootprint / 1e12 - 3.13362) < 0.01, `foot ${r.wFootprint / 1e12}`);
  assert.ok(r.perGPUMem > 25e9 && r.perGPUMem < 32e9);
  assert.equal(r.nopd.nInst, 8);
});


test('推荐配置卡片：P/D 两卡或一体化一卡，展示节点数/形态/供给', () => {
  h.cfg({});
  h.document.getElementById('slaPct').value = '95';
  api.render();
  let html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('推荐配置'));
  assert.ok(html.includes('推荐实例 · 一体化'));
  assert.ok(html.includes('16 × 8'));
  assert.ok(html.includes('DP32 × PP2 × EP32'));

  h.cfg({ pd: true });
  h.document.getElementById('slaPct').value = '95';
  api.render();
  html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('推荐 P 池 · 吞'));
  assert.ok(html.includes('推荐 D 池 · 吐'));
  assert.ok(html.includes('2 × 24'));
  assert.ok(html.includes('3 × 24'));
  assert.ok(html.includes('TP64 × PP3 × EP64'));
  assert.ok(html.includes('DP32 × PP6 × EP32'));
  assert.ok(html.includes('满配'));
});


test('SSD 寿命按 DWPD × 5 年额定写入量折算', () => {
  const r = h.compute({ kvOn: true, gpu: 'h200', nodes: 128, gpuPerNode: 8,
                        nodesPerDomain: 32, nvBW: 900, wq: 'bf16' });
  assert.ok(!r.error);
  assert.equal(r.cfg.lifeYr, 5);
  const expected = 5 * r.kv.g4OnlyGB * r.cfg.dwpd / r.kv.writeGBPerDay;
  assert.ok(Math.abs(r.kv.lifeYr - expected) / expected < 1e-9, `life ${r.kv.lifeYr} vs ${expected}`);
  assert.ok(r.kv.lifeYr > 1 && r.kv.lifeYr < 5, `H200 BF16 默认工况寿命应在 1~5 年，实际 ${r.kv.lifeYr}`);
});


test('G2.5 RDMA 容量按每节点计，总量 = 每节点 × 节点数', () => {
  const r = h.compute({ kvOn: true, gpu: 'h200', nodes: 128, gpuPerNode: 8,
                        nodesPerDomain: 32, nvBW: 900, wq: 'bf16' });
  assert.ok(!r.error);
  const t = r.kv.tiers.find(x => x.k.includes('G2.5'));
  assert.ok(t, 'G2.5 tier exists');
  assert.equal(t.capGB, 1024 * 128);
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
