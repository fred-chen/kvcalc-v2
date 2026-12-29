const nodeTest = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

/* 测试执行模式：
   - `node tests/kvcalc.test.js` 直接运行时自动委托 tests/run-parallel.js：按耗时估算 LPT 均衡分批，
     每批在一个独立 Node 子进程中串行执行，多批并发；子进程用 KV_TEST_ONLY=<逗号分隔序号> 只注册所属批次。
   - `node --test ...`（NODE_TEST_CONTEXT 已设置）、显式传入 --test-* 过滤参数、或 KV_TEST_JOBS=1
     时保持原来的单进程串行方式；测试序号按源码中顶层 test() 注册顺序 0 基。
*/
const testFlags = process.execArgv.concat(process.argv.slice(2))
  .some(a => a === '--test' || a.startsWith('--test-'));
if(!process.env.NODE_TEST_CONTEXT && !process.env.KV_TEST_ONLY && process.env.KV_TEST_JOBS !== '1' && !testFlags){
  require('./run-parallel.js').runParallel(__filename).then(code => { process.exitCode = code; })
    .catch(err => { console.error(err); process.exitCode = 1; });
  return;
}

const { loadCalculator } = require('./harness.js');
const h = loadCalculator();
const api = h.api;

let testSeq = 0;
const onlyRaw = process.env.KV_TEST_ONLY;
const onlySet = onlyRaw != null && onlyRaw !== ''
  ? new Set(String(onlyRaw).split(',').map(s => Number(s.trim())).filter(Number.isFinite))
  : null;
function test(name, fn){
  const idx = testSeq++;
  if(onlySet && !onlySet.has(idx)) return;
  return nodeTest(name, fn);
}

function finite(x){ return typeof x === 'number' && Number.isFinite(x); }

function checkShape(shape, m){
  assert.ok(shape.PP >= 1 && shape.TP >= 1, 'TP/PP positive');
  const errs = api.shapeDeployErrors(m, shape);
  assert.deepEqual(errs, [], `shape ${JSON.stringify(shape)} 不可部署: ${errs.join('; ')}`);
  assert.ok(shape.PP <= m.layers, `PP${shape.PP} 不超过层数 ${m.layers}`);
  const dp = api.shapeAttnDp(shape);
  assert.ok(shape.TP % dp === 0, 'attn_dp_size divides TP');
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
  assert.equal(M.dsv41.defaultKq, 'fp4');
  assert.equal(M.dsv41.nativeKvBytesPerToken, 720);
  assert.equal(M.dsv41.nativeIdxBytesPerToken, 170);
  assert.equal(M.dsv41.experts, 384);
  assert.equal(M.qwen27b.hidden, 5120);
  assert.equal(M.qwen27b.heads, 24);
  assert.equal(M.qwen27b.qheads, 24);
  assert.equal(M.qwen27b.recurrentElem, 37748736);
  assert.equal(M.qwen27b.convElem, 1474560);
  assert.equal(M.qwen27b.stateHeads, 48);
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
    if(api.hasLinearState(m)){
      assert.equal(m.convBpe, 2, `${m.n}: conv BF16`);
      assert.equal(m.recurrentBpe, 4, `${m.n}: recurrent FP32`);
      assert.ok(m.stateHeads > 0, `${m.n}: stateHeads`);
    } else assert.equal(api.fixedStateBytesOf(m), 0, `${m.n}: no linear state`);
  }
});

test('权重占用：DPA 按 attn_dp_size 复制 attention；EP<TP 时专家继续分片不复制', () => {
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
  // EP32+TP64 -> moe_tp_size=2：专家总权重跨TP守恒为expertW，不因EP<TP复制
  const expectedFlash = aW + eW + (wB - aW - eW);
  assert.ok(Math.abs(noDpa - expectedFlash) / expectedFlash < 1e-9);
});

test('候选形态：按config注意力头/GDN头/hidden/intermediate/MoE/EP/PP约束校验，支持partial attention DP与不等层PP', () => {
  const g = api.GPUS.b200;
  const cfgK = h.cfg({ model: 'kimi31' });
  const mK = api.MODELS.kimi31;
  const sK = api.shapeCandidates(g, cfgK, mK.total * 1e9, 1e9, 1024);
  assert.equal(sK.length, 0, 'Kimi-K3.1 架构未被SGLang HEAD识别，不应产生推荐候选');
  const kErr = api.shapeDeployErrors(mK, {TP:64,PP:1,gpus:64,epDeg:64,dpDeg:64,dpa:true});
  assert.ok(kErr.some(x => x.includes('无法加载') || x.includes('架构')), '应返回架构不支持原因');

  const c38 = h.cfg({ model: 'qwen38' });
  const m38 = api.MODELS.qwen38;
  const s38 = api.shapeCandidates(g, c38, m38.total * 1e9, 1e9, 1024);
  assert.ok(s38.some(s => s.PP === 3), 'SGLang允许不等层PP3，不再要求整除92层');
  assert.ok(s38.some(s => s.TP === 16 && api.shapeAttnDp(s) === 4), 'partial DP4@TP16代表');
  assert.ok(s38.some(s => s.TP === 64 && api.shapeAttnDp(s) === 64), 'full DP代表');
  assert.ok(s38.every(s => api.shapeDeployErrors(m38, s).length === 0));
  for(const s of s38){
    assert.ok(s.PP <= m38.layers, 'PP不超过层数（不要求整除）');
    if(s.epDeg > 1) assert.equal(m38.experts % s.epDeg, 0);
    assert.equal(s.TP % api.shapeAttnDp(s), 0, 'DP整除TP');
  }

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
  // TP2 的 chunk 预填充已计入 all-reduce + GDN 状态带宽；4×4090 实测 TTFT 13.08s、decode≈86.5 tok/s。
  assert.ok(r.ttft.ttftMiss > 13500 && r.ttft.ttftMiss < 15000, `TTFT ${r.ttft.ttftMiss}`);
  assert.ok(r.perf.decodePerStream > 78 && r.perf.decodePerStream < 86, `decode ${r.perf.decodePerStream}`);
  assert.ok(r.perf.prefillTps > 3700 && r.perf.prefillTps < 4100, `prefill ${r.perf.prefillTps}`);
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
  assert.ok(r.nopd.bRes >= 1 && r.nopd.bRes < 1.0527, `支持全局P95混合小数B: ${r.nopd.bRes}`);
  assert.ok(r.nopd.slaOk, '小数B仍满足SLA');

  const bad = h.compute(Object.assign({}, base, { tpsTarget: 100 }));
  assert.ok(!bad.error);
  assert.equal(bad.nopd.slaOk, false, '目标 100 tok/s 没有形状能达到');
  assert.equal(bad.shape.TP, 2, '退回时按 SLA 裕度选 TP2，而不是并发更大的 TP1×2');
  assert.equal(bad.nopd.bRes, 1, '没有达标并发时按单流观察，不能把最大槽位容量假装成推荐');
  const badRate = bad.nopd.tInst / (bad.cfg.inLen + bad.cfg.outLen);
  const badLittle = badRate * (bad.nopd.ttftMean / 1000 + bad.cfg.outLen / bad.nopd.perf.decodePerStream);
  assert.ok(Math.abs(bad.nopd.concurrency - badLittle) < 1e-9, 'SLA未达时也按平均并发(吞吐率×平均停留)口径，不再强制整数B=1');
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
  assert.ok(rk.kv && rk.kv.cache.layers.length > 0);
  assert.ok(rk.nopd.concurrency >= r.nopd.concurrency);
});

test('KV 读回带宽：单请求受并行读者/节点带宽/阵列公平份额约束', () => {
  const r = h.compute({
    model: 'glm53', histLen: 850000, newLen: 150000, outLen: 700,
    ttftTarget: 40000, tpsTarget: 80, kvOn: true, g4On: true, g4N: 10
  });
  const tiers = r.kv.tiers;
  const g4 = tiers.find(t => t.k.includes('G3.5') || t.k.includes('持久化'));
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
  // FIFO 下 P 实例的平均在途请求是 (B+1)/2；D 实例仍按稳态 B。
  const pNum = pd.pMix.reduce((a,x) => a + x.n * (x.conc + 1) / 2, 0);
  const dNum = pd.dMix.reduce((a,x) => a + x.n * x.conc, 0);
  assert.ok(Math.abs(pd.best.rate - Math.min(pCap, dCap)) < 1e-9);
  const expected = Math.min(pCap, dCap) * (pNum / pCap + dNum / dCap);
  assert.ok(Math.abs(pd.best.conc - expected) / expected < 1e-9);
  assert.ok(r.sla.ttftVal <= r.cfg.ttftTarget + 1e-6);
  assert.equal(r.hbm.deployedGpus, pd.best.gpusUsed);
  assert.ok(Math.abs(r.hbm.hbmTotal - r.hbm.deployedGpus * r.budget) < 1e-6);
  assert.ok(pd.best.gpusUsed >= 1020 && pd.best.gpusUsed <= 1024, '剩余 GPU 应通过混合实例尽量补满');
  const minDeployed = Math.min(...[...pd.pMix, ...pd.dMix].map(x => x.shape.gpus));
  assert.ok(pd.best.gpusIdle < minDeployed, '剩余卡不足以再装一个合法实例');
  assert.equal(pd.best.gpusUsed + pd.best.gpusIdle, 1024);
});

test('自动模式：SLA达标优先；PD与split都达标时优先PD，PD不达而split达时选split', () => {
  // 页面默认工况：H200 / GLM-5.3 / BF16，PD 并发更高
  let r = h.compute({ gpu: 'h200', wq: 'bf16', kq: 'fp8',
                      ttftTarget: 1680, nvBW: 900, pdMode: 'auto' });
  assert.ok(!r.error);
  assert.equal(r.autoMode, true);
  assert.ok(r.usePD, 'PD 并发更高时应自动选 PD');
  assert.ok(r.pd.best.conc > r.nopd.concurrency);
  assert.equal(r.auto.pick, 'pd');

  // B200 FP8、2240ms：随 chunk 流水与 DPA 权重占用修正，PD 的并发现在更高
  r = h.compute({ gpu: 'b200', wq: 'fp8', kq: 'fp8',
                  ttftTarget: 2240, nvBW: 1800, pdMode: 'auto' });
  assert.ok(!r.error);
  assert.ok(r.auto.pdSlaOk, '该B200配置经P最终SLA保守下调后PD达标');
  assert.equal(r.auto.pick, 'pd');
  assert.ok(r.usePD);

  // 数学短提示 + H200：PD未达TTFT SLA，但split达标 → 自动选split，不保留不达标的PD
  r = h.compute({ gpu: 'h200', model: 'glm53', scenario: 'math',
                  nodes: 8, gpuPerNode: 8, nodesPerDomain: 32, nvBW: 900,
                  histLen: 40, newLen: 360, outLen: 4000,
                  ttftTarget: 16, tpsTarget: 80, pdMode: 'auto' });
  assert.ok(!r.error);
  assert.equal(r.auto.pdFeasible, true);
  assert.equal(r.auto.pdSlaOk, false);
  assert.equal(r.auto.splitSlaOk, true);
  assert.equal(r.auto.pick, 'split', 'PD不达SLA且split达标时应选split');
  assert.ok(!r.usePD, '自动模式返回SLA达标的不分离形态');
  assert.ok(r.sla.ttftOk && r.sla.tpsOk, '推荐形态实际满足TTFT与decode SLA');
  assert.ok(r.auto.pdConc > r.auto.splitConc, '原PD并发更高但不达SLA，不采用');
});

test('部署形态可手动固定，自动模式不会覆盖手动选择', () => {
  const pd = h.compute({ gpu: 'b200', wq: 'fp8', kq: 'fp8',
                         ttftTarget: 2240, nvBW: 1800, pdMode: 'pd' });
  assert.ok(pd.usePD, '手动 PD 即使在非 PD 并发更高时也保留 PD');
  const split = h.compute({ gpu: 'h200', wq: 'bf16', kq: 'fp8',
                            ttftTarget: 1680, nvBW: 900, pdMode: 'split' });
  assert.ok(!split.usePD, '手动不分离即使 PD 并发更高也保留不分离');
});


test('KV 开关控制历史前缀命中：关闭命中0；开启按峰值窗口容量比例r与统一层分布计算实际命中', () => {
  const base = {
    model: 'glm53', histLen: 850000, newLen: 150000, outLen: 700,
    ttftTarget: 40000, tpsTarget: 80
  };
  const off = h.compute({ ...base, kvOn: false });
  const onHbm = h.compute({ ...base, kvOn: true, g25GB: 0, g2GB: 0, g4N: 0 });
  const on  = h.compute({ ...base, kvOn: true, g25On: true, g25GB: 200000, g2GB: 0, g4N: 0 });
  assert.ok(!off.error && !on.error);
  const share = off.cfg.histLen / off.cfg.inLen;
  assert.equal(off.effHit, 0, '关闭 KV 时不能假设历史前缀命中');
  assert.ok(Math.abs(on.effHit - share) < 1e-12, '开启 KV 后历史前缀全部命中');
  assert.ok(onHbm.effHit < share, '仅HBM容量远小于峰值窗口理想池，实际命中低于上限');
  assert.ok(Math.abs(onHbm.kv.cache.coverage - onHbm.kv.cache.unifiedPeakRatio) < 1e-5,
    '历史前缀覆盖率=当前总池容量/峰值窗口理想容量r（统一分布）');
  assert.ok(Math.abs(onHbm.effHit - share * onHbm.kv.cache.coverage) < 1e-9,
    '实际命中=历史前缀占比×容量比例覆盖率');
  assert.ok(onHbm.peakModel && onHbm.peakModel.CfullCluster > 0);
  assert.ok(onHbm.kv.base.conc < onHbm.kv.withKV.conc, 'A/B 基准（关闭 KV）命中0，低于开启后命中');
  const concOf = rr => rr.usePD ? rr.pd.best.conc : rr.nopd.concurrency;
  assert.ok(Math.abs(onHbm.kv.withKV.conc - concOf(onHbm)) < 1e-6, '开启后命中口径与求解一致');
  if(!on.kvFallbackConservative) assert.equal(on.kv.withKV.conc, concOf(on));
  assert.ok(on.kv.penaltyMs > 0, 'HBM 命中也有读回耗时，计入 TTFT');
  assert.equal(on.kv.recomputeMs, 0, '历史前缀全部覆盖时不需要重算');
  assert.equal(on.kv.effHit, share);
  assert.equal(on.kv.dataStill, on.kv.cache.coverage, 'dataStill 为历史前缀覆盖率');
  assert.equal(on.kv.cdf, 1, '覆盖率为 1');
  assert.ok(on.kv.hbmEffHit < share, '请求前缀KV在总池统一分布，HBM只按容量份额承担命中');
  assert.ok(onHbm.kv.recomputeMs > 0, 'HBM容量不足时必须重算未命中的历史前缀');
  assert.ok(on.kv.tiers.length > 0);
  if(!on.kvFallbackConservative){
    assert.equal(on.kv.hbmPrefixHbm, on.hbm.prefixHbm);
    assert.equal(on.kv.hbmPrefixSlots, on.hbm.prefixSlots);
  }
});


test('吞吐口径一致：总吞吐量 = prefill新算 + prefill命中复用 + decode', () => {
  const r = h.compute({});
  assert.ok(!r.error);
  assert.ok(Math.abs(r.computeTok - (r.prefillTok + r.hitTok + r.decodeTok)) < 1e-6);
  assert.ok(Math.abs(r.nopd.prefillTok + r.nopd.hitTok + r.nopd.decodeTok - r.computeTok) < 1e-6);
  assert.ok(r.computeTok > r.prefillTok + r.decodeTok, '命中复用应计入吞吐');
  const pd = h.compute({ pd: true });
  assert.ok(!pd.error);
  assert.ok(Math.abs(pd.computeTok - (pd.prefillTok + pd.hitTok + pd.decodeTok)) < 1e-6);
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
    assert.ok(html.length > 1000 || /该模型架构暂未被当前SGLang识别/.test(html));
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
  assert.ok(page.includes('SCALE-UP域内互联节点数') && !page.includes('超节点域内节点数'));
});


test('H200 1024 GPU / GLM-5.3 BF16：1小时工作集命中下推荐纯 TP32×PP1×EP32', () => {
  const r = h.compute({ gpu: 'h200', nodes: 128, gpuPerNode: 8, nodesPerDomain: 32,
                        nvBW: 900, wq: 'bf16', kvOn: true, wsHours: 1, g2On: false, g25On: false, g4On: false });
  assert.ok(!r.error);
  // 1小时工作集下HBM命中提高，纯TP32×PP1以吞吐/内存获胜。
  assert.equal(r.shape.TP, 32);
  assert.equal(r.shape.dpa, false);
  assert.equal(r.shape.epDeg, 32);
  assert.ok(Math.abs(r.wFootprint / 1e12 - 1.50666) < 0.01, `foot ${r.wFootprint / 1e12}`);
  if(r.kvFallbackConservative){
    // 缓存候选的服务率低于完全重算时采用保守性能口径，但仍保留正缓存统计。
    assert.equal(r.shape.PP, 3);
    assert.ok(r.perGPUMem > 15e9 && r.perGPUMem < 20e9);
    assert.equal(r.nopd.nInst, 10);
    assert.ok(r.effHit > 0 && r.kv.cache.coverage > 0);
  } else {
    assert.equal(r.shape.PP, 1);
    assert.ok(r.perGPUMem > 45e9 && r.perGPUMem < 55e9);
    assert.equal(r.nopd.nInst, 32);
  }
  // DPA 权重真复制的回归仍在 GLM 8×H200 测试中单独覆盖。
});


test('推荐配置卡片：一体化与PD分别展示节点数/形态/供给/并发', () => {
  h.cfg({ kvOn: true, wsHours: 1, g2On:false, g25On:false, g4On:false });
  h.document.getElementById('slaPct').value = '95';
  api.render();
  let html = h.document.getElementById('out').innerHTML;
  let r = api.computeAuto(api.readCfg());
  assert.ok(html.includes('推荐配置'));
  assert.ok(html.includes('推荐实例 · 一体化'));
  assert.ok(html.includes(api.shapeLabel(r.shape)), '一体化推荐形态');
  assert.ok(/可服务 \d+ 并发/.test(html), '展示服务并发');

  h.cfg({ pd: true, kvOn: true, wsHours: 1, g2On:false, g25On:false, g4On:false });
  h.document.getElementById('slaPct').value = '95';
  api.render();
  html = h.document.getElementById('out').innerHTML;
  r = api.computeAuto(api.readCfg());
  assert.ok(html.includes('推荐 P 池 · 吞'));
  assert.ok(html.includes('推荐 D 池 · 吐'));
  assert.ok(html.includes('满配'));
  assert.ok(html.includes(api.shapeLabel(r.pd.pShape)), 'P主形态');
  assert.ok(html.includes(api.shapeLabel(r.pd.dShape)), 'D主形态');
  for(const p of r.pd.pMix){
    assert.deepEqual(api.shapeDeployErrors(api.MODELS[r.cfg.model], p.shape), []);
  }
  for(const d of r.pd.dMix){
    assert.deepEqual(api.shapeDeployErrors(api.MODELS[r.cfg.model], d.shape), []);
  }
});

test('SSD 寿命按 DWPD × 5 年额定写入量折算（并发模型下的容量形态不再固定）', () => {
  const r = h.compute({ kvOn: true, gpu: 'h200', nodes: 128, gpuPerNode: 8,
                        nodesPerDomain: 32, nvBW: 900, wq: 'bf16' });
  assert.ok(!r.error);
  assert.equal(r.cfg.lifeYr, 5);
  // 新口径只缓存历史前缀；历史全部命中时没有未命中历史写入，SSD 不产生写入寿命消耗。
  if(r.kv.writeGBPerDay > 0){
    const expected = 5 * r.kv.g4OnlyGB * r.cfg.dwpd / r.kv.writeGBPerDay;
    assert.ok(Math.abs(r.kv.lifeYr - expected) / expected < 1e-9, `life ${r.kv.lifeYr} vs ${expected}`);
    assert.ok(r.kv.lifeYr > 0 && r.kv.lifeYr < 60, `有写入时寿命应有限，实际 ${r.kv.lifeYr}`);
  } else {
    assert.equal(r.kv.lifeYr, Infinity, '无历史未命中写入时寿命为无限');
  }
});


test('G2.5 RDMA 容量按每节点计，总量 = 每节点 × 节点数', () => {
  const r = h.compute({ kvOn: true, g25On: true, gpu: 'h200', nodes: 128, gpuPerNode: 8,
                        nodesPerDomain: 32, nvBW: 900, wq: 'bf16', wsHours: 1 });
  assert.ok(!r.error);
  const t = r.kv.tiers.find(x => x.k.includes('G2.5'));
  assert.ok(t, 'G2.5 tier exists');
  assert.equal(t.capGB, 640 * 128);
  assert.equal(r.cfg.g2GB, 384, '默认G2每节点384GB');
});

test('KV 开关：关闭时命中0且全量重算；开启按峰值容量比例命中；prefill/decode 吞吐随并发上升后有界饱和', () => {
  const shotBase = {
    gpu: 'h200', gpuPerNode: 8, nodes: 1, nodesPerDomain: 1, nvBW: 900, rdmaBW: 320,
    memUtil: 90, model: 'glm53', wq: 'fp8', kq: 'fp8', histLen: 256000, newLen: 0,
    outLen: 700, ttftTarget: 2240, tpsTarget: 80, pdMode: 'split', g2On:false, g25On:false, g4On:false
  };
  const shotOff = h.compute(Object.assign({}, shotBase, { kvOn: false }));
  assert.ok(!shotOff.error);
  assert.equal(shotOff.effHit, 0, '关闭 KV/A 不假设前缀命中');
  assert.ok(shotOff.prefillTok > 9000, '关闭 KV 后 256K 输入全部重算，不是只剩新增');
  assert.ok(shotOff.nopd.ttftMean > 20000, '关闭 KV 时 TTFT 应接近整段 prefill');
  const shot = h.compute(Object.assign({}, shotBase, { kvOn: true }));
  assert.ok(!shot.error);
  assert.equal(shot.cfg.hitRate, 100);
  assert.ok(shot.effHit > 0 && shot.effHit < 0.01,
    '单节点HBM容量远小于峰值窗口理想池，实际命中远低于85%');
  assert.ok(Math.abs(shot.kv.cache.coverage - shot.kv.cache.unifiedPeakRatio) < 1e-6,
    '历史覆盖率=当前容量/峰值窗口理想容量');
  assert.ok(shot.prefillTok > 9000, 'HBM容量不足时仍要重算绝大部分历史前缀');
  assert.ok(shotOff.perf.rho > shot.perf.rho, '关闭 KV 时 decode 的 prefill 插空按全部输入计，高于少量命中');

});

test('拓扑：TP 组限制在域内，PP 可跨域；RDMA 按每节点计', () => {
  const r = h.compute({ gpu: 'h200', wq: 'bf16', kq: 'fp8', nvBW: 900,
                        nodes: 128, gpuPerNode: 8, nodesPerDomain: 32 });
  assert.ok(!r.error);
  const cands = api.shapeCandidates(r.g, r.cfg, r.wBytes, r.kvInstance, r.gpuTotal);
  const domainGpus = r.cfg.gpuPerNode * r.cfg.nodesPerDomain;
  assert.ok(cands.length > 0);
  assert.ok(cands.every(s => s.TP <= domainGpus), 'TP 组不能跨域');
  const sh = cands.find(s => s.TP === 64 && s.PP === 16);
  assert.ok(sh, '78层模型应支持PP16代表形态');
  const perf = api.instancePerf(r.g, r.cfg, r.tier, sh, r.kvTok, r.actBytes, 1, r.kvInstance, 'plain');
  assert.equal(perf.tpCross, false);
  assert.equal(perf.stagesPerDomain, 4);
  assert.equal(perf.ppCrossEdges, 3, '16级跨域3次');
  assert.ok(Math.abs(perf.rdmaNodeBW - r.cfg.rdmaBW * api.CAL.rdmaEff * 1e9) < 1e-6);
  assert.ok(Math.abs(perf.rdmaGpuBW - perf.rdmaNodeBW / r.cfg.gpuPerNode) < 1e-6);

  const cross = h.compute({ gpu: 'h200', wq: 'bf16', kq: 'fp8', nvBW: 900,
                            nodes: 128, gpuPerNode: 8, nodesPerDomain: 2, tpForce: 64 });
  assert.ok(cross.error, '强制跨域 TP 应判为不可装下');
  assert.equal(cross.shape, undefined);
  assert.ok(cross.error);
});

test('G2 私有、G2.5/G4 共享：容量按实例切分方式不同', () => {
  const r = h.compute({ gpu: 'h200', wq: 'bf16', kq: 'fp8', nvBW: 900, kvOn: true, g2On: true, g25On: true, g4On: true });
  const g2 = r.kv.tiers.find(t => t.k.includes('G2  host'));
  const g25 = r.kv.tiers.find(t => t.k.includes('G2.5'));
  assert.ok(g2 && g25);
  assert.ok(Math.abs(g2.capPerInst - g2.capGB / r.nopd.nInst) < 1e-6, 'G2 本地容量按实例均分');
  assert.ok(Math.abs(g25.capPerInst - g25.capGB / r.nopd.nInst) < 1e-6, 'G2.5 共享池按实例公平份额参与容量覆盖，避免每实例重复使用全集群容量');
  assert.equal(g25.capGB, 640 * r.cfg.nodes);
  assert.equal(r.cfg.g2GB, 384);
  assert.ok(g25.slotsCluster >= g25.slotsPerInst);
});

test('混合形态尽量补满 GPU：默认 PD 与 H200 两种工况都接近或占满 1024 卡', () => {
  const cases = [
    { pd: true },
    { pd: true, gpu: 'h200', wq: 'bf16', kq: 'fp8', ttftTarget: 1680, nvBW: 900 },
    { pd: true, gpu: 'h200', wq: 'bf16', kq: 'fp8', ttftTarget: 1680, nvBW: 900, kvOn: true }
  ];
  for(const c of cases){
    const r = h.compute(c);
    assert.ok(r.usePD && r.pd && r.pd.best);
    assert.ok(r.pd.best.gpusUsed >= 1020 && r.pd.best.gpusUsed <= 1024, JSON.stringify(c));
    const minDeployed = Math.min(...[...r.pd.pMix, ...r.pd.dMix].map(x => x.shape.gpus));
    assert.ok(r.pd.best.gpusIdle < minDeployed, `${JSON.stringify(c)} 剩余卡不足以再装一个合法实例`);
    assert.equal(r.pd.best.gpusUsed + r.pd.best.gpusIdle, 1024);
    assert.equal(r.hbm.deployedGpus, r.pd.best.gpusUsed);
    assert.ok(r.pd.pMix.length + r.pd.dMix.length >= 2, '至少一种池出现混合形态');
    assert.ok(r.pd.pMix.every(x => x.n > 0) && r.pd.dMix.every(x => x.n > 0));
    assert.ok(r.pd.pSlaOk && r.pd.dSlaOk);
  }
});

test('手动/自动选择 PD 时 KV 开关生效，历史前缀命中不再依赖下层介质', () => {
  const r = h.compute({ pdMode: 'pd', pd: true, kvOn: true, g25On: true, g4On: true });
  assert.ok(r.usePD, '显式选择 PD 时应保留 PD 形态');
  assert.ok(r.kv && r.kv.cache, 'PD 模式下必须输出 P 缓存');
  assert.ok(r.kv.tiers.length > 0);
  const share = r.cfg.histLen / r.cfg.inLen;
  assert.ok(r.kv.effHit <= share + 1e-12, '实际命中不超过场景历史前缀上限');
  assert.ok(Math.abs(r.kv.cache.coverage - r.kv.cache.unifiedPeakRatio) < 1e-5,
    '覆盖率=当前总池/峰值理想池容量比例');
  assert.ok(Math.abs(r.kv.effHit - share * r.kv.cache.coverage) < 1e-9);
  assert.ok(r.kv.hbmEffHit < r.kv.effHit, '前缀KV在总池统一分布，HBM只按容量份额承担命中');
  assert.ok(r.kv.penaltyMs > 0, '命中层读回耗时计入 TTFT');
  assert.ok(r.pd.pCache && r.pd.pCache === r.kv.cache);
  // 添油顺序：HBM足够时下层不参与命中；只有容量不足才由G2→G2.5→G4承接。
  const shared = r.pd.pCache.layers.find(l => l.name.includes('G2.5') || l.name.includes('G4'));
  assert.ok(shared, '四层模型应保留共享层容量/带宽');
  const persistent = r.pd.pCache.layers.find(l => l.name.includes('持久化'));
  assert.ok(shared.cover > 0, '共享层按容量份额承担命中');
  assert.ok(persistent.cover > 0.3, '持久化层按容量份额承担主要命中');
  assert.equal(r.kv.mode, 'PD P 前缀缓存');
});

test('PD 模式渲染 KV 分层缓存：面板不被隐藏，且按 P 池口径展示', () => {
  h.cfg({ pd: true, kvOn: true, g4On: true });
  h.document.getElementById('slaPct').value = '95';
  api.render();
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('KV 分层缓存'), 'PD 模式也要显示容量/寿命面板');
  assert.ok(html.includes('PD P 前缀缓存'));
  assert.ok(html.includes('KV缓存池可存历史前缀请求（总）'));
  assert.ok(html.includes('现实工作集口径'));
  assert.ok(html.includes('总输入 token 命中'));
  assert.ok(html.includes('SSD 寿命'));
  assert.ok(!html.includes('P 前缀缓存命中收益'), '不再展示由缓存概率驱动的命中收益表');
  assert.ok(!/undefined|NaN|Infinity/.test(html));
});

function sweepParamScan(gpus){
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
  assert.ok(n > 0, `只跑了 ${n} 组`);
}
// 按 GPU 分组并行的参数扫描（每组仍是全模型×4场景×PD/开启与关闭缓存；分组后调度器可并行执行）
test('参数扫描：关键输出有限、形态合法（GPU 组1/4：h200、b200）', () => sweepParamScan(['h200','b200']));
test('参数扫描：关键输出有限、形态合法（GPU 组2/4：b300、h100）', () => sweepParamScan(['b300','h100']));
test('参数扫描：关键输出有限、形态合法（GPU 组3/4：a100、s2000）', () => sweepParamScan(['a100','s2000']));
test('参数扫描：关键输出有限、形态合法（GPU 组4/4：bw1100、rt4090）', () => sweepParamScan(['bw1100','rt4090']));


test('TTFT 分位：FIFO 均值介于 P50 与 P95 之间，尾部随 B 增长', () => {
  assert.equal(api.ttftQueueMs(1000, 1, 'mean'), 1000);
  assert.equal(api.ttftQueueMs(1000, 1, '95'), 1000);
  assert.equal(api.ttftQueueMs(1000, 4, 'mean'), 2500);
  assert.equal(api.ttftQueueMs(1000, 4, '50'), 2000);
  assert.equal(api.ttftQueueMs(1000, 4, '75'), 3000);
  assert.equal(api.ttftQueueMs(1000, 4, '95'), 4000);
  assert.equal(api.ttftQueueMs(1000, 4, '99'), 4000);
  assert.equal(api.ttftQueueMs(1000, 4, 'unknown'), 4000, '未知口径回落到 P95');
  assert.equal(api.ttftQueueMs(1000, 100, '95'), 95000);
  assert.equal(api.ttftQueueMs(1000, 100, '99'), 99000);
  assert.equal(api.ttftQueueMs(1000, 100, 'mean'), 50500);
  assert.ok(api.ttftQueueMs(1000, 100, '95') > api.ttftQueueMs(1000, 100, '50'));

});

test('chunk prefill TP 通信按 bandwidth 缩放；PP 并发按有限曲线提升，流水填充只加一次', () => {
  h.setInputs({ gpu: 'h200', gpuPerNode: 8, nodes: 1, nodesPerDomain: 1, nvBW: 900,
                rdmaBW: 320, memUtil: 88, model: 'glm53', wq: 'fp8', kq: 'bf16',
                histLen: 0, newLen: 8192, outLen: 4096, scenario: 'custom', pdMode: 'split' });
  const cfg = api.readCfg(), g = api.GPUS[cfg.gpu], m = api.MODELS[cfg.model];
  const tier = api.computeTier(g, cfg.wq), wb = api.B_P[cfg.wq], kb = api.B_P[cfg.kq];
  const act = m.active * 1e9 * wb, kvTok = (m.kvElem + (m.idxElem || 0)) * kb;
  const kvPerReq = Math.max(cfg.ctxLen, cfg.inLen + cfg.outLen) * kvTok;
  const shape = { TP: 8, PP: 1, gpus: 8, dpa: false, epDeg: 8 };
  const fast = api.instancePerf(g, cfg, tier, shape, kvTok, act, 1, kvPerReq, 'plain');
  const fastB8 = api.instancePerf(g, cfg, tier, shape, kvTok, act, 8, 8 * kvPerReq, 'plain');
  assert.equal(fast.prefillChunkTokens, 8192);
  assert.ok(fast.prefillTpUs > 0, '纯 TP 的 chunk all-reduce 有成本');
  assert.equal(fast.prefillTps, fast.prefillStreamTps, '聚合 prefill 不乘 B');
  assert.equal(fast.prefillTps, fastB8.prefillTps, 'B8 进入 FIFO 排队，不提高算力');
  assert.equal(fast.prefillTpUs, fastB8.prefillTpUs);
  const slowCfg = Object.assign({}, cfg, { nvBW: 450 });
  const slow = api.instancePerf(g, slowCfg, tier, shape, kvTok, act, 1, kvPerReq, 'plain');
  assert.ok(slow.prefillTpUs > fast.prefillTpUs * 1.7 && slow.prefillTpUs < fast.prefillTpUs * 2.1);
  assert.ok(slow.prefillStreamTps < fast.prefillStreamTps, 'all-reduce 变慢会直接压低 chunk 吞吐');

  const ppShape = { TP: 4, PP: 2, gpus: 8, dpa: false, epDeg: 4 };
  const ppB1 = api.instancePerf(g, cfg, tier, ppShape, kvTok, act, 1, kvPerReq, 'plain');
  const ppB4 = api.instancePerf(g, cfg, tier, ppShape, kvTok, act, 4, 4 * kvPerReq, 'plain');
  assert.equal(ppB1.etaPP, 1, '不再把稳态吞吐除 PP');
  assert.equal(ppB1.prefillTps, ppB1.prefillStreamTps);
  assert.ok(ppB4.prefillTps > ppB1.prefillTps, 'PP 的并发批处理在有限范围内提高聚合吞吐');
  assert.ok(Math.abs(ppB4.prefillTps / ppB1.prefillTps - 1.105) < 1e-9);
  assert.equal(ppB4.prefillStreamTps, ppB1.prefillStreamTps, '单流基准保持不变，并发增益单列');
  assert.ok(ppB1.prefillFillMs > 0, 'B1 首 token 要等流水线填满');
  assert.ok(Math.abs(ppB1.prefillFillMs - (ppShape.PP - 1) * ppB1.prefillStageMs) < 1e-9);
  assert.equal(ppB1.prefillFillMs, ppB4.prefillFillMs, '填充是一次性启动延迟，不随 B 翻倍');
});


test('GDN recurrent state：每请求 5 槽、TP/PP 切分、每步读写并按 B 线性增长', () => {
  h.setInputs({ gpu: 'rt4090', gpuPerNode: 4, nodes: 1, nodesPerDomain: 1, nvBW: 30,
                rdmaBW: 32, memUtil: 60, model: 'qwen27b', wq: 'int4', kq: 'fp8',
                histLen: 0, newLen: 56000, outLen: 700, scenario: 'custom', pdMode: 'split' });
  const cfg = api.readCfg(), g = api.GPUS[cfg.gpu], m = api.MODELS[cfg.model];
  const tier = api.computeTier(g, cfg.wq), wb = api.B_P[cfg.wq], kb = api.B_P[cfg.kq];
  const act = m.active * 1e9 * wb, kvTok = api.kvProfile(m, cfg.kq).kvBytesTok;
  const raw = api.fixedStateBytesOf(m), reqState = raw * api.CAL.mambaSlotsPerReq;
  assert.equal(raw, 153944064, 'conv 1,474,560×2B + recurrent 37,748,736×4B = 153,944,064B/槽');
  assert.equal(reqState, 769720320, '5×153.944MB 的每请求 GDN state');
  const kvPerReq = Math.max(cfg.ctxLen, cfg.inLen + cfg.outLen) * kvTok + reqState;

  const tp4 = { TP: 4, PP: 1, gpus: 4, dpa: false };
  const p1 = api.instancePerf(g, cfg, tier, tp4, kvTok, act, 1, kvPerReq, 'plain');
  const p4 = api.instancePerf(g, cfg, tier, tp4, kvTok, act, 4, 4 * kvPerReq, 'plain');
  assert.ok(Math.abs(p1.stateReadWriteBytes / 1e6 - 384.86016) < 0.001, 'TP4 每卡每请求 read+write = 2×769.72/4 MB');
  assert.ok(Math.abs(p4.stateReadWriteBytes / p1.stateReadWriteBytes - 4) < 1e-9, '稠密 state 按 B 线性增长');
  assert.equal(p1.stateShard, api.stateShardOf(m, tp4));
  assert.ok(Math.abs(p1.stateReadWriteBytes - 2 * reqState / p1.stateShard) < 1e-6);
  assert.ok(p1.memBytesPerGpu >= p1.weightBytesPerGpu + p1.stateReadWriteBytes, 'state 已进入显存腿');
  assert.equal(p1.decodeConcurrencyCost, 1, '稠密 TP 已按 state/KV 字节计费，不叠乘 MoE 曲线');
  assert.equal(p4.decodeConcurrencyCost, 1);
  assert.ok(p4.decodePerStream < p1.decodePerStream);
  assert.ok(p4.stall > 0 && p4.stall <= 0.9, '稠密平均 decode 扣其他请求 prefill 插空');

  const pp = { TP: 2, PP: 2, gpus: 4, dpa: false };
  const pp1 = api.instancePerf(g, cfg, tier, pp, kvTok, act, 1, kvPerReq, 'plain');
  assert.ok(Math.abs(pp1.stateReadWriteBytes / 1e6 - 307.888128) < 0.001, 'TP2×PP2：stateShard=4，PP>1 overlap关闭取4槽 → 2×4×state/4');
  assert.equal(pp1.kvShard, 4);
  const pp4 = api.instancePerf(g, cfg, tier, pp, kvTok, act, 4, 4 * kvPerReq, 'plain');
  assert.ok(Math.abs(pp4.decodeConcurrencyCost - api.decodeConcurrencyFactor(4)) < 1e-12, '稠密 PP 仍留流水线并发因子');
  const dpRep = { TP: 2, PP: 1, gpus: 2, dpa: false };
  const dp1 = api.instancePerf(g, cfg, tier, dpRep, kvTok, act, 1, kvPerReq, 'plain');
  assert.ok(Math.abs(dp1.stateReadWriteBytes / 1e6 - 769.72032) < 0.001, 'TP2 每卡 per-req state 是 TP4 的两倍');

  const r = h.compute({ gpu: 'rt4090', gpuPerNode: 4, nodes: 1, nodesPerDomain: 1, nvBW: 30,
                        rdmaBW: 32, memUtil: 60, model: 'qwen27b', wq: 'int4', kq: 'fp8',
                        histLen: 0, newLen: 56000, outLen: 700,
                        ttftTarget: 30000, tpsTarget: 80, tpForce: 4, ppForce: 1 });
  assert.ok(!r.error);
  assert.equal(r.fixedReqBytes, 769720320);
  assert.ok(Math.abs(r.fixedReqBytes / r.fixedBytes - api.CAL.mambaSlotsPerReq) < 1e-9);
  assert.ok(r.kvPerReq >= Math.max(r.cfg.ctxLen, r.cfg.inLen + r.cfg.outLen) * r.kvTok + r.fixedReqBytes - 1e-6);
});


test('GLM-5.3 / 8×H200 实测回归：纯 TP8 权重、decode、prefill 与推荐不再误选 DPA', () => {
  const base = { gpu: 'h200', gpuPerNode: 8, nodes: 1, nodesPerDomain: 1, nvBW: 900,
                 rdmaBW: 320, memUtil: 88, model: 'glm53', wq: 'fp8', kq: 'bf16',
                 histLen: 0, newLen: 8192, outLen: 4096, scenario: 'custom',
                 ttftTarget: 100000, tpsTarget: 80, pdMode: 'split' };
  h.setInputs(base);
  const cfg = api.readCfg(), g = api.GPUS[cfg.gpu], m = api.MODELS[cfg.model];
  const tier = api.computeTier(g, cfg.wq), wb = api.B_P[cfg.wq], kb = api.B_P[cfg.kq];
  const act = m.active * 1e9 * wb, kvTok = (m.kvElem + (m.idxElem || 0)) * kb;
  const kvPerReq = Math.max(cfg.ctxLen, cfg.inLen + cfg.outLen) * kvTok;
  const shape = { TP: 8, PP: 1, gpus: 8, dpa: false, epDeg: 8 };
  const measuredAgg = { 1: 170.177, 2: 295.636, 4: 394.861, 8: 661.862, 16: 1056.543 };
  for(const B of [1,2,4,8,16]){
    const p = api.instancePerf(g, cfg, tier, shape, kvTok, act, B, B * kvPerReq, 'plain');
    const rel = Math.abs(p.decodeAggTps - measuredAgg[B]) / measuredAgg[B];
    assert.ok(rel < 0.06, `B${B} decode ${p.decodeAggTps.toFixed(1)} vs 实测 ${measuredAgg[B]} (${(rel*100).toFixed(1)}%)`);
  }
  // 纯 TP8：权重只切 attention，不按 DPA 复制；DPA 的 attention 权重是 8 份。
  const dpa = Object.assign({}, shape, { dpa: true });
  const pTP = api.instancePerf(g, cfg, tier, shape, kvTok, act, 1, kvPerReq, 'plain');
  const pDPA = api.instancePerf(g, cfg, tier, dpa, kvTok, act, 1, kvPerReq, 'plain');
  assert.ok(Math.abs(pTP.weightBytesPerGpu / 1e9 - 5.14) < 0.05);
  assert.ok(pDPA.weightBytesPerGpu > pTP.weightBytesPerGpu * 2.5, 'DPA attention 复制后权重显著增加');
  assert.ok(pDPA.decodePerStream < pTP.decodePerStream * 0.85, 'DPA 不再因漏算复制权重而显得更快');
  const fp = api.weightFootprint(shape, wb * m.total * 1e9, m.attnParams * wb, m.expertParams * 1e9 * wb);
  const fd = api.weightFootprint(dpa, wb * m.total * 1e9, m.attnParams * wb, m.expertParams * 1e9 * wb);
  assert.ok(fd > fp && Math.abs((fd - fp) - 7 * m.attnParams * wb) / (7 * m.attnParams * wb) < 1e-9,
            'capacity 侧同样按 TP-1 份复制 attention');

  for(const c of [8192, 65536, 262144]){
    h.setInputs(Object.assign({}, base, { newLen: c }));
    const cc = api.readCfg(), kk = Math.max(cc.ctxLen, cc.inLen + cc.outLen) * kvTok;
    const p = api.instancePerf(g, cc, tier, shape, kvTok, act, 1, kk, 'plain');
    const measured = c === 8192 ? 11893 : (c === 65536 ? 10673 : 7887);
    const rel = Math.abs(p.prefillStreamTps - measured) / measured;
    assert.ok(rel < 0.28, `ctx ${c} prefill ${p.prefillStreamTps.toFixed(0)} vs 实测 ${measured} (${(rel*100).toFixed(1)}%)`);
  }

  // 用页面同口径（纯 TP8，FP8 权重，BF16 KV，8K 入 / 4K 出）求解：B8 而非被 DPA 抢走。
  const r = h.compute(Object.assign({}, base, { tpForce: 8, ppForce: 1 }));
  assert.ok(!r.error);
  assert.equal(r.shape.TP, 8);
  assert.equal(r.shape.PP, 1);
  assert.equal(r.shape.dpa, false, '实测纯 TP8 形态现在会被推荐');
  assert.ok(r.nopd.bRes >= 8 && r.nopd.bRes < 8.4211, `B在8与8/q之间按全局P95混合: ${r.nopd.bRes}`);
  assert.ok(r.nopd.slaOk, '小数B仍满足SLA');
  assert.ok(r.nopd.tpsQ > 80 && r.nopd.tpsQ < 83, `tpsQ ${r.nopd.tpsQ}`);
  assert.ok(r.nopd.ttftP95 > r.nopd.ttftMean, '没有把暖 TTFT 当冷 prefill 平均');
  assert.ok(r.nopd.slots >= 16 && r.nopd.slots < 32, '8K BF16 KV 槽位落在实测 c16 可行、c32 超限之间');
  // 用实测 8K 冷 prefill TTFT≈0.69s 的量级设 1s SLA，且不强制 TP/PP：自动推荐应为纯 TP8，而不是 DPA。
  const sla = h.compute(Object.assign({}, base, { ttftTarget: 1000 }));
  assert.ok(!sla.error);
  assert.equal(sla.shape.TP, 8);
  assert.equal(sla.shape.PP, 1);
  assert.equal(sla.shape.dpa, false, '1s TTFT SLA 下自动推荐纯 TP8');
  assert.equal(sla.nopd.slaOk, true);
  assert.ok(sla.nopd.ttftQ > 800 && sla.nopd.ttftQ < 900);
});


test('Qwen3.8-27B / 4×4090 有效点回归：TP4、PP2、DP2 的 c1/c4', () => {
  h.setInputs({ gpu: 'rt4090', gpuPerNode: 4, nodes: 1, nodesPerDomain: 1, nvBW: 30,
                rdmaBW: 32, memUtil: 60, model: 'qwen27b', wq: 'int4', kq: 'fp8',
                histLen: 0, newLen: 56000, outLen: 700, scenario: 'custom',
                ttftTarget: 100000, tpsTarget: 80, pdMode: 'split' });
  const cfg = api.readCfg(), g = api.GPUS[cfg.gpu], m = api.MODELS[cfg.model];
  const tier = api.computeTier(g, cfg.wq), wb = api.B_P[cfg.wq], kb = api.B_P[cfg.kq];
  const act = m.active * 1e9 * wb, kvTok = api.kvProfile(m, cfg.kq).kvBytesTok;
  const raw = api.fixedStateBytesOf(m), reqState = raw * api.CAL.mambaSlotsPerReq;
  const kvPerReq = Math.max(cfg.ctxLen, cfg.inLen + cfg.outLen) * kvTok + reqState;
  const shapeOf = s => ({ TP: s.TP, PP: s.PP, gpus: s.gpus, dpa: false });
  const predictTTFT = (p, B) => {
    const service = cfg.newLen / p.prefillTps * 1000;
    return { mean: api.ttftQueueMs(service, B, 'mean') + p.prefillFillMs,
             p95: api.ttftQueueMs(service, B, '95') + p.prefillFillMs };
  };
  // 报告：均 TTFT c1/c4，以及完成均值。c8/c16 的 TP4/PP 是 max-running=4 的波次，不验证理论 B8/B16。
  const checks = [
    // name, shape, B, measured mean TTFT秒, measured P95秒, measured 有效decode tok/s
    ['TP4', { TP: 4, PP: 1, gpus: 4 }, 1, 11.77, 11.77, 700/(17.37-11.77)],
    ['TP4', { TP: 4, PP: 1, gpus: 4 }, 4, 28.25, 46.70, 700/(43.05-28.25)],
    ['PP2', { TP: 2, PP: 2, gpus: 4 }, 1, 7.64, 7.64, 700/(18.13-7.64)],
    ['PP2', { TP: 2, PP: 2, gpus: 4 }, 4, 17.66, 26.65, 700/(42.65-17.66)],
    ['DP2/副本', { TP: 2, PP: 1, gpus: 2 }, 1, 13.08, 13.08, 700/(21.24-13.08)],
    ['DP2/副本', { TP: 2, PP: 1, gpus: 2 }, 2, 18.51, 24.32, 700/(34.24-18.51)]
  ];
  for(const [name, sh, B, ttftM, ttft95, measuredDec] of checks){
    const p = api.instancePerf(g, cfg, tier, shapeOf(sh), kvTok, act, B, B * kvPerReq, 'plain');
    const t = predictTTFT(p, B);
    const relT = Math.abs(t.mean - ttftM * 1000) / (ttftM * 1000);
    const relT95 = Math.abs(t.p95 - ttft95 * 1000) / (ttft95 * 1000);
    const relD = Math.abs(p.decodePerStream - measuredDec) / measuredDec;
    assert.ok(relT < 0.25, `${name} B${B} TTFT均值 ${(t.mean/1000).toFixed(2)}s vs ${ttftM}s`);
    assert.ok(relT95 < 0.25, `${name} B${B} P95 ${(t.p95/1000).toFixed(2)}s vs ${ttft95}s`);
    assert.ok(relD < 0.25, `${name} B${B} decode ${p.decodePerStream.toFixed(1)} vs 有效 ${measuredDec.toFixed(1)}`);
  }
  // state 带宽：TP4(PP1,5槽)=384.86MB，TP2副本=769.72MB，PP2(overlap关闭,4槽)=307.89MB。
  const mk = sh => api.instancePerf(g, cfg, tier, shapeOf(sh), kvTok, act, 1, kvPerReq, 'plain');
  assert.ok(Math.abs(mk({ TP: 4, PP: 1, gpus: 4 }).stateReadWriteBytes / 1e6 - 384.86016) < 0.001);
  assert.ok(Math.abs(mk({ TP: 2, PP: 2, gpus: 4 }).stateReadWriteBytes / 1e6 - 307.888128) < 0.001);
  assert.ok(Math.abs(mk({ TP: 2, PP: 1, gpus: 2 }).stateReadWriteBytes / 1e6 - 769.72032) < 0.001);
  const pp1 = api.instancePerf(g, cfg, tier, shapeOf({ TP: 2, PP: 2, gpus: 4 }), kvTok, act, 1, kvPerReq, 'plain');
  assert.ok(pp1.prefillFillMs > 0, 'PP2 首 token 有流水填充');
});

test('HF 仓库默认权重：精度、safetensors 张量字节与模型表一致', () => {
  // 来自 HuggingFace config.json 的 quantization_config 与 model.safetensors.index.json 的 metadata.total_size。
  // 注意 config 的 dtype=bf16 只是计算 dtype；GLM/DeepSeek 的实际权重张量是 FP8/FP4，不能据此把权重按 BF16 计。
  const expected = {
    qwen38:     { d: 'bf16', bytes: 4892365451008,  params: 2446182725504 },
    glm53:      { d: 'fp8',  bytes: 755617140416,   params: 753329940480 },
    glm53flash: { d: 'fp8',  bytes: 328326771576,   params: 321323031390 },
    dsv41:      { d: 'fp8',  bytes: 510286023000,   params: 763205315794 },
    qwen27b:    { d: 'bf16', bytes: 55562855904,    params: 27781427952 },
    kimi31:     { d: 'fp4',  bytes: 1561217377280,  params: 2780110363392 },
    qwen4:      { d: 'bf16', bytes: 113646523896,   params: 56823261843 }
  };
  for(const [key, e] of Object.entries(expected)){
    const m = api.MODELS[key];
    assert.equal(m.defaultWq, e.d, `${key} 默认权重精度`);
    assert.equal(m.total * 1e9, e.params, `${key} HF 逻辑总参数`);
    assert.equal(m.weightBytes, e.bytes, `${key} HF 原生权重张量字节`);
    assert.ok(m.nativeLabel && m.nativeLabel.length > 5, `${key} 原生格式说明`);
  }
  // GLM-5.3 的 FP8 checkpoint：总量/激活权重按 HF 原生字节，不再用 753.33B×1 或 ×2 的均匀近似。
  const glm = h.compute({ model: 'glm53', wq: 'fp8', gpu: 'h200', nvBW: 900, rdmaBW: 320, memUtil: 88,
                          kq: 'bf16', histLen: 0, newLen: 8192, outLen: 4096, ttftTarget: 100000, tpsTarget: 80 });
  assert.equal(glm.wBytes, api.MODELS.glm53.weightBytes);
  assert.equal(glm.actBytes, api.MODELS.glm53.activeBytes);
  // Kimi 默认是 MXFP4 打包专家 + BF16 非专家；按 FP4 选中时必须走原生字节，而不是 total×0.5。
  const kimi = h.compute({ model: 'kimi31', wq: 'fp4', gpu: 'h200', nvBW: 900, rdmaBW: 320, memUtil: 88,
                           ttftTarget: 1e8, tpsTarget: 1 });
  assert.equal(kimi.wBytes, api.MODELS.kimi31.weightBytes);
  assert.equal(kimi.actBytes, api.MODELS.kimi31.activeBytes);
  // 切换模型时 UI 应把权重精度恢复到该仓库默认值；用户仍可随后手动改成其它精度。
  const modelEl = h.document.getElementById('model'), wqEl = h.document.getElementById('wq');
  for(const [key, e] of Object.entries(expected)){
    modelEl.value = key; wqEl.value = 'bf16'; api.syncModelWeight();
    assert.equal(wqEl.value, e.d, `${key} UI 默认精度`);
  }
  // 非默认精度不走原生字节（例如把 FP8 仓库当成 BF16 运行时按均匀 BF16 重新估算）。
  modelEl.value = 'glm53'; wqEl.value = 'bf16'; api.syncModelWeight();
  assert.equal(wqEl.value, 'fp8');
}

);

test('kvcache.ai KV payload 对齐：Flash indexer pool、Kimi packed、DSV 原生 FP4、conv/recurrent 拆分', () => {
  // 数值来自 kvcache.ai 参考 calculate()（同精度/默认部署口径）与我方模型 metadata 对账。
  const expected = {
    qwen38:     { kq:'bf16', kvTok:94208,  kvBytes:94208,  idxBytes:0,    state:587292672, stateReq:2936463360 },
    glm53:      { kq:'fp8',  kvTok:47616,  kvBytes:44928,  idxBytes:2688, state:0,         stateReq:0 },
    glm53flash: { kq:'fp8',  kvTok:5995,   kvBytes:5632,   idxBytes:363,  state:147619840, stateReq:738099200 },
    dsv41:      { kq:'fp4',  kvTok:890,    kvBytes:720,    idxBytes:170,  state:0,         stateReq:0 },
    qwen27b:    { kq:'bf16', kvTok:65536,  kvBytes:65536,  idxBytes:0,    state:153944064, stateReq:769720320 },
    kimi31:     { kq:'fp8',  kvTok:18912,  kvBytes:15744,  idxBytes:3168, state:449372160, stateReq:2246860800 }
  };
  for(const [key,e] of Object.entries(expected)){
    const m = api.MODELS[key];
    assert.equal(m.defaultKq, e.kq, `${key} defaultKq`);
    const p = api.kvProfile(m, m.defaultKq);
    assert.equal(p.kvBytesTok, e.kvBytes, `${key} KV bytes/token`);
    assert.equal(p.idxBytesTok, e.idxBytes, `${key} indexer bytes/token`);
    assert.equal(p.kvBytesTok + p.idxBytesTok, e.kvTok, `${key} total KV bytes/token`);
    assert.equal(api.fixedStateBytesOf(m), e.state, `${key} state/slot bytes`);
    assert.equal(api.fixedStateBytesOf(m) * (api.hasLinearState(m) ? api.CAL.mambaSlotsPerReq : 1), e.stateReq, `${key} runtime state bytes`);
  }
  // Flash BF16 KV + FP8 indexer 与参考默认同为11627 B/tok；GLM BF16 基线95232。
  const flash = api.MODELS.glm53flash, glm = api.MODELS.glm53;
  assert.equal(api.kvProfile(flash, 'bf16').kvBytesTok + api.kvProfile(flash, 'bf16').idxBytesTok, 11627, 'Flash BF16 KV 11627');
  assert.equal(api.kvProfile(flash, 'fp8').idxBytesTok, 363, 'Flash indexer 11层×128/Kpool4 FP8 + 11B scale/token');
  assert.equal(api.kvProfile(glm, 'bf16').kvBytesTok + api.kvProfile(glm, 'bf16').idxBytesTok, 95232, 'GLM BF16 KV 95232');
  // Kimi packed 656 B/row ×24 + FP8 g128 indexer(3072+96)；generic FP8 是15744+3168（参考非打包 fp8=16992）。
  const kimi = api.MODELS.kimi31;
  assert.equal(api.kvProfile(kimi, 'fp8').kvBytesTok, 15744, 'Kimi packed MLA 656×24');
  assert.equal(api.kvProfile(kimi, 'fp8').idxBytesTok, 3168, 'Kimi indexer 3072+96 scale');
  // DSV 默认原生 FP4+MXFP4；SWA(128) 默认不计，fixedReqBytes 必须为0（不能再乘 mamba5）。
  const dsv = h.compute({ model: 'dsv41', wq: 'fp8', kq: 'fp4', gpu: 'h200', gpuPerNode: 8, nodes: 1,
                         nodesPerDomain: 1, nvBW: 900, rdmaBW: 320, memUtil: 90, histLen: 0, newLen: 8192,
                         outLen: 700, ttftTarget: 100000, tpsTarget: 1 });
  assert.ok(!dsv.error, dsv.error || '');
  assert.equal(dsv.kvTok, 890);
  assert.equal(dsv.kvBytesTok, 720);
  assert.equal(dsv.idxBytesTok, 170);
  assert.equal(dsv.fixedBytes, 0);
  assert.equal(dsv.fixedReqBytes, 0, 'DSV 不是线性注意力，SWA 默认关闭');
  const q = h.compute({ model: 'qwen27b', wq: 'int4', kq: 'bf16', gpu: 'rt4090', gpuPerNode: 4, nodes: 1,
                        nodesPerDomain: 1, nvBW: 30, rdmaBW: 32, memUtil: 60, histLen: 0, newLen: 56000,
                        outLen: 700, ttftTarget: 100000, tpsTarget: 80 });
  assert.ok(!q.error, q.error || '');
  assert.equal(q.fixedBytes, 153944064);
  assert.equal(q.fixedReqBytes, 769720320);
  assert.equal(q.kvTok, 65536);
});

test('stateShard 独立于 kvShard：Qwen/Flash/Kimi 按 linear value heads 切 state；slots 用联合每卡 footprint', () => {
  const cases = [
    ['qwen38',     { TP: 8, PP: 1, gpus: 8, dpa: false }, 4, 8],
    ['qwen27b',    { TP: 8, PP: 1, gpus: 8, dpa: false }, 4, 8],
    ['glm53flash', { TP: 8, PP: 1, gpus: 8, dpa: false }, 1, 8],
    ['kimi31',     { TP: 8, PP: 1, gpus: 8, dpa: false }, 1, 8]
  ];
  for(const [key, shape, kvExp, stateExp] of cases){
    const m = api.MODELS[key];
    assert.equal(api.kvShardOf(m, shape), kvExp, `${key} kvShard`);
    assert.equal(api.stateShardOf(m, shape), stateExp, `${key} stateShard`);
  }
  const m = api.MODELS.qwen38; // TP8 kvh4：KV shard=4，state heads=128 → stateShard=8
  const shape = { TP: 8, PP: 1, gpus: 8, dpa: false };
  const cfg = Object.assign(h.cfg({ model: 'qwen38', wq: 'bf16', kq: 'bf16', gpu: 'h200',
                                    gpuPerNode: 8, nodes: 1, nodesPerDomain: 1, nvBW: 900,
                                    rdmaBW: 320, memUtil: 90, histLen: 0, newLen: 8192,
                                    outLen: 700, ttftTarget: 100000, tpsTarget: 1 }),
                             {model:'qwen38',wq:'bf16',kq:'bf16'});
  const act = m.active * 1e9 * api.B_P[cfg.wq];
  const p = api.instancePerf(api.GPUS[cfg.gpu], cfg, api.computeTier(api.GPUS[cfg.gpu], cfg.wq), shape,
                             api.kvProfile(m, cfg.kq).kvBytesTok, act, 1, 0, 'plain');
  assert.ok(Math.abs(p.stateReadWriteBytes - 2 * api.fixedStateBytesOf(m) * api.CAL.mambaSlotsPerReq / 8) < 1e-6,
             'Qwen2.4T TP8 state 按 stateShard=8 分摊，非 kvShard=4');
  // 独立 stateShard 改变 slot 联合 footprint
  const slotFree = 8 * 126e9 * 0.4;
  const kvReq = 8192 * api.kvProfile(m, cfg.kq).kvBytesTok;
  const stateReq = api.fixedStateBytesOf(m) * api.CAL.mambaSlotsPerReq;
  const expect = Math.floor((slotFree / 8) / (kvReq / 4 + stateReq / 8));
  assert.equal(api.slotsForShape(m, shape, slotFree, kvReq, stateReq), expect);
  // DSV 无线性 state，stateReq=0 短路不产生 NaN；slots 只由 KV 腿决定。
  const dsv = api.MODELS.dsv41, ds = { TP: 8, PP: 1, gpus: 8, dpa: false };
  assert.equal(api.stateShardOf(dsv, ds), 1);
  const dsvKv = 8192 * api.kvProfile(dsv, 'fp4').kvBytesTok;
  const dsvSlots = api.slotsForShape(dsv, ds, slotFree, dsvKv, 0);
  assert.ok(Number.isFinite(dsvSlots) && dsvSlots > 0);
  // syncModelKv 跟随模型部署默认精度，且之后用户仍可手动覆盖。
  const modelEl = h.document.getElementById('model'), kqEl = h.document.getElementById('kq');
  for(const [key, m] of Object.entries(api.MODELS)){
    modelEl.value = key; kqEl.value = 'bf16'; api.syncModelKv();
    assert.equal(kqEl.value, m.defaultKq, `${key} UI 默认 KV`);
  }
});

test('D-only 理论天花板：全节点纯D最大 decode 活跃并发，仅诊断不影响推荐', () => {
  const base = {
    gpu: 'h200', gpuPerNode: 8, nodes: 1, nodesPerDomain: 1, nvBW: 900, rdmaBW: 320,
    memUtil: 90, model: 'glm53', wq: 'fp8', kq: 'fp8', scenario: 'coding',
    histLen: 47600, newLen: 8400, outLen: 700, ttftTarget: 2240, tpsTarget: 80,
    pdMode: 'split', kvOn: false, slaPct: '95', tpForce: 8, ppForce: 1
  };
  const r = h.compute(base);
  assert.ok(!r.error);
  const a = r.allD;
  assert.ok(a && a.valid, '纯D理论天花板可用');
  assert.ok(a.maxConc > 0 && Number.isFinite(a.maxConc));
  const sumBatch = a.mix.reduce((s,x) => s + x.n * x.batch, 0);
  const sumGpus = a.mix.reduce((s,x) => s + x.n * x.gpus, 0);
  assert.equal(sumBatch, a.maxConc, '天花板 = 混合纯D实例的 decode 活跃批之和');
  assert.equal(sumGpus, a.gpusUsed, '混合实例 GPU 数等于使用数');
  assert.ok(a.gpusUsed <= 8 && a.gpusIdle >= 0);
  assert.equal(a.usedSlots, a.maxConc);
  assert.ok(a.maxSlots >= a.usedSlots);
  assert.ok(a.residualHbm >= 0);
  assert.ok(a.bind === 'decode SLA' || a.bind === 'HBM槽位');
  assert.ok(Number.isFinite(a.maxDecodeTps) && a.maxDecodeTps > 0, 'all-D 理论最高 decode tok/s 存在');
  const thrSum = (a.throughputMix || []).reduce((s,x) => s + x.n * (x.thrBatch || x.batch) * (x.thrDecodePerStream || x.decodePerStream), 0);
  assert.ok(Math.abs(thrSum - a.maxDecodeTps) < 1e-6 * Math.max(1, a.maxDecodeTps), '吞吐最大值=吞吐纯D组合的吞吐批×单流之和');
  assert.ok((a.throughputGpusUsed || 0) <= 8);
  // 无前缀缓存、无 P 池的理论值不应受当前 kvOn 命中开关影响；推荐结果也不应因诊断值发生变化。
  const on = h.compute(Object.assign({}, base, { kvOn: true }));
  assert.ok(on.allD.valid);
  assert.equal(on.allD.maxConc, a.maxConc);
  assert.equal(on.allD.gpusUsed, a.gpusUsed);
  assert.ok(on.effHit > r.effHit + 1e-9, 'kvOn 仍只改变当前命中模型，不改变 allD 纯解码口径');

  h.cfg(base);
  api.render();
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('D-only 理论天花板'));
  assert.ok(html.includes('allD-ceil'), '理论天花板数值用醒目大卡片展示');
  assert.ok(html.includes('全部重算理论地板'));
  assert.ok(html.includes('当前场景全命中理论天花板'));
  assert.ok(html.includes('理论最高decode吞吐'), '输出区展示理论最高 decode tok/s');
  assert.ok(html.includes('不是可独立部署的方案'));
  assert.ok(!/undefined|NaN/.test(html));
});

test('推荐目标固定请求吞吐率：取消选择按钮，内部setObjective仍可对照', () => {
  const base = {
    gpu: 'h200', gpuPerNode: 4, nodes: 1, nodesPerDomain: 1, nvBW: 900, rdmaBW: 320,
    memUtil: 90, model: 'qwen27b', wq: 'bf16', kq: 'bf16', scenario: 'coding',
    histLen: 47600, newLen: 8400, outLen: 700, ttftTarget: 2240, tpsTarget: 80,
    pdMode: 'split', kvOn: true, slaPct: '95', g2On:false, g25On:false, g4On:false
  };
  try{
    api.setObjective('concurrency');
    assert.equal(h.cfg(base).objective, 'concurrency');
    const c = h.compute(base);
    assert.ok(!c.error && c.nopd.slaOk);
    api.setObjective('throughput');
    assert.equal(h.cfg(base).objective, 'throughput');
    const t = h.compute(base);
    assert.ok(!t.error && t.nopd.slaOk);
    // 现实峰值容量下HBM命中低；两目标均选 TP4×PP1，但吞吐优先真实取得更高计算吞吐。
    assert.equal(c.shape.TP, 4);
    assert.equal(c.shape.PP, 1);
    assert.equal(t.shape.TP, 4);
    assert.equal(t.shape.PP, 1);
    assert.ok(Math.abs(t.computeTok - c.computeTok) / Math.max(1,c.computeTok) < 0.02, `吞吐目标选型后总吞吐接近: ${t.computeTok} vs ${c.computeTok}`);
    assert.ok(Math.abs(t.nopd.concurrency - c.nopd.concurrency) < 0.02);
    // 输出区取消目标选择按钮，固定显示请求吞吐率目标
    h.cfg(base);
    h.document.getElementById('slaPct').value = '95';
    api.render();
    const html = h.document.getElementById('out').innerHTML;
    assert.ok(!html.includes('name="objective"'), '取消objective单选按钮');
    assert.ok(!html.includes('按并发数最高') && !html.includes('按吞吐Token数最高'), '不再显示目标选择文案');
    assert.ok(html.includes('目标：请求吞吐率最大'), '固定目标提示');
    assert.ok(html.includes('SLA 达标下请求吞吐率最大'));
    assert.ok(!/undefined|NaN/.test(html));
  } finally {
    api.setObjective('throughput');
  }
});

test('四层前缀缓存：HBM 容量不足时按比例覆盖，下层容量可增加命中，且总命中=历史占比×覆盖率', () => {
  const base = {
    gpu: 'h200', gpuPerNode: 4, nodes: 1, nodesPerDomain: 1, nvBW: 900, rdmaBW: 320,
    memUtil: 90, model: 'qwen27b', wq: 'bf16', kq: 'bf16',
    histLen: 1000000, newLen: 8400, outLen: 700, ttftTarget: 1000000, tpsTarget: 1,
    pdMode: 'split', kvOn: true, slaPct: '95'
  };
  const onlyHbm = h.compute({ ...base, g2GB: 0, g25GB: 0, g4N: 0 });
  const withLower = h.compute({ ...base, g2On: true, g25On: true, g2GB: 512, g25GB: 1024 });
  assert.ok(!onlyHbm.error && !withLower.error);
  const hs = onlyHbm.kv.histShare;
  const cov = onlyHbm.kv.cache.coverage;
  assert.ok(cov > 0 && cov < 1, `HBM 单独覆盖应为部分覆盖，实际 ${cov}`);
  assert.ok(Math.abs(onlyHbm.effHit - hs * cov) < 1e-9, '总输入命中率 = 历史占比 × 历史前缀覆盖率');
  assert.equal(onlyHbm.kv.cache.layers.length, 1, '只有 HBM 层启用');
  assert.ok(onlyHbm.kv.cache.layers[0].cover > 0);
  assert.ok(Math.abs(onlyHbm.kv.cache.readMs) < 1e-12, 'HBM前缀直接供attention使用，无读回耗时');
  assert.ok(withLower.effHit > onlyHbm.effHit, '加入 G2/G2.5 容量后命中提升');
  assert.ok(withLower.kv.cache.coverage > onlyHbm.kv.cache.coverage);
  const g2 = withLower.kv.cache.layers.find(x => x.name.includes('G2'));
  assert.ok(g2 && g2.cover > 0, 'G2 承担溢出覆盖');
});

test('前缀缓存读回慢于重算的层不计命中；写带宽不足会限制覆盖', () => {
  const cfg = { kvOn: true, histLen: 1000, inLen: 2000 };
  const slow = [{name:'SLOW', cap:1e9, readBw:1e6, writeBw:1e6}];
  const cSlow = api.evalCacheCoverage(cfg, slow, 1, 1000, 1e6, 1, 100);
  assert.equal(cSlow.coverage, 0, '慢层读回时间大于重算，不算命中');
  assert.equal(cSlow.layers[0].cover, 0);
  // 同容量、读带宽够快时应覆盖
  const fast = [{name:'FAST', cap:1e9, readBw:1e9, writeBw:1e9}];
  const cFast = api.evalCacheCoverage(cfg, fast, 1, 1000, 1e6, 1, 100);
  assert.ok(cFast.coverage > 0, '快层可命中');
  // 写带宽约束：覆盖不足时 miss 要写入；带宽太慢会压低覆盖并标记写带宽不足
  const writeSlow = [{name:'WRITELOW', cap:3e8, readBw:1e8, writeBw:1e8}];
  const cWrite = api.evalCacheCoverage(cfg, writeSlow, 1, 1000, 1e6, 10, 1e9);
  assert.ok(cWrite.writeBwShort === true || cWrite.coverage === 0, '写带宽不足应受限/标记');
});

test('PCIe/DDR 拓扑输入参与 G2 有效带宽；G2.5/持久化受节点链路限制', () => {
  const base = { gpu:'h200', gpuPerNode:8, nodes:1, nodesPerDomain:1, nvBW:900, rdmaBW:320,
                 memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
                 histLen:47600, newLen:8400, outLen:700, ttftTarget:2240, tpsTarget:80,
                 pdMode:'split', kvOn:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024, g4N:10 };
  const rBase = h.compute({ ...base, pcieBW:120, ddrBW:960 });
  const rDdr = h.compute({ ...base, pcieBW:120, ddrBW:100 });
  const rPcie = h.compute({ ...base, pcieBW:10, ddrBW:960 });
  const bw = (r, key) => (r.kv.cache.layers.find(x => x.name.includes(key)) || {}).readBw || 0;
  assert.ok(bw(rDdr,'G2') < bw(rBase,'G2'), '降低 DDR 带宽应降低 G2 有效读带宽');
  assert.ok(bw(rPcie,'G2') < bw(rBase,'G2'), '降低 PCIe 带宽应降低 G2 有效读带宽');
  for(const r of [rBase, rDdr, rPcie]){
    const g25 = r.kv.cache.layers.find(x => x.name.includes('G2.5'));
    const g4 = r.kv.cache.layers.find(x => x.name.includes('G3.5') || x.name.includes('G4'));
    assert.ok(g25 && g4, 'G2.5 与持久化层存在');
    assert.ok(Number.isFinite(g25.readBw) && Number.isFinite(g4.readBw));
  }
});

test('KV 层独立开关与叠加收益对比：默认仅 HBM，按 HBM→G2→G2.5→持久化顺序累计', () => {
  const base = {
    gpu:'h200', gpuPerNode:8, nodes:1, nodesPerDomain:1, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'coding', histLen:47600, newLen:8400, outLen:700,
    ttftTarget:2240, tpsTarget:80, pdMode:'split', kvOn:true, slaPct:'95', g2On:false, g25On:false, g4On:false
  };
  const hbmOnly = h.compute({ ...base });
  assert.ok(!hbmOnly.error);
  assert.deepEqual(hbmOnly.kv.cache.layers.map(x => x.name), ['HBM'], '默认只启用 HBM 层');
  assert.ok(hbmOnly.kv.tiers.length === 0, '默认未启用下层');
  const withG2 = h.compute({ ...base, g2On: true, g2GB: 512 });
  assert.ok(withG2.kv.cache.layers.some(x => x.name.includes('G2')));
  assert.ok(withG2.kv.cache.layers.length >= 2, '打开 G2 后进入四层叠加模型');

  // 只开 HBM + G2 + 持久化（G2.5 关闭）：对比必须跳过 G2.5。
  h.cfg({ ...base, g2On:true, g4On:true, g25On:false, g2GB:512, g4N:10 });
  h.document.getElementById('slaPct').value = '95';
  api.render();
  api.flushLayerCompare();
  let html = h.document.getElementById('out').innerHTML;
  let i = html.indexOf('分层叠加收益对比');
  let seg = html.slice(i, i + 5000);
  assert.ok(seg.includes('重算') && seg.includes('仅HBM'));
  assert.ok(seg.includes('HBM+G2'));
  assert.ok(seg.includes('HBM+G2+持久化'));
  assert.ok(!seg.includes('HBM+G2.5'), '未启用的 G2.5 不应出现在叠加列');
  assert.ok(!/undefined|NaN/.test(seg));

  // 四层全开：最后列 HBM+G2+G2.5+持久化。
  h.cfg({ ...base, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024, g4N:10 });
  h.document.getElementById('slaPct').value = '95';
  api.render();
  api.flushLayerCompare();
  html = h.document.getElementById('out').innerHTML;
  i = html.indexOf('分层叠加收益对比');
  seg = html.slice(i, i + 5000);
  assert.ok(seg.includes('HBM+G2+G2.5+持久化'));
  assert.ok(seg.includes('历史前缀覆盖率'));
  assert.ok(seg.includes('总输入 token 命中率'));
});

test('复核修复：共享层按实例份额、HBM布局与缓存余量一致、auto对比含PD、P临时空间与混合加权', () => {
  const base = { gpu:'h200', gpuPerNode:8, nodes:1, nodesPerDomain:1, nvBW:900, rdmaBW:320,
                 pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
                 scenario:'coding', histLen:47600, newLen:8400, outLen:700,
                 ttftTarget:2240, tpsTarget:80, pdMode:'split', kvOn:true, slaPct:'95', };
  // 共享层按集群总量/实例数计算，不再每实例拿全集群容量
  const shared = h.compute({ ...base, g25On:true, g2On:true, g4On:true });
  const g25 = shared.kv.tiers.find(t => t.k.includes('G2.5'));
  assert.ok(g25);
  assert.ok(Math.abs(g25.capPerInst - g25.capGB / shared.nopd.nInst) < 1e-6, 'G2.5 每实例份额=集群容量/实例数');
  // 纯 TP8/MLA 的 HBM 布局余量应与缓存 HBM 层同一口径
  const tp8 = h.compute({ ...base, tpForce:8, ppForce:1 });
  assert.ok(tp8.nopd && tp8.nopd.nInst >= 1);
  const hbmPerInst = tp8.hbm.prefixHbm / Math.max(1, tp8.nopd.nInst);
  assert.ok(Math.abs(hbmPerInst - tp8.kv.cache.layers[0].cap) < 1e-6 * Math.max(1, hbmPerInst), 'HBM布局前缀余量与缓存层容量一致');
  // auto 模式的分层收益对比应展示 PD 推荐，而不是只给一体化
  const autoBase = { ...base, nodes:128, nodesPerDomain:32, pdMode:'auto', gpu:'b200', nvBW:1800 };
  h.cfg(autoBase);
  h.document.getElementById('slaPct').value = '95';
  api.render();
  api.flushLayerCompare();
  let html = h.document.getElementById('out').innerHTML;
  let i = html.indexOf('分层叠加收益对比');
  let seg = html.slice(i, i + 5000);
  assert.ok(seg.includes('PD P:'), 'auto 对比列应使用 computeAuto 并展示 PD 推荐');
  // 混合 P 实例输出加权缓存与最坏 TTFT
  const mix = h.compute({ pd:true, pdMode:'pd', kvOn:true, g2On:true, g25On:true, g4On:true, gpu:'h200', });
  assert.equal(mix.pd.pMix.length, 1, '满配主形态后不再主动拆实例制造混合');
  assert.equal(mix.pd.pCache.mixed, true);
  assert.ok(mix.pd.pTtftWorstQ >= mix.pd.pTtftQ - 1e-9, '混合 P 输出最坏实例 TTFT 不低于加权值');
  assert.ok(Number.isFinite(mix.pd.pTtftMean) && Number.isFinite(mix.pd.pTtftQ));
});

test('复核修复：零带宽不可用、生成KV写入持久化与SSD寿命、输入净化、TP/PP控件、P95非P99', () => {
  const base = { gpu:'h200', gpuPerNode:8, nodes:1, nodesPerDomain:1, nvBW:900, rdmaBW:320,
                 pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
                 scenario:'coding', histLen:47600, newLen:8400, outLen:700,
                 ttftTarget:2240, tpsTarget:80, pdMode:'split', kvOn:true, slaPct:'95' };
  // G4开启：每请求新增提示词+decode+未命中历史重算都按write-through写持久化主副本
  const g4Hbm = h.compute({ ...base, g4On:true });
  const g4Layer = g4Hbm.kv.cache.layers.find(x => x.name.includes('持久化'));
  assert.ok(g4Layer);
  assert.ok(g4Layer.writeBytes > 0, '持久化主副本每请求写入不为空（生成KV复制写入）');
  assert.ok(Math.abs(g4Layer.writeBytes - g4Hbm.kv.writeBytesPerReq) < 1, '持久化副本写入=新提示词+decode+未命中历史');
  assert.ok(g4Layer.writeMs > 0, '持久化写入耗时计入');
  assert.ok(g4Hbm.kv.writeGBPerDay > 0, '持久化主副本承接生成写入，SSD不是无写入');
  assert.ok(Number.isFinite(g4Hbm.kv.lifeYr));
  assert.equal(g4Hbm.kv.writeThrough, true);
  assert.ok(Math.abs(g4Hbm.kv.writeTok - (g4Hbm.cfg.newLen + g4Hbm.cfg.outLen + g4Hbm.kv.recomputeHistTok)) < 1e-6);
  const expectedDaily = g4Hbm.kv.reqRateTotal * 86400 * g4Hbm.kv.writeBytesPerReq * g4Hbm.busyIdle.weighted / 1e9;
  assert.ok(Math.abs(g4Hbm.kv.writeGBPerDay - expectedDaily) < 1e-3);
  // 零带宽必须保持 0，不做 0.1/80 默认替换
  const z = h.compute({ ...base, g4On:true, g4Bw:0, nodeStoreBw:0, g2On:true, g2GB:1 });
  const zG4 = z.kv.cache.layers.find(x => x.name.includes('持久化'));
  assert.ok(!zG4 || (zG4.readBw === 0 && zG4.writeBw === 0), '持久层 0 带宽视为不可用，不应静默变可用');
  // 输入净化：newLen=0 会被至少 1，但 inLen 必须用净化后值
  const zero = h.cfg({ histLen:0, newLen:0, outLen:700 });
  assert.equal(zero.newLen, 1);
  assert.equal(zero.inLen, zero.histLen + zero.newLen);
  assert.equal(zero.ctxLen, Math.max(256, zero.inLen));
  const neg = h.cfg({ histLen:100, newLen:-100 });
  assert.equal(neg.newLen, 1);
  assert.equal(neg.inLen, 101);
  assert.ok(neg.hitRate <= 100);
  // TP/PP 输入现在真实存在并影响求解
  const forced = h.compute({ ...base, tpForce:8, ppForce:1 });
  assert.equal(forced.shape.TP, 8);
  assert.equal(forced.shape.PP, 1);
  // P95 与 P99 不应混标（B>1 时 P95 <= P99）
  const q = h.compute({ ...base });
  assert.ok(q.nopd.ttftP95 <= q.nopd.ttftP99 + 1e-9, 'P95 不等于被标成 P95 的 P99');
});

test('第二轮复核：PD混合P共享容量按实际节点/实例守恒；加权P99与tiers/layers一致', () => {
  const base = { pd:true, pdMode:'pd', kvOn:true, g2On:true, g25On:true, g4On:true,
                 gpu:'h200', gpuPerNode:8, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
                 pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
                 scenario:'coding', histLen:47600, newLen:8400, outLen:700,
                 ttftTarget:1680, tpsTarget:80, slaPct:'95' };
  const r = h.compute(base);
  assert.ok(r.usePD && r.pd);
  assert.ok(r.pd.pMix.length > 0);
  const pGpus = r.pd.pMix.reduce((a,x) => a + x.n * x.shape.gpus, 0);
  const pNodes = Math.min(base.nodes, Math.max(1, Math.ceil(pGpus / base.gpuPerNode)));
  const g2 = r.pd.pCache.layers.find(x => x.name.includes('G2  host'));
  if(g2){
    const clusterG2GB = g2.cap * r.pd.pInstances / 1e9;
    const g2PerNode = r.cfg.g2GB;
    assert.ok(Math.abs(clusterG2GB - g2PerNode * pNodes) < 1e-6 * Math.max(1, clusterG2GB),
              `G2 集群容量应按实际 P 节点 ${pNodes} 守恒，实际 ${clusterG2GB}`);
    const tierG2 = r.kv.tiers.find(t => t.k.includes('G2  host'));
    assert.ok(tierG2);
    assert.ok(Math.abs(tierG2.capGB - clusterG2GB) < 1e-6 * Math.max(1, clusterG2GB),
              'kv.tiers 与 kv.layers 使用同一最终 P 实例容量');
  }
  assert.ok(Number.isFinite(r.pd.pTtftP99), '最终 pd 对象携带加权 P99');
  assert.ok(r.pd.pTtftP99 >= r.pd.pTtftP95 - 1e-9);
});

test('第二轮复核：写回选最高有效写带宽层；perGPUMem含stateShard；fallback原子一致', () => {
  const cfg = { kvOn:true, histLen:1000, inLen:2000 };
  const tiers = [
    {name:'HBM', cap:2e8, readBw:1e7, writeBw:1e7},
    {name:'FAST', cap:2e8, readBw:1e8, writeBw:1e9}
  ];
  const c = api.evalCacheCoverage(cfg, tiers, 1, 1000, 1e6, 0.001, 0.1);
  const slow = c.layers.find(x => x.name === 'HBM');
  const fast = c.layers.find(x => x.name === 'FAST');
  assert.ok(c.writeBytes > 0, '容量不足时存在未命中写入');
  assert.equal(slow.writeBytes || 0, 0, '较慢 HBM 不应承担写入');
  assert.ok((fast.writeBytes || 0) > 0, '最快写带宽层承担写入');
  // perGPUMem 必须包含 stateShard 的线性状态
  const q = h.compute({ gpu:'h200', gpuPerNode:4, nodes:1, nodesPerDomain:1, nvBW:900, rdmaBW:320,
                        pcieBW:120, ddrBW:960, memUtil:90, model:'qwen27b', wq:'bf16', kq:'bf16',
                        scenario:'coding', histLen:47600, newLen:8400, outLen:700,
                        ttftTarget:2240, tpsTarget:80, pdMode:'split', kvOn:false, tpForce:4, ppForce:1 });
  assert.ok(!q.error);
  const sh = q.shape;
  const kvOnly = Math.max(q.cfg.ctxLen, q.cfg.inLen + q.cfg.outLen) * q.kvTok;
  const stateReq = api.fixedStateBytesOf(q.m) * 5;
  const expected = q.wFootprint / sh.gpus + Math.ceil(q.nopd.bRes) * (kvOnly / Math.max(1, api.kvShardOf(q.m, sh))
                     + (api.hasLinearState(q.m) ? stateReq / Math.max(1, api.stateShardOf(q.m, sh)) : 0));
  assert.ok(Math.abs(q.perGPUMem - expected) < 1e-6 * Math.max(1, expected), 'perGPUMem 与分片活跃KV一致');
  // converge fallback：震荡时返回的 cache 层覆盖/readMs 与最终命中率同一轮
  const fakeCfg = { kvOn:true, histLen:100, inLen:200 };
  const evaluate = (e, cap) => {
    const raw = e > 0.2 ? 0.1 : 0.9;
    const cov = Math.min(raw, cap == null ? 1 : cap);
    return {perf:{tag:e}, cache:{histShare:0.5, coverage:cov, effHit:cov*0.5,
      layers:[{name:'X', cover:cov, readMs:cov*100, writeBytes:(1-cov)*50}],
      readMs:cov*100, writeBytes:(1-cov)*50, converged:false}};
  };
  const solved = api.convergeCacheHit(fakeCfg, 0.5, evaluate);
  assert.ok(solved.cache.oscillated === true);
  const xl = solved.cache.layers[0];
  assert.ok(Math.abs(solved.cache.coverage - xl.cover) < 1e-9, 'fallback 最终覆盖率与层覆盖一致');
  assert.ok(Math.abs(solved.cache.readMs - xl.readMs) < 1e-9, 'fallback readMs 与层覆盖一致');
  assert.ok(Math.abs(solved.cache.effHit - solved.eff) < 1e-9, 'fallback 命中率与输出一致');
});

test('第二轮复核：零 RDMA/NV 带宽不在性能路径中被恢复为默认值', () => {
  const base = { gpu:'h200', gpuPerNode:8, nodes:1, nodesPerDomain:1, nvBW:900, rdmaBW:320,
                 pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
                 scenario:'coding', histLen:47600, newLen:8400, outLen:700,
                 ttftTarget:2240, tpsTarget:80, pdMode:'split', kvOn:false };
  const shape = {TP:8, PP:2, gpus:16, dpa:false, epDeg:8};
  const r0 = h.compute({...base, rdmaBW:0});
  const r1 = h.compute({...base, rdmaBW:320});
  const p0 = api.instancePerf(r0.g, r0.cfg, r0.tier, shape, r0.kvTok, r0.actBytes, 1, r0.kvInstance, 'plain');
  const p1 = api.instancePerf(r1.g, r1.cfg, r1.tier, shape, r1.kvTok, r1.actBytes, 1, r1.kvInstance, 'plain');
  assert.ok(p0.stepUs === Infinity || p0.stepUs > p1.stepUs * 10, '零 RDMA 应使跨域通信不可用/显著变慢');
  assert.ok(Number.isFinite(p1.stepUs) || p1.stepUs === Infinity);
});

test('第三轮复核：PD混合P实际缓存反馈到pReq/perf/SLA/rate；G2每实例至少一个节点；写层writeMs', () => {
  const r = h.compute({ pd:true, pdMode:'pd', kvOn:true, gpu:'h200', gpuPerNode:8, nodes:32, nodesPerDomain:32,
                        nvBW:900, rdmaBW:320, pcieBW:120, ddrBW:960, memUtil:90, model:'glm53',
                        wq:'fp8', kq:'fp8', scenario:'custom', histLen:1048576, newLen:8400, outLen:700,
                        ttftTarget:600000, tpsTarget:80, slaPct:'95' });
  assert.ok(r.usePD && r.pd.pMix.length > 0);
  for(const x of r.pd.pMix){
    const pin = api.throughputOf(x.perf, {inShare:1, outShare:0}, x.eff);
    assert.ok(Math.abs(x.pReq - pin / r.cfg.inLen) < 1e-6, 'pReq 必须由实际 eff/perf 重算，不是陈旧值');
    const pcap = r.pd.best.pMix.reduce((a,y) => a + y.n * y.pReq, 0);
    const dcap = r.pd.best.dMix.reduce((a,y) => a + y.n * y.dReq, 0);
    assert.ok(Math.abs(r.pd.best.rate - Math.min(pcap, dcap)) < 1e-6, 'rate 应来自最终实际 P/D 供给');
  }
  // G2 每实例至少一个节点：4GPU实例放在4GPU节点上，每实例分到完整节点G2容量(512GB)
  const g2r = h.compute({ gpu:'h200', gpuPerNode:4, nodes:1, nodesPerDomain:1, nvBW:900, rdmaBW:320,
                          pcieBW:120, ddrBW:960, memUtil:90, model:'qwen27b', wq:'bf16', kq:'bf16',
                          scenario:'coding', histLen:47600, newLen:8400, outLen:700,
                          ttftTarget:2240, tpsTarget:80, pdMode:'split', kvOn:true, g2On:true,
                          g25On:false, g4On:false, tpForce:4, ppForce:1, slaPct:'95' });
  assert.ok(!g2r.error);
  const g2Layer = g2r.kv.cache.layers.find(x => x.name.includes('G2  host'));
  if(g2Layer){
    assert.ok(Math.abs(g2Layer.cap / 1e9 - g2r.cfg.g2GB) < 1e-6, '每4GPU实例独占一个4GPU节点，G2容量=节点G2');
  } else {
    assert.ok(g2r.kvFallback, 'G2候选若比HBM/完全重算差，应回退到更优基线');
  }
  // 写目的地层的 writeMs 应被赋值
  const cfg = {kvOn:true, histLen:1000, inLen:2000};
  const c = api.evalCacheCoverage(cfg, [{name:'HBM',cap:2e8,readBw:1e7,writeBw:1e7},{name:'FAST',cap:2e8,readBw:1e8,writeBw:1e9}], 1,1000,1e6,0.001,0.1);
  assert.ok((c.layers.find(x => x.name === 'FAST').writeMs || 0) > 0, '写目的层 writeMs 已赋值');
});

test('第三轮复核：fallback 的 perf hitGuess 与 cache eff 一致；固定页面同时显示均值与SLA判定', () => {
  const fakeCfg = { kvOn:true, histLen:100, inLen:200 };
  const evaluate = (e, cap) => {
    const raw = e > 0.2 ? 0.1 : 0.9;
    const cov = Math.min(raw, cap == null ? 1 : cap);
    return {perf:{tag:e}, cache:{histShare:0.5, coverage:cov, effHit:cov*0.5,
      layers:[{name:'X', cover:cov, readMs:cov*100, writeBytes:(1-cov)*50}],
      readMs:cov*100, writeBytes:(1-cov)*50, converged:false}};
  };
  const solved = api.convergeCacheHit(fakeCfg, 0.5, evaluate);
  assert.ok(solved.cache.oscillated === true);
  assert.ok(Math.abs(solved.perf.tag - solved.eff) < 1e-6, 'fallback perf 必须使用最终命中率，不能再残留更高 hitGuess');
  assert.ok(Math.abs(solved.cache.effHit - solved.eff) < 1e-9);

});

test('第四轮复核：PD混合P采用确定性保守保证态，不再随固定迭代轮数振荡', () => {
  const cfg = { pd:true, pdMode:'pd', kvOn:true, gpu:'h200', gpuPerNode:8, nodes:32, nodesPerDomain:32,
                nvBW:900, rdmaBW:320, pcieBW:120, ddrBW:960, memUtil:90, model:'glm53',
                wq:'fp8', kq:'fp8', scenario:'custom', histLen:1048576, newLen:8400, outLen:700,
                ttftTarget:600000, tpsTarget:80, slaPct:'95' };
  const r1 = h.compute(cfg), r2 = h.compute(cfg);
  assert.ok(r1.usePD && r1.pd.pMix.length > 0);
  for(const x of r1.pd.pMix){
    assert.equal(x.conservative, true, 'PD P 条目采用保守保证态');
    assert.equal(x.actualConverged, true, '自上而下 e←min(e,T(e)) 已收敛');
    const pIn = api.throughputOf(x.perf, {inShare:1, outShare:0}, x.eff);
    assert.ok(Math.abs(x.pReq - pIn / r1.cfg.inLen) < 1e-6, 'pReq 与最终 eff/perf 一致');
    assert.ok(x.cache.effHit <= x.eff + 1e-9, '最终 cache 已封顶到保证命中率');
  }
  assert.equal(r1.pd.pCache.oscillated, false);
  assert.ok(Math.abs(r1.pd.pCache.effHit - r2.pd.pCache.effHit) < 1e-9, '结果不依赖调用次数');
  assert.ok(Math.abs(r1.pd.best.rate - r2.pd.best.rate) < 1e-9, 'rate 不依赖调用次数');
});

test('KV 输入区：G1 HBM缓存复选框；默认勾选=启用HBM命中；不勾选=完全重算，下层冻结', () => {
  const idsOfKv = ['g1On','g2On','g25On','g4On','g2GB','g25GB','g4CapTB','g4Bw','g4N','nodeStoreBw','dwpd','lifeYr'];
  const kvCard = h.document.getElementById('kvCard');
  kvCard.querySelectorAll = () => idsOfKv.map(id => h.document.getElementById(id));
  const page = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
  assert.ok(!page.includes('id="kvOn"'), 'KV 总开关已移除');
  assert.ok(!page.includes('id="forceRecompute"'), '完全重算复选框已移出负载区');
  assert.ok(page.includes('id="g1On"') && page.includes('启用 G1 HBM 缓存'), 'KV区有G1 HBM缓存复选框');
  assert.ok(/<input[^>]*id="g1On"[^>]*checked/.test(page), 'G1 HBM缓存静态默认勾选');
  const base = { g1On:true, g2On:false, g25On:false, g4On:false };
  h.cfg(base);
  api.render();
  assert.equal(h.document.getElementById('g2GB').disabled, true, 'G2 未勾选，G2 容量冻结');
  assert.equal(h.document.getElementById('g25GB').disabled, true, 'G2.5 未勾选，G2.5 容量冻结');
  for(const id of ['g4CapTB','g4Bw','g4N','nodeStoreBw','dwpd','lifeYr'])
    assert.equal(h.document.getElementById(id).disabled, true, `持久层未勾选，${id} 冻结`);
  assert.equal(h.document.getElementById('g1On').disabled, false, 'G1复选框可操作');
  assert.equal(h.document.getElementById('g2On').disabled, false, 'G1开启时层开关可操作');
  h.cfg({...base, g2On:true});
  api.render();
  assert.equal(h.document.getElementById('g2GB').disabled, false, '勾选 G2 后 G2 参数可编辑');
  assert.equal(h.document.getElementById('g25GB').disabled, true, '未勾选 G2.5 仍冻结');
  h.cfg({...base, g4On:true});
  api.render();
  for(const id of ['g4CapTB','g4Bw','g4N','nodeStoreBw','dwpd','lifeYr'])
    assert.equal(h.document.getElementById(id).disabled, false, `勾选持久层后 ${id} 可编辑`);
  // G1不勾选=完全重算：下层开关/参数冻结；G1复选框本身仍可操作
  h.cfg({...base, g1On:false, g2On:true, g25On:true, g4On:true});
  api.render();
  for(const id of ['g2On','g25On','g4On','g2GB','g25GB','g4CapTB','g4Bw','g4N','nodeStoreBw','dwpd','lifeYr'])
    assert.equal(h.document.getElementById(id).disabled, true, `完全重算时 ${id} 冻结`);
  assert.equal(h.document.getElementById('g1On').disabled, false);
});

test('G1 HBM缓存勾选计算前缀命中；不勾选=完全重算，命中0并按整段输入重算', () => {
  const base = {scenario:'coding',gpu:'s2000',gpuPerNode:8,nodes:128,nodesPerDomain:32,nvBW:1600,
                model:'glm53',wq:'fp8',kq:'fp8',histLen:47600,newLen:8400,outLen:700,
                ttftTarget:2240,tpsTarget:80,pdMode:'split',slaPct:'95',wsHours:1,g2On:false,g25On:false,g4On:false};
  const def = h.compute({...base, g1On:true});
  assert.ok(def.cfg.kvOn, '勾选G1开启 HBM 前缀缓存（内部 kvOn=true）');
  assert.ok(def.cfg.g1On);
  assert.equal(def.cfg.forceRecompute, false);
  assert.ok(def.effHit > 0 && def.effHit < def.kv.histShare,
    '现实峰值容量下HBM命中生效但低于85%上限');
  assert.ok(def.kv && def.kv.cache.coverage > 0 && def.kv.cache.coverage < 1);
  assert.ok(Math.abs(def.kv.cache.coverage - def.kv.cache.unifiedPeakRatio) < 1e-5);
  assert.ok(def.peakModel && def.peakModel.CfullCluster > 0);
  const off = h.compute({...base, g1On:false});
  assert.equal(off.cfg.g1On, false);
  assert.equal(off.cfg.kvOn, false);
  assert.equal(off.cfg.forceRecompute, true);
  assert.equal(off.effHit, 0, '完全重算命中=0');
  assert.equal(off.kv.tiers.length, 0, '完全重算不启用分层缓存');
  assert.equal(off.kv.cache.layers.length, 0);
  assert.ok(def.nopd.concurrency > off.nopd.concurrency,
    '1小时工作集下HBM命中带来实际并发提升');
});

test('负载输入：历史/新增/输出仅自定义场景可编辑；TTFT/decode目标始终可编辑，场景切换填默认，手改生效', () => {
  // 非自定义：历史前缀/新增/输出长度冻结；TTFT/decode目标始终可编辑
  h.cfg({ scenario:'coding' });
  api.render();
  for(const id of ['histLen','newLen','outLen'])
    assert.equal(h.document.getElementById(id).disabled, true, `预设场景下 ${id} 冻结`);
  for(const id of ['ttftTarget','tpsTarget'])
    assert.equal(h.document.getElementById(id).disabled, false, `预设场景下 ${id} 始终可编辑`);

  // 预设场景下手改目标应直接生效，不被 handleLoadInput 的 custom 守卫丢弃
  h.document.getElementById('ttftTarget').value = '7000';
  h.document.getElementById('tpsTarget').value = '65';
  api.handleLoadInput('ttftTarget');
  api.handleLoadInput('tpsTarget');
  let edited = api.readCfg();
  assert.equal(edited.ttftTarget, 7000, '预设场景下手改TTFT生效');
  assert.equal(edited.tpsTarget, 65, '预设场景下手改decode目标生效');

  // 切换场景重填该场景默认值
  const scEl = h.document.getElementById('scenario');
  scEl.value = 'chat'; api.syncScenario(); api.syncLoadInputs();
  assert.equal(Number(h.document.getElementById('ttftTarget').value), Math.max(1, Math.round(api.SCENARIOS.chat.inLen * 0.06)), '切场景填TTFT默认');
  assert.equal(Number(h.document.getElementById('tpsTarget').value), 80, '切场景填decode默认');

  // 切到其它预设，由 syncScenario 填预设值；再切自定义保留上一场景数字并解锁
  const sc = h.document.getElementById('scenario');
  sc.value = 'chat'; api.syncScenario(); api.syncLoadInputs(); api.render();
  const before = ['histLen','newLen','outLen','ttftTarget','tpsTarget']
    .map(id => h.document.getElementById(id).value);
  sc.value = 'custom'; api.syncScenario(); api.syncLoadInputs(); api.render();
  const after = ['histLen','newLen','outLen','ttftTarget','tpsTarget']
    .map(id => h.document.getElementById(id).value);
  assert.deepEqual(after, before, '选择自定义保留前一场景的数值');
  for(const id of ['histLen','newLen','outLen','ttftTarget','tpsTarget'])
    assert.equal(h.document.getElementById(id).disabled, false, `自定义场景 ${id} 可编辑`);

  // 自定义下改历史/新增长度：默认 TTFT = 总前缀 / 16.67K tok/s = 总前缀 × 0.06 ms
  h.cfg({ scenario:'custom', histLen:47600, newLen:8400, outLen:700, ttftTarget:999, tpsTarget:80 });
  api.setTTFTManual(false);
  api.handleLoadInput('histLen');
  let expected = Math.max(1, Math.min(600000, Math.round((47600 + 8400) * 0.06)));
  assert.equal(Number(h.document.getElementById('ttftTarget').value), expected, '默认按60s/1M（约16.67K tok/s）估算前缀prefill时间');
  h.document.getElementById('newLen').value = '9000';
  api.handleLoadInput('newLen');
  expected = Math.round((47600 + 9000) * 0.06);
  assert.equal(Number(h.document.getElementById('ttftTarget').value), expected, '改新增长度也跟随更新');
  // 用户直接输入 TTFT 后，以用户输入为准，不再被自动公式覆盖
  h.document.getElementById('ttftTarget').value = '12345';
  api.handleLoadInput('ttftTarget');
  h.document.getElementById('histLen').value = '60000';
  api.handleLoadInput('histLen');
  assert.equal(h.document.getElementById('ttftTarget').value, '12345', '手动 TTFT 后改前缀不覆盖');
});


test('PD补位策略：满配主形态后不再主动拆主实例制造混形；截图式S2000应为50个DP8×EP8', () => {
  const cfg = {gpu:'s2000',gpuPerNode:8,nodes:128,nodesPerDomain:32,nvBW:1600,rdmaBW:320,
               pcieBW:120,ddrBW:960,memUtil:90,model:'glm53',wq:'fp8',kq:'fp8',
               scenario:'coding',histLen:47600,newLen:8400,outLen:700,ttftTarget:2240,
               tpsTarget:80,pdMode:'auto',kvOn:true,g2On:false,g25On:false,g4On:false,
               slaPct:'95',objective:'conc'};
  const r = h.compute(cfg);
  assert.equal(r.usePD, true);
  assert.equal(r.pd.pMix.length, 1, 'P池保持单一主形态，不主动拆主实例');
  assert.equal(r.pd.dMix.length, 1, 'D池保持单一主形态');
  assert.ok(r.pd.pMix[0].n > 0 && r.pd.dMix[0].n > 0);
  assert.ok(r.pd.best.gpusUsed >= 1024-1e-9, '主形态满配GPU');
});



test('G1缓存候选不低于完全重算：服务率/decode不回退，缓存输出不归零', () => {
  const base = {gpu:'h200',gpuPerNode:8,nodes:128,nodesPerDomain:32,nvBW:900,rdmaBW:320,
                pcieBW:120,ddrBW:960,memUtil:90,model:'glm53',wq:'fp8',kq:'fp8',
                scenario:'coding',histLen:47600,newLen:8400,outLen:700,ttftTarget:2240,
                tpsTarget:80,pdMode:'auto',g2On:false,g25On:false,g4On:false,
                slaPct:'95',objective:'conc'};
  const hbm = h.compute({...base, forceRecompute:false});
  const rc = h.compute({...base, forceRecompute:true});
  assert.ok(hbm.usePD && hbm.pd.pSlaOk && hbm.sla.ttftOk && hbm.sla.tpsOk, 'HBM模式最终PD SLA达标');
  assert.ok(rc.usePD && rc.sla.ttftOk && rc.sla.tpsOk, '完全重算PD SLA达标');
  assert.ok(hbm.pd.best.rate >= rc.pd.best.rate - 1e-9, 'G1缓存服务率不低于完全重算');
  assert.ok(hbm.pd.best.rate >= rc.pd.best.rate - 1e-9, 'G1缓存请求率不低于完全重算');
  assert.ok(hbm.decodeTok >= rc.decodeTok - 1e-9, 'G1缓存decode吞吐不低于完全重算');
  assert.ok(hbm.effHit >= 0 && hbm.effHit < hbm.kv.histShare,
    'HBM仍小于1小时理想工作集，实际命中低于85%（必要时回退完全重算）');
  // 总吞吐量含命中复用tokens；缓存命中会提高总服务吞吐，不应因新算prefill变少而下降
  assert.ok(hbm.computeTok >= rc.computeTok - 1e-6, '缓存命中复用也计入吞吐，总吞吐不应低于完全重算');
});

test('现实峰值容量模型：历史前缀统一分布，实际覆盖率=当前池/峰值理想池，命中=历史占比×覆盖率', () => {
  const base = { gpu:'h200', gpuPerNode:8, nodes:1, nodesPerDomain:1, nvBW:900, rdmaBW:320,
                 pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
                 scenario:'coding', histLen:2000000, newLen:1, outLen:700,
                 ttftTarget:300000, tpsTarget:80, pdMode:'split', kvOn:true, g2On:false, g25On:false, g4On:false };
  const r = h.compute(base);
  assert.ok(!r.error, r.error || '');
  const c = r.kv.cache;
  const histBytes = r.cfg.histLen * r.kvTok;
  const capSum = c.layers.reduce((a,l) => a + Math.max(0,l.cap || 0), 0);
  assert.ok(Math.abs(c.cacheEntries - capSum / histBytes) < 1e-9,
    'cacheEntries=Σ层容量/(histLen×kvTok)，只缓存完整历史前缀');
  const pm = r.peakModel;
  assert.ok(pm && pm.CfullCluster > 0 && pm.idealRate > 0 && pm.peakWindowHours > 0);
  const rExpect = Math.min(1, pm.actualCpoolCluster / pm.CfullCluster);
  assert.ok(Math.abs(c.unifiedPeakRatio - rExpect) < 1e-5,
    '当前总池/峰值窗口理想容量=统一分布覆盖率r');
  assert.ok(Math.abs(c.coverage - c.unifiedPeakRatio) < 1e-5, '读回可行时覆盖率=r');
  assert.ok(Math.abs(r.effHit - c.histShare * c.coverage) < 1e-9, '实际总输入命中=历史占比×覆盖率');
  assert.ok(r.kv.cacheEntries > 0 && r.kv.cachedRequests > 0);
  assert.ok(r.effHit < r.kv.histShare, '单节点HBM容量远低于峰值理想容量，命中<85%');
  // G1不勾选：完全重算，cacheEntries=0
  const off = h.compute({...base, kvOn:false});
  assert.equal(off.effHit, 0);
  assert.equal(off.kv.cacheEntries, 0);
  assert.equal(off.kv.cachedRequests, 0);
});

test('添油算法：HBM缓存容量增加可提高批内命中，下层按容量份额分配命中', () => {
  const base = { gpu:'h200', gpuPerNode:8, nodes:1, nodesPerDomain:1, nvBW:900, rdmaBW:320,
                 pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
                 scenario:'coding', histLen:2000000, newLen:1, outLen:700,
                 ttftTarget:300000, tpsTarget:80, pdMode:'split', kvOn:true, g2On:false, g25On:false, g4On:false };
  const hbm = h.compute(base);
  const g25 = h.compute({...base, g25On:true, g25GB:1024});
  assert.ok(g25.kv.cache.cacheEntries > hbm.kv.cache.cacheEntries, '加入G2.5容量后缓存条数增加');
  assert.ok(g25.effHit >= hbm.effHit - 1e-9, '缓存容量增加不应降低有效命中');
  assert.ok(g25.nopd.concurrency >= hbm.nopd.concurrency - 1e-9, '缓存容量增加不应降低SLA并发');
  const layers = g25.kv.cache.layers;
  const sumCover = layers.reduce((a,l) => a + (l.cover || 0), 0);
  assert.ok(Math.abs(sumCover - g25.kv.cache.coverage) < 1e-9, '各层覆盖份额之和=历史覆盖率');
  const g25Layer = layers.find(l => l.name.includes('G2.5'));
  assert.ok(g25Layer && g25Layer.cover > 0, 'G2.5层按容量份额承担命中');
});

test('自动模式SLA达标优先：PD不达标但split达标时选split；仅PD装不下才回退split', () => {
  const mathAuto = h.compute({ gpu:'h200', model:'glm53', scenario:'math',
    nodes:8, gpuPerNode:8, nodesPerDomain:32, nvBW:900, histLen:40, newLen:360,
    outLen:4000, ttftTarget:16, tpsTarget:80, pdMode:'auto' });
  assert.ok(!mathAuto.error && !mathAuto.usePD && mathAuto.auto.pick === 'split'
    && !mathAuto.auto.pdSlaOk && mathAuto.auto.splitSlaOk,
    'PD可部署但SLA不达标、split达标时应选split');
  assert.ok(mathAuto.sla.ttftOk && mathAuto.sla.tpsOk, '数学推理默认场景应推荐SLA达标的形态');

  // 页面默认S2000工况下的数学推理同样应命中SLA达标的split
  const mathS2000 = h.compute({ gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32,
    nvBW:900, model:'glm53', wq:'fp8', kq:'fp8', scenario:'math',
    histLen:40, newLen:360, outLen:4000, ttftTarget:16, tpsTarget:80, pdMode:'auto' });
  assert.ok(!mathS2000.error && !mathS2000.usePD && mathS2000.auto.pick === 'split');
  assert.ok(mathS2000.sla.ttftOk && mathS2000.sla.tpsOk, 'S2000数学推理推荐形态应SLA达标');

  const tiny = h.compute({ gpu:'h200', gpuPerNode:8, nodes:1, nodesPerDomain:1,
    model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding', ttftTarget:2240,tpsTarget:80,
    pdMode:'auto' });
  assert.ok(!tiny.error && !tiny.auto.pdFeasible && tiny.auto.pick === 'split',
    'GPU不足以同时组成P和D实例时回退一体化');
  assert.ok(!tiny.usePD);
});

test('界面：移除固定并发/模式对比；KV输出卡片在D-only下方且G1勾选自动展开', () => {
  const page = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
  assert.ok(!page.includes('id="concView"'), '固定并发输入已移除');
  assert.ok(!page.includes('固定并发观察'), '固定并发文案已移除');
  assert.ok(!page.includes('renderCompare'), '模式对比函数已移除');
  assert.ok(!page.includes('fold("模式对比"'), '模式对比卡片已移除');

  h.cfg({g1On:true});
  h.document.getElementById('slaPct').value='95';
  api.render();
  api.flushLayerCompare();
  let html = h.document.getElementById('out').innerHTML;
  assert.ok(!html.includes('模式对比'), '输出不展示模式对比');
  const iAllD = html.indexOf('D-only 理论天花板');
  const iKV = html.indexOf('KV 分层缓存');
  const iLat = html.indexOf('每请求时间');
  assert.ok(iAllD >= 0 && iKV >= 0 && iAllD > iKV && iLat > iAllD, 'KV卡片位于理论能力三视角上方、每请求时间上方');
  assert.ok(/<details class="fold" open data-kv-fold="1">/.test(html), '勾选G1时KV卡片自动展开');
  assert.ok(html.includes('总容量'), '分层表包含总容量列');
  assert.ok(html.indexOf('可用容量') > iKV && html.indexOf('可用容量') < html.indexOf('分层叠加收益对比'),
    '分层表位于收益对比上方，且包含可用容量/总容量列');

  h.cfg({g1On:false});
  api.render();
  html = h.document.getElementById('out').innerHTML;
  assert.ok(!html.includes('KV 分层缓存'), 'G1不勾选时不显示KV输出卡片');
});

test('全量工作集参考时间默认2小时、可调，与忙时窗口解耦；页脚trace依据按钮已移除', () => {
  const base = { gpu:'h200', gpuPerNode:8, nodes:64, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'coding', histLen:47600, newLen:8400, outLen:700, ttftTarget:2240, tpsTarget:80,
    pdMode:'split', kvOn:true, slaPct:'95', g2On:false, g25On:false, g4On:false };
  const a = h.compute({...base, busyFrom:10, busyTo:17});
  const b = h.compute({...base, busyFrom:10, busyTo:11});
  assert.ok(a.peakModel && b.peakModel);
  assert.equal(a.peakModel.peakWindowHours, 2);
  assert.equal(a.peakModel.TpeakSec, 7200);
  assert.equal(a.peakModel.fixedWorkingSet, false);
  assert.ok(Math.abs(a.peakModel.CfullCluster - a.peakModel.idealRate * 7200 * a.cfg.histLen * a.kvTok) < 1e-6 * a.peakModel.CfullCluster);
  assert.equal(a.peakModel.CfullCluster, b.peakModel.CfullCluster, '忙时窗口改变不应改变工作集理想池');
  assert.equal(a.kv.cache.coverage, b.kv.cache.coverage);
  const c = h.compute({...base, wsHours:4});
  assert.ok(c.peakModel && Math.abs(c.peakModel.peakWindowHours - 4) < 1e-9);
  assert.ok(Math.abs(c.peakModel.TpeakSec - 14400) < 1e-9);
  assert.ok(Math.abs(c.peakModel.CfullCluster / a.peakModel.CfullCluster - 2) < 1e-6, '参考时间4小时使C_full翻倍');
  h.cfg(base);
  h.document.getElementById('slaPct').value='95';
  api.render();
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(!html.includes('data-help="traceHelp"'), '页面底部trace依据问号按钮已取消');
  assert.ok(!/undefined|NaN/.test(html));
});

test('输入区繁杂说明默认收起为问号按钮，点击才显示', () => {
  const page = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
  assert.ok(page.includes('class="help-btn"'), '存在问号按钮');
  for(const id of ['nodeHint','modelHint','loadHint','kvHint']){
    assert.ok(new RegExp(`id="${id}"[^>]*hidden`).test(page), `${id} 默认隐藏`);
    assert.ok(page.includes(`data-help="${id}"`), `${id} 有对应问号按钮`);
  }
  assert.ok(!page.includes('G1未勾选时完全重算：命中=0、全部输入重算，G2/G2.5/持久化开关及参数冻结。'), '重复的G1长提示已移除');
});

test('SSD寿命超过5年时展示封顶5年；KV分层摘要显示最近KV可保留时间', () => {
  const base = { gpu:'h200', gpuPerNode:8, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'coding', histLen:47600, newLen:8400, outLen:700, ttftTarget:2240, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, slaPct:'95' };
  const r = h.compute(base);
  assert.ok(r.kv.lifeYr > 5);
  h.cfg(base);
  h.document.getElementById('slaPct').value='95';
  api.render();
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('SSD 寿命 5 年'));
  assert.ok(html.includes('最近KV可保留≈'));
});

test('KV读者数：attention DP组不拆同一请求KV，读者按attention TP×PP与KV heads计', () => {
  const q38 = api.MODELS.qwen38;
  assert.equal(api.kvReadersOf({dpa:true, dpDeg:8, TP:8, PP:1}, q38), 1, 'full DP TP8：attention TP=1，每请求KVreader=PP1');
  assert.equal(api.kvReadersOf({dpa:true, dpDeg:8, TP:8, PP:2}, q38), 2, 'full DP×PP2：读者=PP2');
  assert.equal(api.kvReadersOf({dpa:true, dpDeg:4, TP:8, PP:1}, q38), 2, 'partial DP4 attnTP2 -> min(2,kvh4)=2');
  assert.equal(api.kvReadersOf({dpa:false, TP:8, PP:1}, q38), Math.min(8, q38.kvh || 1), 'TP attention按KV heads分片');
});

test('输出区繁复说明默认收起为问号按钮，点击才展开', () => {
  h.cfg({g1On:true,g2On:true,g25On:true,g4On:true});
  h.document.getElementById('slaPct').value='95';
  api.render();
  const html = h.document.getElementById('out').innerHTML;
  for(const id of ['theoryHelp','hbmHelp','kvOutputHelp']){
    assert.ok(html.includes(`data-help="${id}"`), `${id} 有问号按钮`);
    assert.ok(new RegExp(`id="${id}"[^>]*hidden`).test(html), `${id} 默认隐藏`);
  }
  assert.ok(!/undefined|NaN/.test(html));
});

test('KV输出区重要结果用大卡片展示：前缀槽位/并发、覆盖率、命中率、SSD寿命、最近KV保留', () => {
  h.cfg({g1On:true,g2On:true,g25On:true,g4On:true});
  h.document.getElementById('slaPct').value='95';
  api.render();
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('kv-kpi-grid'));
  for(const label of ['历史前缀覆盖','总输入命中','SSD 寿命','最近KV可保留']){
    assert.ok(html.includes(label), `卡片包含 ${label}`);
  }
  assert.ok(html.includes('KV缓存池可存历史前缀请求（总）') || html.includes('KV缓存池可存'));
});



test('理论能力三视角默认展开，取消单独请求吞吐率卡；地板/全命中卡内显示reqs/min', () => {
  h.cfg({});
  h.document.getElementById('slaPct').value='95';
  api.render();
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('全部重算'));
  assert.ok(html.includes('当前场景全命中'));
  assert.ok(html.includes('D-only'));
  assert.ok(html.includes('data-help="theoryHelp"'));
  assert.ok(/<details class="fold" open>\s*<summary><span class="ft">理论能力三视角/.test(html), '理论能力三视角默认展开');
  assert.ok(!html.includes('<div class="cap">请求吞吐率</div>'), '取消独立的请求吞吐率小卡片');
  assert.ok(html.includes('reqs/min'), '天花板卡主值单位为reqs/min');
  assert.ok(html.includes('<span class="u">reqs/min</span>'), '天花板最大数字显示reqs/min');
  assert.ok(!html.includes('reqs/s'), '不再显示每秒吞吐');
  assert.ok((html.match(/<div class="cap">全部重算理论地板<\/div>/g)||[]).length===1);
});;

test('复制层唯一容量：持久化开启取G3.5主副本，关闭取最大单层；多副本不相加', () => {
  const base = { gpu:'h200', gpuPerNode:8, nodes:64, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'coding', histLen:47600, newLen:8400, outLen:700, ttftTarget:2240, tpsTarget:80,
    pdMode:'split', kvOn:true, slaPct:'95' };
  const r1 = h.compute({...base, g2On:true, g25On:true, g4On:true});
  const histBytes = r1.cfg.histLen * r1.kvTok;
  const pers = r1.kv.layers.find(l => l.name.includes('持久化'));
  assert.ok(Math.abs(r1.kv.cacheEntries - pers.cap / histBytes) < 1e-6, '持久化开启时唯一容量=G3.5层');
  const r2 = h.compute({...base, g2On:true, g25On:true, g4On:false});
  const maxCap = Math.max(...r2.kv.layers.map(l => l.cap || 0));
  assert.ok(Math.abs(r2.kv.cacheEntries - maxCap / histBytes) < 1e-6, '持久化关闭时唯一容量=最大单层容量');
  const sumCap = r2.kv.layers.reduce((a,l) => a + (l.cap || 0), 0);
  assert.ok(sumCap > maxCap * 1.1);
  assert.ok(Math.abs(r2.kv.cacheEntries - maxCap / histBytes) < Math.abs(r2.kv.cacheEntries - sumCap / histBytes));
});

test('页面默认工况：海光S2000、4 GPU/节点、128节点', () => {
  const page = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
  assert.ok(page.includes('id="gpuPerNode" value="4"'));
  assert.ok(page.includes('id="nodes" value="128"'));
  assert.ok(page.includes('$("gpu").value = "s2000";'));
});

test('默认S2000智能体场景：启用G1的SLA并发不低于完全重算', () => {
  const S = api.SCENARIOS.agent;
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32,
    nvBW:900, rdmaBW:320, pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'agent', histLen:Math.round(S.inLen*S.hist/100), newLen:S.inLen-Math.round(S.inLen*S.hist/100),
    outLen:S.outLen, ttftTarget:Math.max(1,Math.round(S.inLen*0.04)), tpsTarget:80,
    pdMode:'auto', slaPct:'95', objective:'conc' };
  const off = h.compute({...base, g1On:false});
  const on = h.compute({...base, g1On:true});
  assert.ok(off.pd && on.pd);
  assert.ok(on.pd.best.conc >= off.pd.best.conc - 1e-9, `on ${on.pd.best.conc} < off ${off.pd.best.conc}`);
});

function checkCacheMonotonic(gpuCfg){
  const [gpu,gpuPerNode,nodes,nvBW] = gpuCfg;
  const scenarios = ['agent','coding','chat','doc','math'];
  for(const sc of scenarios){
    const S = api.SCENARIOS[sc];
    const hist = Math.round(S.inLen * S.hist / 100);
    const base = {
      gpu, gpuPerNode, nodes, nodesPerDomain:32, nvBW, rdmaBW:320, pcieBW:120, ddrBW:960,
      memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:sc,
      histLen:hist, newLen:S.inLen-hist, outLen:S.outLen,
      ttftTarget:Math.max(1,Math.round(S.inLen*0.04)), tpsTarget:80,
      pdMode:'auto', slaPct:'95', objective:'conc'
    };
    const states = [
      ['off',{g1On:false}],
      ['hbm',{g1On:true}],
      ['hbm+g2',{g1On:true,g2On:true}],
      ['hbm+g2+g25',{g1On:true,g2On:true,g25On:true}],
      ['hbm+g2+g25+g35',{g1On:true,g2On:true,g25On:true,g4On:true}]
    ];
    let prevRate = -Infinity, prevLabel = 'none';
    for(const [label,ov] of states){
      const r = h.compute({...base,...ov});
      if(r.error) continue;
      // 缓存缩短P停留时间可降低在途并发，但真实服务能力用请求率看护；缓存启用不得为零。
      const rate = r.usePD ? r.pd.best.rate : (r.nopd && r.nopd.tInst ? r.nopd.tInst / Math.max(1, r.cfg.inLen) : 0);
      assert.ok(rate >= prevRate - 1e-6, `${gpu}/${sc}: ${label} 请求率 ${rate} < ${prevLabel} ${prevRate}`);
      prevRate = rate; prevLabel = label;
    }
  }
}
test('缓存单调性看护：s2000 × 5场景逐级启用G1/G2/G2.5/G3.5，SLA服务率不回退', () => checkCacheMonotonic(['s2000', 4, 128, 900]));
test('缓存单调性看护：h200 × 5场景逐级启用G1/G2/G2.5/G3.5，SLA服务率不回退', () => checkCacheMonotonic(['h200', 8, 128, 900]));
test('缓存单调性看护：b200 × 5场景逐级启用G1/G2/G2.5/G3.5，SLA服务率不回退', () => checkCacheMonotonic(['b200', 8, 128, 1800]));

test('并发/速率/缓存不变量看护：PD总并发与P/D停留时间一致，命中/覆盖率不越界', () => {
  const S = api.SCENARIOS.agent;
  const hist = Math.round(S.inLen*S.hist/100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'agent',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen,
    ttftTarget:Math.max(1,Math.round(S.inLen*0.04)), tpsTarget:80,
    pdMode:'auto', slaPct:'95', objective:'conc', g1On:true };
  const r = h.compute(base);
  assert.ok(!r.error && r.usePD);
  const pd = r.pd;
  const pCap = pd.best.pMix.reduce((a,x) => a + x.n * x.pReq, 0);
  const dCap = pd.best.dMix.reduce((a,x) => a + x.n * x.dReq, 0);
  const pNum = pd.best.pMix.reduce((a,x) => a + x.n * (x.conc + 1) / 2, 0);
  const dNum = pd.best.dMix.reduce((a,x) => a + x.n * x.conc, 0);
  const sRate = Math.min(pCap, dCap);
  const sConc = sRate * (pNum / Math.max(1e-9,pCap) + dNum / Math.max(1e-9,dCap));
  assert.ok(Math.abs(pd.best.rate - sRate) < 1e-6);
  assert.ok(Math.abs(pd.best.conc - sConc) < 1e-4, `Q ${pd.best.conc} vs ${sConc}`);
  assert.ok(r.effHit >= 0 && r.effHit <= r.kv.histShare + 1e-9);
  assert.ok(r.kv.cache.coverage >= 0 && r.kv.cache.coverage <= 1 + 1e-9);
  const sumCover = r.kv.cache.layers.reduce((a,l) => a + (l.cover || 0), 0);
  assert.ok(sumCover <= r.kv.cache.coverage + 1e-5);
});

test('资源单调性看护：默认S2000 agent场景增加节点，SLA并发不下降', () => {
  const S = api.SCENARIOS.agent;
  const hist = Math.round(S.inLen*S.hist/100);
  let prev = -Infinity;
  for(const nodes of [64,128,256]){
    const r = h.compute({ gpu:'s2000', gpuPerNode:4, nodes, nodesPerDomain:32, nvBW:900, rdmaBW:320,
      pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'agent',
      histLen:hist, newLen:S.inLen-hist, outLen:S.outLen,
      ttftTarget:Math.max(1,Math.round(S.inLen*0.04)), tpsTarget:80,
      pdMode:'auto', slaPct:'95', objective:'conc', g1On:true });
    if(r.error) continue;
    const q = r.usePD ? r.pd.best.conc : r.nopd.concurrency;
    assert.ok(q >= prev - 1e-6, `nodes ${nodes}: ${q} < previous ${prev}`);
    prev = q;
  }
});

test('KV高级选型：参考时间/命中分布控件与F(r)分布差异', () => {
  const page = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
  assert.ok(page.includes('id="kvAdvanced"') && !page.includes('id="kvAdvanced" open'), '高级选型默认收起');
  assert.ok(page.includes('id="wsHours" value="2"'));
  for(const id of ['wsHoursHelp','kvDistHelp']) assert.ok(page.includes(`data-help="${id}"`));
  assert.ok(page.includes('value="normal"') && page.includes('value="trace"'));
  const base = { gpu:'h200', gpuPerNode:8, nodes:64, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'coding', histLen:47600, newLen:8400, outLen:700, ttftTarget:2240, tpsTarget:80,
    pdMode:'split', kvOn:true, slaPct:'95', g2On:false, g25On:false, g4On:false };
  const uni = h.compute({...base, kvHitDist:'uniform'});
  const nor = h.compute({...base, kvHitDist:'normal'});
  const tr = h.compute({...base, kvHitDist:'trace'});
  assert.equal(uni.peakModel.hitDist, 'uniform');
  assert.ok(Math.abs(uni.kv.cache.coverage - uni.kv.cache.capacityFraction) < 1e-9, '统一分布F(r)=r');
  assert.ok(Math.abs(nor.kv.cache.coverage - uni.kv.cache.coverage) > 1e-9 || nor.kv.cache.capacityFraction !== uni.kv.cache.capacityFraction, '正态分布与统一分布给出不同F(r)');
  assert.ok(tr.kv.cache.coverage >= uni.kv.cache.coverage - 1e-9, 'trace校准分布命中覆盖不低于统一分布');
  for(const r of [uni,nor,tr]){
    assert.ok(r.kv.cache.coverage >= 0 && r.kv.cache.coverage <= 1 + 1e-9);
    assert.ok(r.kv.cache.capacityFraction >= 0 && r.kv.cache.capacityFraction <= 1 + 1e-9);
  }
});

test('正态分布开启HBM缓存不得回退为零缓存（默认S2000 coding）', () => {
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen*S.hist/100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen,
    ttftTarget:Math.max(1,Math.round(S.inLen*0.04)), tpsTarget:80,
    pdMode:'auto', slaPct:'95', objective:'conc' };
  const off = h.compute({...base, g1On:false});
  const on = h.compute({...base, g1On:true, kvHitDist:'normal'});
  assert.ok(!on.kvFallback, 'G1开启且缓存有效时不能回退完全重算');
  assert.ok(on.kv.cacheEntries > 0, 'KV缓存池条数必须大于0');
  assert.ok(on.kv.cache.coverage > 0 && on.effHit > 0, '命中覆盖率/总命中必须为正');
  assert.ok(on.pd && off.pd);
  assert.ok(on.pd.best.rate >= off.pd.best.rate - 1e-9, '服务率不得低于完全重算');
});

/* Pairwise 覆盖矩阵：模型×GPU×精度×场景×部署×缓存栈×分布×工作集时间×拓扑×memUtil×目标×SLA×带宽/容量/SSD/TP/PP。 */
const PAIR_FACTORS = {
  model: ['glm53','qwen38','glm53flash','dsv41','qwen27b','kimi31'],
  gpu: ['h200','b200','b300','h100','a100','s2000','custom','bw1100','rt4090'],
  wq: ['bf16','fp8','fp4','int4'], kq: ['bf16','fp8','fp4'],
  scenario: ['agent','coding','chat','math','doc','sci','custom'],
  pdMode: ['auto','split','pd'], cache: ['off','hbm','g2','g25','g35'],
  dist: ['uniform','normal','lognormal','trace'], wsHours: [0.5,1,24],
  topology: [[32,16],[64,8],[128,4],[256,2]], memUtil: [60,90,99],
  objective: ['concurrency','throughput'], slaPct: ['mean','95','99'], freshSessionPct: [0,10,65,100],
  nvBW: [300,900,1800], rdmaBW: [80,320,800], pcieBW: [60,120,240], ddrBW: [480,960,1920],
  busyWindow: [[8,16],[10,17],[0,24]], loadMix: [[100,30],[80,50]],
  g2GB: [256,512,1024], g25GB: [512,1024,2048], g4CapTB: [96,384,768],
  g4Bw: [120,240,480], g4N: [4,10,20], nodeStoreBw: [40,80,160],
  dwpd: [1,3,5], lifeYr: [3,5,7], tpForce: [0,2,4,8], ppForce: [0,1],
  tpsTarget: [40,80,120], ttftScale: [0.7,1,1.4], nodesPerDomain: [8,16,32]
};

function collectBadNumbers(value, path='', bad=[]){
  if(typeof value === 'number'){
    if(Number.isNaN(value)) bad.push(`${path}=NaN`);
    else if(!Number.isFinite(value) && !/(^|\.)(lifeYr|pdMargin)$/.test(path)) bad.push(`${path}=${value}`);
  } else if(value && typeof value === 'object'){
    for(const [k,v] of Object.entries(value)) collectBadNumbers(v, path ? `${path}.${k}` : k, bad);
  }
  return bad;
}
function collectUndefined(value, path='', bad=[]){
  if(value === undefined){ bad.push(path); return bad; }
  if(value && typeof value === 'object'){
    for(const [k,v] of Object.entries(value)) collectUndefined(v, path ? `${path}.${k}` : k, bad);
  }
  return bad;
}

test('Pairwise用例集：每个模型/每个参数水平均出现，且覆盖所有两两参数水平组合', () => {
  const rows = JSON.parse(fs.readFileSync(path.join(__dirname, 'pairwise_cases.json'), 'utf8'));
  assert.ok(rows.length >= 60, 'pairwise行数应远少于全组合');
  const keys = Object.keys(PAIR_FACTORS);
  for(const k of keys){
    for(const v of PAIR_FACTORS[k]){
      assert.ok(rows.some(r => JSON.stringify(r[k]) === JSON.stringify(v)), `${k}=${JSON.stringify(v)} 未出现`);
    }
  }
  const factorPairs = [];
  for(let i=0;i<keys.length;i++) for(let j=i+1;j<keys.length;j++) factorPairs.push([keys[i],keys[j]]);
  for(const [a,b] of factorPairs){
    for(const va of PAIR_FACTORS[a]) for(const vb of PAIR_FACTORS[b]){
      assert.ok(rows.some(r => JSON.stringify(r[a]) === JSON.stringify(va) && JSON.stringify(r[b]) === JSON.stringify(vb)),
        `pairwise 缺少 ${a}=${JSON.stringify(va)} × ${b}=${JSON.stringify(vb)}`);
    }
  }
});

test('Pairwise参数矩阵计算：所有模型/参数组合无崩溃、无NaN/undefined，成功结果满足不变量', () => {
  const rows = JSON.parse(fs.readFileSync(path.join(__dirname, 'pairwise_cases.json'), 'utf8'));
  const cacheMap = { off:[false,false,false,false], hbm:[true,false,false,false],
    g2:[true,true,false,false], g25:[true,true,true,false], g35:[true,true,true,true] };
  let ok = 0, cleanErrors = 0;
  const errsActual = [];
  const seenLevels = Object.fromEntries(Object.keys(PAIR_FACTORS).map(k => [k, new Set()]));
  const byModel = {}, byCache = {};
  const EXPECTED_ERRORS = new Set([
    'glm53flash|h200|fp8|fp4|chat|pd|hbm|2|1|90|64x8|8',
    'qwen38|b200|bf16|fp8|chat|split|g2|2|1|60|256x2|16',
    'glm53|b300|bf16|bf16|agent|auto|off|2|1|60|32x16|8',
    'dsv41|h200|int4|fp8|chat|split|g35|2|1|90|64x8|32',
    'dsv41|a100|bf16|bf16|sci|auto|g25|0|0|60|128x4|8',
    'dsv41|bw1100|bf16|bf16|custom|auto|g25|4|0|60|128x4|8',
    'dsv41|bw1100|bf16|bf16|sci|auto|off|8|0|60|32x16|8',
    'dsv41|h100|bf16|bf16|agent|auto|off|0|0|60|256x2|8',
    'dsv41|rt4090|bf16|bf16|math|auto|off|0|0|90|128x4|8',
    'kimi31|bw1100|bf16|bf16|math|auto|off|0|1|60|32x16|8',
    'glm53|rt4090|bf16|bf16|sci|auto|off|0|1|60|32x16|8',
    // A100 40GB SXM（40GB HBM2）比 80GB 版本显存更小，以下两组由可行变为显存装不下
    'dsv41|a100|bf16|fp8|chat|split|g35|0|0|99|128x4|8',
    'glm53|a100|bf16|bf16|sci|auto|off|4|0|60|32x16|8'
  ]);
  // SGLang HEAD未注册Kimi-K3.1架构：该模型所有组合都必须返回unsupportedModel，不可推荐任何形状
  for(const row of rows){
    if(row.model === 'kimi31'){
      EXPECTED_ERRORS.add([row.model,row.gpu,row.wq,row.kq,row.scenario,row.pdMode,row.cache,row.tpForce,row.ppForce,row.memUtil,row.topology.join('x'),Math.min(row.nodesPerDomain,row.topology[0])].join('|'));
    }
  }
  try {
  for(const row of rows){
    const S = api.SCENARIOS[row.scenario];
    const hist = row.scenario === 'custom' ? 0 : Math.round(S.inLen * S.hist / 100);
    const newLen = row.scenario === 'custom' ? 8192 : S.inLen - hist;
    const outLen = row.scenario === 'custom' ? 512 : S.outLen;
    const baseIn = row.scenario === 'custom' ? 8192 : S.inLen;
    const ttftTarget = Math.max(1, Math.round(baseIn * 0.04 * row.ttftScale));
    const [g1,g2,g25,g4] = cacheMap[row.cache];
    api.setObjective(row.objective);
    const r = h.compute({
      gpu:row.gpu, gpuPerNode:row.topology[1], nodes:row.topology[0],
      nodesPerDomain:Math.min(row.nodesPerDomain, row.topology[0]),
      nvBW:row.nvBW, rdmaBW:row.rdmaBW, pcieBW:row.pcieBW, ddrBW:row.ddrBW,
      memUtil:row.memUtil, model:row.model, wq:row.wq, kq:row.kq, scenario:row.scenario,
      histLen:hist, newLen, outLen, ttftTarget, tpsTarget:row.tpsTarget,
      pdMode:row.pdMode, g1On:g1, g2On:g2, g25On:g25, g4On:g4,
      wsHours:row.wsHours, freshSessionPct:row.freshSessionPct, kvHitDist:row.dist, slaPct:row.slaPct,
      busyFrom:row.busyWindow[0], busyTo:row.busyWindow[1],
      busyLoad:row.loadMix[0], idleLoad:row.loadMix[1],
      g2GB:row.g2GB, g25GB:row.g25GB, g4CapTB:row.g4CapTB, g4Bw:row.g4Bw, g4N:row.g4N,
      nodeStoreBw:row.nodeStoreBw, dwpd:row.dwpd, lifeYr:row.lifeYr,
      tpForce:row.tpForce, ppForce:row.ppForce
    });
    if(r.error){
      if(r.unsupportedModel){
        assert.ok(String(r.error).includes('无法加载'), '架构不支持时应给出原因');
      } else {
        assert.equal(r.error, '装不下');
        assert.ok(Number.isFinite(r.needGpus ?? r.minGpus), `装不下时应给出有限GPU需求 ${row.model}/${row.gpu}`);
      }
      errsActual.push([row.model,row.gpu,row.wq,row.kq,row.scenario,row.pdMode,row.cache,row.tpForce,row.ppForce,row.memUtil,row.topology.join('x'),Math.min(row.nodesPerDomain,row.topology[0])].join('|'));
      cleanErrors++;
      continue;
    }
    assert.deepEqual(collectBadNumbers(r), [], `${row.model}/${row.gpu}/${row.wq}/${row.kq}/${row.scenario}/${row.pdMode}/${row.cache} 出现NaN/Infinity`);
    assert.deepEqual(collectUndefined(r), [], `${row.model}/${row.gpu}/${row.wq}/${row.kq}/${row.scenario}/${row.pdMode}/${row.cache} 出现undefined字段`);
    assert.ok(r.kv && r.sla, '成功结果应有kv/sla结构');
    if(g1 && !r.kvFallback && r.cfg.histLen > 0) assert.ok(r.peakModel, '启用G1且未回退且有有效历史前缀应有工作集peakModel');
    if(r.kv){
      assert.ok(r.effHit >= 0 && r.effHit <= r.kv.histShare + 1e-9, 'effHit应在[0,histShare]');
      if(r.kv.cache){
        assert.ok(r.kv.cache.coverage >= 0 && r.kv.cache.coverage <= 1 + 1e-9);
        if(r.kv.cache.capacityFraction != null) assert.ok(r.kv.cache.capacityFraction >= 0 && r.kv.cache.capacityFraction <= 1 + 1e-9);
        assert.ok(r.kv.cacheEntries >= 0 && Number.isFinite(r.kv.cacheEntries));
        if(r.kv.cache.coverage > 0) assert.ok(r.kv.cacheEntries > 0, '有覆盖率时缓存条数必须为正');
        const sumCover = r.kv.cache.layers.reduce((a,l) => a + (l.cover || 0), 0);
        assert.ok(Math.abs(sumCover - r.kv.cache.coverage) < 1e-5, '各层覆盖之和应等于总覆盖率');
      }
    }
    if(row.cache === 'g35' && r.kv && r.kv.cache && !r.kvFallback){
      const pers = r.kv.cache.layers.find(l => /G3\.5/.test(l.name));
      assert.ok(pers && pers.writeBytes > 0, 'G3.5持久化层每请求写入应>0');
      assert.ok(pers.writeMs > 0 && Number.isFinite(pers.writeMs), '持久化writeMs应有限>0');
      assert.ok(Math.abs(pers.writeBytes - r.kv.writeBytesPerReq) < 1, '持久化层写入应等于新增+decode+重算总量');
      assert.ok(r.kv.writeGBPerDay > 0 && Number.isFinite(r.kv.writeGBPerDay), 'SSD日写入应有限>0');
      assert.ok(r.kv.lifeYr > 0 && Number.isFinite(r.kv.lifeYr), 'SSD寿命应有限>0');
    }
    if(r.kvFallback){
      assert.ok(g1 === true, 'kvFallback不应在G1关闭时出现');
      if(r.kv && r.kv.cache) assert.ok(r.kv.cache.coverage > 0, '缓存回退基线必须仍为缓存启用且有正覆盖');
    }
    if(r.usePD && r.pd && r.pd.best && r.pd.best.pMix && r.pd.best.dMix){
      const pCap = r.pd.best.pMix.reduce((a,x) => a + x.n * x.pReq, 0);
      const dCap = r.pd.best.dMix.reduce((a,x) => a + x.n * x.dReq, 0);
      const pNum = r.pd.best.pMix.reduce((a,x) => a + x.n * (x.conc + 1) / 2, 0);
      const dNum = r.pd.best.dMix.reduce((a,x) => a + x.n * x.conc, 0);
      const rate = Math.min(pCap, dCap);
      const conc = rate * (pNum / Math.max(1e-9,pCap) + dNum / Math.max(1e-9,dCap));
      assert.ok(Math.abs(r.pd.best.rate - rate) < 1e-6, 'PD rate应由最终P/D混合供给计算');
      assert.ok(Math.abs(r.pd.best.conc - conc) < 1e-4, 'PD并发应由Little law重算');
    }
    for(const k of Object.keys(PAIR_FACTORS)) seenLevels[k].add(JSON.stringify(row[k]));
    byModel[row.model] = (byModel[row.model] || 0) + 1;
    byCache[row.cache] = (byCache[row.cache] || 0) + 1;
    ok++;
  }
  } finally {
    api.setObjective('concurrency');
  }
  assert.deepEqual([...new Set(errsActual)].sort(), [...EXPECTED_ERRORS].sort(), '不可行组合集合必须与快照一致');
  assert.equal(ok + cleanErrors, rows.length, '成功+不可行=全部组合');
  assert.equal(cleanErrors, rows.filter(row => row.model === 'kimi31').length + rows.filter(row => row.model !== 'kimi31' && [...EXPECTED_ERRORS].includes([row.model,row.gpu,row.wq,row.kq,row.scenario,row.pdMode,row.cache,row.tpForce,row.ppForce,row.memUtil,row.topology.join('x'),Math.min(row.nodesPerDomain,row.topology[0])].join('|'))).length, '仅允许快照不可行组合+全部不支持架构模型');
  for(const [k,vals] of Object.entries(PAIR_FACTORS)){
    for(const v of vals){
      if(k === 'model' && api.MODELS[v] && api.MODELS[v].parallel && api.MODELS[v].parallel.sglangArchSupported === false) continue;
      assert.ok(seenLevels[k].has(JSON.stringify(v)), `成功结果未覆盖 ${k}=${JSON.stringify(v)}`);
    }
  }
  for(const model of PAIR_FACTORS.model){
    if(api.MODELS[model] && api.MODELS[model].parallel && api.MODELS[model].parallel.sglangArchSupported === false) continue;
    assert.ok((byModel[model] || 0) > 0, `模型 ${model} 没有成功用例`);
  }
  for(const cache of PAIR_FACTORS.cache) assert.ok((byCache[cache] || 0) > 0, `缓存栈 ${cache} 没有成功用例`);
});

test('分布函数边界与单调性：uniform/normal/lognormal/trace，F(0)=0,F(1)=1', () => {
  const dists = ['uniform','normal','lognormal','trace'];
  for(const d of dists){
    assert.ok(Math.abs(api.kvHitFraction(0,d)) < 1e-9, `${d} F(0)=0`);
    assert.ok(Math.abs(api.kvHitFraction(1,d) - 1) < 1e-9, `${d} F(1)=1`);
    let prev = -Infinity;
    for(let i=0;i<=100;i++){
      const v = api.kvHitFraction(i/100, d);
      assert.ok(v >= prev - 1e-12, `${d} 应单调非递减`);
      prev = v;
    }
  }
  assert.ok(Math.abs(api.kvHitFraction(0.5,'lognormal') - 0.5) > 1e-3, '对数正态应不同于统一分布');
});

test('histShare边界：0%/50%/85%/接近100%且newLen=1，不崩溃且命中不越界', () => {
  const base = { gpu:'h200', gpuPerNode:8, nodes:64, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'custom', newLen:35000, outLen:700, ttftTarget:2240, tpsTarget:80,
    pdMode:'auto', g1On:true, wsHours:1, kvHitDist:'uniform', slaPct:'95' };
  for(const [hist,newLen,label] of [[0,35000,'0%'],[17500,17500,'50%'],[29750,5250,'85%'],[34999,1,'~100%']]){
    const r = h.compute({...base, histLen:hist, newLen});
    assert.ok(!r.error, `${label} 应可计算`);
    const hs = hist / (hist + newLen);
    assert.ok(Math.abs(r.kv.histShare - hs) < 1e-9, `${label} histShare`);
    assert.ok(r.effHit >= 0 && r.effHit <= hs + 1e-9, `${label} effHit边界`);
    assert.ok(!/undefined|NaN/.test(JSON.stringify(r)), `${label} 无NaN`);
  }
});

test('全量工作集参考时间上下限：0.1与72小时，C_full按秒数线性缩放', () => {
  const base = { gpu:'h200', gpuPerNode:8, nodes:64, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'coding', histLen:47600, newLen:8400, outLen:700, ttftTarget:2240, tpsTarget:80,
    pdMode:'split', g1On:true, wsHours:1, kvHitDist:'uniform', slaPct:'95', g2On:false, g25On:false, g4On:false };
  const a = h.compute(base);
  for(const ws of [0.1,72]){
    const r = h.compute({...base, wsHours:ws});
    assert.ok(r.peakModel && !r.error);
    assert.ok(Math.abs(r.peakModel.peakWindowHours - ws) < 1e-9);
    assert.ok(Math.abs(r.peakModel.TpeakSec - ws*3600) < 1e-6);
    assert.ok(Math.abs(r.peakModel.CfullCluster / a.peakModel.CfullCluster - ws) < 1e-6);
    assert.ok(!/undefined|NaN/.test(JSON.stringify(r)));
  }
});

test('零带宽/零容量不静默恢复默认：对应层关闭或失效，无NaN', () => {
  const base = { gpu:'h200', gpuPerNode:8, nodes:64, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'coding', histLen:47600, newLen:8400, outLen:700, ttftTarget:2240, tpsTarget:80,
    pdMode:'split', g1On:true, g2On:true, g25On:true, g4On:true, wsHours:1, kvHitDist:'uniform', slaPct:'95' };
  const cases = [
    ['g2GB',0,'G2'], ['pcieBW',0,'G2'], ['ddrBW',0,'G2'], ['rdmaBW',0,'G2.5'],
    ['g4Bw',0,'G3.5'], ['nodeStoreBw',0,'G3.5'], ['g4N',0,'G3.5'], ['g4CapTB',0,'G3.5']
  ];
  for(const [key,val,name] of cases){
    const r = h.compute({...base, [key]:val});
    assert.ok(!r.error);
    assert.deepEqual(collectBadNumbers(r), []);
    if(r.kv && r.kv.cache){
      const layer = r.kv.cache.layers.find(l => l.name.startsWith(name === 'G2' ? 'G2  host' : name));
      if(name === 'G2' && key === 'g2GB') assert.ok(!layer || layer.cap === 0 || layer.readBw === 0);
      else if(name === 'G2' || name === 'G2.5') assert.ok(!layer || layer.readBw === 0 || layer.writeBw === 0);
      else assert.ok(!layer || layer.cap === 0 || layer.readBw === 0 || layer.writeBw === 0);
    }
  }
});

test('缓存栈服务率单调性：默认S2000 agent下6个模型逐级启用缓存不回退', () => {
  const S = api.SCENARIOS.agent;
  const hist = Math.round(S.inLen*S.hist/100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, wq:'fp8', kq:'fp8', scenario:'agent',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen,
    ttftTarget:Math.max(1,Math.round(S.inLen*0.04)), tpsTarget:80,
    pdMode:'auto', slaPct:'95', objective:'concurrency', wsHours:1, kvHitDist:'uniform' };
  const states = [
    ['off',{g1On:false}],
    ['hbm',{g1On:true}],
    ['hbm+g2',{g1On:true,g2On:true}],
    ['hbm+g2+g25',{g1On:true,g2On:true,g25On:true}],
    ['hbm+g2+g25+g35',{g1On:true,g2On:true,g25On:true,g4On:true}]
  ];
  for(const model of PAIR_FACTORS.model){
    let prev = -Infinity, prevLabel = 'none';
    for(const [label,ov] of states){
      const r = h.compute({...base, model, ...ov});
      if(r.error) continue;
      const rate = r.usePD ? r.pd.best.rate : (r.nopd && r.nopd.tInst ? r.nopd.tInst / Math.max(1, r.cfg.inLen) : 0);
      assert.ok(rate >= prev - 1e-6, `${model}: ${label} 服务率 ${rate} < ${prevLabel} ${prev}`);
      prev = rate; prevLabel = label;
    }
  }
});

test('同一输入重复计算确定性：关键结果一致', () => {
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'agent', histLen:24500, newLen:10500, outLen:1000, ttftTarget:1400, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, wsHours:1, kvHitDist:'normal', slaPct:'95' };
  const a = h.compute(base), b = h.compute(base);
  assert.equal(a.pd.best.rate, b.pd.best.rate);
  assert.equal(a.pd.best.conc, b.pd.best.conc);
  assert.equal(a.effHit, b.effHit);
  assert.equal(a.kv.cache.coverage, b.kv.cache.coverage);
  assert.equal(a.kv.cacheEntries, b.kv.cacheEntries);
});

test('场景列表更新与负载高级：新会话比例全局默认5%且不再分场景', () => {
  assert.equal(api.SCENARIOS.coding.inLen, 129000);
  assert.equal(api.SCENARIOS.coding.hist, 96);
  assert.equal(api.SCENARIOS.coding.outLen, 200);
  assert.equal(api.SCENARIOS.agent.inLen, 110000);
  assert.equal(api.SCENARIOS.agent.hist, 94);
  assert.equal(api.SCENARIOS.agent.outLen, 300);
  for(const k of Object.keys(api.SCENARIOS)) assert.equal('fresh' in api.SCENARIOS[k], false, `${k}不应再有场景fresh`);
  const page = fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  assert.ok(/<details class="adv" id="loadAdvanced">/.test(page), '负载区有默认收起的高级选型');
  assert.ok(/id="freshSessionPct"[^>]*value="5"/.test(page), '新会话比例默认5%');
  assert.ok(page.indexOf('id="loadAdvanced"') < page.indexOf('id="freshSessionPct"'));
  h.cfg({freshSessionPct:5});
  assert.equal(api.readCfg().freshSessionPct, 5);
  h.document.getElementById('freshSessionPct').value='';
  assert.equal(api.readCfg().freshSessionPct, 5, '清空时默认回退5%');
  h.cfg({freshSessionPct:7});
  api.syncScenario();
  assert.equal(String(h.document.getElementById('freshSessionPct').value), '7', '切换场景不应覆盖高级新会话比例');
  assert.equal(h.document.getElementById('freshSessionPct').disabled, false, '高级参数不被场景锁定');
});

test('全新会话比例：等效历史/新增公式、不双重折扣、raw条目保留、p=100退化', () => {
  const base = { gpu:'h200', gpuPerNode:8, nodes:64, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'custom', histLen:40000, newLen:8000, outLen:700, ttftTarget:2240, tpsTarget:80,
    pdMode:'split', g1On:true, wsHours:1, kvHitDist:'uniform', slaPct:'95' };
  const p0 = h.compute({...base, freshSessionPct:0});
  const p10 = h.compute({...base, freshSessionPct:10});
  const p100 = h.compute({...base, freshSessionPct:100});
  assert.equal(p0.cfg.histLen, 40000, 'p=0不改变原始histLen');
  assert.ok(Math.abs(p10.cfg._rawHistLen - 40000) < 1e-9);
  assert.ok(Math.abs(p10.cfg.histLen - 0.9*40000) < 1e-6, 'H_eff=(1-p)H');
  assert.ok(Math.abs(p10.cfg.newLen - (8000 + 0.1*40000)) < 1e-6, 'N_eff=N+pH');
  assert.ok(Math.abs(p10.cfg.inLen - 48000) < 1e-9, 'I保持不变');
  assert.ok(Math.abs(p10.kv.histShare - 0.9*40000/48000) < 1e-6, '有效历史占比=(1-p)*rawHistShare');
  assert.ok(p10.effHit <= p10.kv.histShare + 1e-9, 'effHit不超有效历史上限');
  const rawH = 40000, rawShare = rawH / 48000;
  assert.ok(p10.effHit <= (1-0.1) * rawShare + 1e-9, '不双重折扣');
  assert.ok(p0.peakModel && p10.peakModel);
  assert.ok(Math.abs(p10.peakModel.CfullCluster - p0.peakModel.CfullCluster) < 1e-6, 'C_full参考池不随p缩放');
  assert.ok(Math.abs(p10.peakModel.idealRate - p0.peakModel.idealRate) < 1e-9, 'R85参考率不随p缩放');
  // cacheEntries按rawH，不按H_eff：与唯一可存容量/(rawH×kvTok)对齐
  const c10 = p10.kv.cache;
  const layerCapMax = Math.max(...c10.layers.map(l => l.cap || 0));
  // G1 only + persistent off => HBM is only enabled unique layer
  assert.ok(Math.abs(c10.cacheEntries - layerCapMax/(rawH*p10.kvTok)) < 1e-3, 'cacheEntries按rawH');
  assert.ok(p100.effHit === 0, 'p=100总命中为0');
  assert.ok(p100.kv.cacheEntries > 0 && Number.isFinite(p100.kv.cacheEntries), 'p=100缓存条数按rawH仍有限');
  assert.ok(Math.abs(p100.kv.writeTok - (48000 + 700)) < 1e-6, 'p=100 write=I+outLen');
  assert.ok(!/undefined|NaN/.test(JSON.stringify(p100)), 'p=100无NaN/undefined');
  // G1关闭时fresh不影响完全重算
  const off0 = h.compute({...base, g1On:false, freshSessionPct:0});
  const off10 = h.compute({...base, g1On:false, freshSessionPct:10});
  assert.equal(off0.nopd.concurrency, off10.nopd.concurrency);
  assert.equal(off0.effHit, 0);
});

test('新会话比例0%回到旧模型：不应用等效变换，与未含fresh字段结果一致', () => {
  const base = { gpu:'h200', gpuPerNode:8, nodes:64, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'custom', histLen:40000, newLen:8000, outLen:700, ttftTarget:2240, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:false, wsHours:2, kvHitDist:'normal', slaPct:'95' };
  const c0 = h.cfg({...base, freshSessionPct:0});
  const r0 = api.compute(c0);
  const legacy = Object.assign({}, c0);
  delete legacy.freshSessionPct;
  const r1 = api.compute(legacy);
  assert.ok(!c0._freshApplied, 'fresh=0不应用等效变换');
  assert.equal(c0.histLen, 40000, 'fresh=0保留原始histLen');
  assert.equal(c0.newLen, 8000, 'fresh=0保留原始newLen');
  assert.ok(!r0.cfg._freshApplied, '结果cfg不应有fresh变换标记');
  for(const k of ['effHit']){
    assert.ok(Math.abs(r0[k] - r1[k]) < 1e-12, `${k}应与旧模型完全一致`);
  }
  assert.equal(r0.usePD, r1.usePD);
  if(r0.usePD){
    assert.ok(Math.abs(r0.pd.best.rate - r1.pd.best.rate) < 1e-9);
    assert.ok(Math.abs(r0.pd.best.conc - r1.pd.best.conc) < 1e-9);
    assert.equal(r0.pd.best.pInstances, r1.pd.best.pInstances);
    assert.equal(r0.pd.best.dInstances, r1.pd.best.dInstances);
  } else {
    assert.equal(r0.nopd.concurrency, r1.nopd.concurrency);
    assert.equal(r0.nopd.nInst, r1.nopd.nInst);
  }
  assert.ok(Math.abs(r0.kv.cache.coverage - r1.kv.cache.coverage) < 1e-12);
  assert.ok(Math.abs(r0.kv.cacheEntries - r1.kv.cacheEntries) < 1e-9);
  assert.ok(Math.abs(r0.kv.writeTok - r1.kv.writeTok) < 1e-9);
  assert.ok(Math.abs(r0.peakModel.CfullCluster - r1.peakModel.CfullCluster) < 1e-6);
});

test('新会话比例单调性：默认S2000 coding，p↑时并发/服务率/有效命中不上升，C_full参考池不变', () => {
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'coding', histLen:123840, newLen:5160, outLen:200, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:false, g2GB:512, g25GB:2048,
    wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  let prevQ = Infinity, prevRate = Infinity, prevEff = Infinity, cfull0 = null, r85_0 = null;
  for(const p of [0,5,10,20,50,100]){
    const r = h.compute({...base, freshSessionPct:p});
    assert.ok(!r.error);
    const q = r.usePD ? r.pd.best.conc : r.nopd.concurrency;
    const rate = r.usePD ? r.pd.best.rate : (r.nopd && r.nopd.tInst ? r.nopd.tInst / Math.max(1, r.cfg.inLen) : 0);
    if(p < 100){
      assert.ok(r.peakModel, 'p<100应有peakModel');
      if(cfull0 == null){ cfull0 = r.peakModel.CfullCluster; r85_0 = r.peakModel.idealRate; }
      assert.ok(Math.abs(r.peakModel.CfullCluster - cfull0) < 1e-6, `p=${p} C_full不应变化`);
      assert.ok(Math.abs(r.peakModel.idealRate - r85_0) < 1e-9, `p=${p} R85参考率不应变化`);
    }
    assert.ok(q <= prevQ + 1e-5, `p=${p} 并发 ${q} > 上一档 ${prevQ}`);
    assert.ok(rate <= prevRate + 1e-9, `p=${p} 服务率 ${rate} > 上一档 ${prevRate}`);
    assert.ok(r.effHit <= prevEff + 1e-9, `p=${p} 命中 ${r.effHit} > 上一档 ${prevEff}`);
    prevQ = q; prevRate = rate; prevEff = r.effHit;
  }
});

function checkFreshSessionMonotonic(gpu){
  const scenarios = ['coding','agent','chat'];
  const gpn = gpu === 's2000' ? 4 : 8;
  for(const sc of scenarios){
    const S = api.SCENARIOS[sc];
    const hist = Math.round(S.inLen * S.hist / 100);
    const base = { gpu, gpuPerNode:gpn, nodes:128, nodesPerDomain:32, nvBW:gpu==='b200'?1800:900,
      rdmaBW:320, pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
      scenario:sc, histLen:hist, newLen:S.inLen-hist, outLen:S.outLen,
      ttftTarget:Math.round(S.inLen*0.04), tpsTarget:80, pdMode:'auto',
      g1On:true, g2On:true, g25On:true, g4On:false, g2GB:512, g25GB:2048,
      wsHours:2, kvHitDist:'uniform', slaPct:'95' };
    let prevRate = Infinity, prevEff = Infinity;
    api.setObjective('throughput');
    try {
      for(const p of [0,5,10,20,50,100]){
        const r = h.compute({...base, freshSessionPct:p});
        assert.ok(!r.error);
        const rate = r.usePD ? r.pd.best.rate : (r.nopd && r.nopd.tInst ? r.nopd.tInst / Math.max(1, r.cfg.inLen) : 0);
        assert.ok(rate <= prevRate + 1e-9, `${gpu}/${sc} p=${p} 服务率 ${rate} > ${prevRate}`);
        assert.ok(r.effHit <= prevEff + 1e-9, `${gpu}/${sc} p=${p} 命中 ${r.effHit} > ${prevEff}`);
        prevRate = rate; prevEff = r.effHit;
      }
    } finally { api.setObjective('concurrency'); }
  }
}
test('新会话比例服务率/命中单调性：s2000 × 3场景，p↑不回退', () => checkFreshSessionMonotonic('s2000'));
test('新会话比例服务率/命中单调性：h200 × 3场景，p↑不回退', () => checkFreshSessionMonotonic('h200'));
test('新会话比例服务率/命中单调性：b200 × 3场景，p↑不回退', () => checkFreshSessionMonotonic('b200'));

test('新会话比例写入连锁：每请求写入含fresh全量、日写入与SSD寿命公式一致', () => {
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
    histLen:123840, newLen:5160, outLen:200, ttftTarget:5160, tpsTarget:80, pdMode:'auto',
    g1On:true, g2On:true, g25On:true, g4On:false, g2GB:512, g25GB:2048,
    wsHours:2, kvHitDist:'uniform', slaPct:'95', busyFrom:10, busyTo:17, busyLoad:100, idleLoad:30 };
  for(const p of [0,5,10,20,50,90,100]){
    const r = h.compute({...base, freshSessionPct:p});
    assert.ok(!r.error);
    // 写入=平均新增(续会话N+fresh全量I)+decode输出+平均历史未命中(1-p)H*(1-coverage)
    const expectedTok = Number.isFinite(r.cfg._rawNewLen)
      ? (r.cfg._rawNewLen + (p/100)*r.cfg._rawHistLen)
        + r.cfg.outLen + (1-p/100)*r.cfg._rawHistLen*(1-r.kv.cache.coverage)
      : r.cfg.newLen + r.cfg.outLen + r.cfg.histLen*(1-r.kv.cache.coverage);
    assert.ok(Math.abs(r.kv.writeTok - expectedTok) < 1e-6, `p=${p} writeTok ${r.kv.writeTok} vs ${expectedTok}`);
    assert.ok(Math.abs(r.kv.writeBytesPerReq - r.kv.writeTok*r.kvTok) < 1e-6);
  }
  // 持久化开启：层写入、日写入、SSD寿命必须跟随同一写入量
  const base4 = {...base, g4On:true, g4CapTB:384, g4Bw:240, g4N:10, nodeStoreBw:80, dwpd:1, lifeYr:5};
  for(const p of [0,5,20,90,100]){
    const r = h.compute({...base4, freshSessionPct:p});
    assert.ok(!r.error);
    const k = r.kv;
    const pers = k.cache.layers.find(l => /G3\.5/.test(l.name));
    assert.ok(pers, '持久化层存在');
    assert.ok(Math.abs(pers.writeBytes - k.writeBytesPerReq) < 1, '持久化层写入=总每请求写入');
    assert.ok(pers.writeBytes > 0 && pers.writeMs > 0 && Number.isFinite(pers.writeMs));
    const rate = r.usePD ? r.pd.best.rate : (r.nopd.tInst * r.nopd.nInst / Math.max(1, r.cfg.inLen + r.cfg.outLen));
    const expectedDaily = rate * 86400 * k.writeBytesPerReq * r.busyIdle.weighted / 1e9;
    assert.ok(Math.abs(k.writeGBPerDay - expectedDaily) < 1e-6, `p=${p} daily ${k.writeGBPerDay} vs ${expectedDaily}`);
    const expectedLife = k.g4OnlyGB * r.cfg.dwpd * 5 / k.writeGBPerDay;
    assert.ok(Math.abs(k.lifeYr - expectedLife) < 1e-9, `p=${p} life ${k.lifeYr} vs ${expectedLife}`);
    if(p===90){
      assert.ok(Math.abs(k.writeTok - 116816) < 1e-6, 'p90每请求写入=平均新增+out');
      assert.ok(Math.abs(k.cache.coverage - 1) < 1e-9, '截图配置p90 coverage=1');
      assert.ok(Math.abs(r.effHit - 0.096) < 1e-9, 'p90有效历史=0.1*96%=9.6%');
      assert.ok(Math.abs(k.writeGBPerDay / 1000 - expectedDaily / 1000) < 1e-9, `p90日写入 ${k.writeGBPerDay/1000} TB/天应等于 rate×write×weighted`);
    }
  }
});

test('HBM内布局输出：新增可缓存历史前缀KV条数，并区分完整请求数', () => {
  h.cfg({ gpu:'h200', gpuPerNode:8, nodes:64, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'coding', histLen:47600, newLen:8400, outLen:700, ttftTarget:2240, tpsTarget:80,
    pdMode:'split', g1On:true, freshSessionPct:5 });
  api.render();
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('可缓存历史前缀KV条数（集群）'), 'HBM布局出现历史前缀KV条数');
  assert.ok(html.includes('可缓存完整请求数（按整请求KV）'), '保留/明确完整请求数');
  assert.ok(!/undefined|NaN/.test(html));
});

test('KV存储容量/带宽受限：输出区出现红色性能受限提示', () => {
  // 容量受限：HBM小于全量工作集
  h.cfg({ gpu:'h200', gpuPerNode:8, nodes:64, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'custom', histLen:5000000, newLen:2000, outLen:700, ttftTarget:200000, tpsTarget:80,
    pdMode:'split', g1On:true, freshSessionPct:0 });
  api.render();
  let html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('KV存储性能受限'), '容量受限红字提示');
  assert.ok(html.includes('容量受限：KV缓存池容量'), '容量原因');
  assert.ok(html.includes('综合命中理论上限'), '综合命中理论上限');
  assert.ok(html.includes('当前实际输入命中'), '当前实际命中');
  assert.ok(html.includes('缺口'), '缺口');
  assert.ok(html.includes('提升限制点'), '提升限制点');
  assert.ok(html.includes('增加'), '容量提升建议');
  // 写带宽受限：持久化带宽极低
  h.cfg({ gpu:'h200', gpuPerNode:8, nodes:64, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:10, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'custom', histLen:200000, newLen:2000, outLen:700, ttftTarget:8000, tpsTarget:80,
    pdMode:'split', g1On:true, g2On:true, g25On:true, g4On:true,
    nodeStoreBw:1, g4Bw:1, freshSessionPct:0 });
  api.render();
  html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('KV存储性能受限'), '带宽受限红字提示');
  assert.ok(html.includes('写带宽受限：'), '写带宽原因');
  assert.ok(html.includes('提升限制点：提高这些层写带宽'), '写带宽提升限制点');
});

test('KV受限提示示例：96%历史占比×95%续会话=91.2%理论上限，缺口红字', () => {
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  h.cfg({ gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:Math.round(S.inLen*0.04),
    tpsTarget:80, pdMode:'auto', g1On:true, g2On:false, g25On:false, g4On:false,
    freshSessionPct:5, slaPct:'95' });
  api.render();
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('KV存储性能受限'), '容量不足时应红字提示');
  assert.ok(html.includes('(1 - 新会话比例 5%) × 场景历史前缀占比 96% = 91.2%'), '理论综合命中=91.2%');
  assert.ok(html.includes('当前实际输入命中'), '显示实际命中');
  assert.ok(html.includes('缺口'), '显示命中缺口');
  assert.ok(html.includes('提升限制点'), '明确提升限制点');
});

test('KV摘要胶囊：覆盖率未达100%或总命中低于理论值时标红', () => {
  // 容量受限，覆盖率<1，理论综合命中 96%×95%=91.2%
  h.cfg({ gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
    histLen:123840, newLen:5160, outLen:200, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:false, g25On:false, g4On:false, freshSessionPct:5, slaPct:'95' });
  api.render();
  let html = h.document.getElementById('out').innerHTML;
  assert.ok(/class="pill red">历史前缀覆盖/.test(html), '历史前缀覆盖率不足应标红');
  assert.ok(/class="pill red">总输入命中/.test(html), '总输入命中低于理论值应标红');
  // 缓存容量充足时覆盖率100%、总命中达到理论值，不标红
  h.cfg({ gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'coding', histLen:123840, newLen:5160, outLen:200, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:2048,
    g4CapTB:384, g4Bw:240, g4N:10, nodeStoreBw:80, dwpd:1, lifeYr:5,
    freshSessionPct:5, wsHours:2, kvHitDist:'uniform', slaPct:'95' });
  api.render();
  html = h.document.getElementById('out').innerHTML;
  assert.ok(/class="pill">历史前缀覆盖/.test(html), '覆盖率100%不标红');
  assert.ok(/class="pill ok">总输入命中/.test(html), '总命中达到理论上限保持绿色');
});

test('持久化设备台数默认6台', () => {
  const page = fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  assert.ok(/id="g4N"[^>]*value="6"/.test(page), 'UI默认g4N=6');
  h.cfg({});
  h.document.getElementById('g4N').value='';
  assert.equal(api.readCfg().g4N, 6, '清空回退6台');
});

test('总吞吐口径：缓存容量增加→并发/服务率/有效输出/总吞吐提升', () => {
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'coding', histLen:123840, newLen:5160, outLen:200, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, nodeStoreBw:80, dwpd:1, lifeYr:5,
    freshSessionPct:5, wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  const r4 = h.compute({...base, g4N:4});
  const r5 = h.compute({...base, g4N:5});
  assert.ok(!r4.error && !r5.error);
  const q4 = r4.pd.best.conc, q5 = r5.pd.best.conc;
  const rate4 = r4.pd.best.rate, rate5 = r5.pd.best.rate;
  assert.ok(q5 > q4, `增加容量应提升并发: ${q4} -> ${q5}`);
  assert.ok(rate5 > rate4, `增加容量应提升请求率: ${rate4} -> ${rate5}`);
  assert.ok(r5.decodeTok > r4.decodeTok, '有效输出吞吐提升');
  assert.ok(r5.prefillTok >= 0 && r4.prefillTok > 0);
  assert.ok(r5.computeTok > r4.computeTok, '含命中复用的总吞吐应随容量提升');
  const served4 = rate4 * (123840 + 5160 + 200);
  const served5 = rate5 * (123840 + 5160 + 200);
  assert.ok(served5 > served4, '总服务token吞吐应随容量提升');
  assert.ok(r5.effHit > r4.effHit, '有效命中提升');
});

test('KV告警阈值30%：14.8%并发差距不再输出KV性能告警', () => {
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  h.cfg({ gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, g4N:5, nodeStoreBw:80, dwpd:1, lifeYr:5,
    freshSessionPct:5, wsHours:2, kvHitDist:'uniform', slaPct:'95' });
  api.render();
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(!html.includes('KV存储性能受限'), '并发差距约14.8% < 30%，不告警');
  const rr = api.computeAuto(api.readCfg());
  const actQ = rr.usePD ? rr.pd.best.conc : rr.nopd.concurrency;
  const fullQ = rr.peakModel.fullHitConc;
  assert.ok(actQ < fullQ - 0.5, '实际并发仍低于全命中理论并发（只是未超过30%不告警）');
});

test('指标卡片UI统一：KV指标卡与上方KPI共用同一格式/尺寸规范', () => {
  const page = fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  assert.ok(page.includes('.kv-kpi,.kpi{background:#fff;border:1px solid var(--line);border-radius:9px;padding:10px 12px;'), '共用卡片盒模型');
  assert.ok(page.includes('.kv-kpi-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));'), 'KV指标5列与上方KPI一致');
  assert.ok(!page.includes('linear-gradient(180deg,#edf3ff,#f8fbff)'), '移除KV蓝渐变大卡');
  assert.ok(page.includes('.kv-kpi .num,.kpi .v{font-family:var(--mono);font-size:20px;'), '数值字号统一20px');
  h.cfg({ gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'coding', histLen:123840, newLen:5160, outLen:200, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g4N:5, freshSessionPct:5 });
  api.render();
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('kv-kpi-grid'));
  assert.ok(!/undefined|NaN/.test(html));
});

test('G3.5设备台数推荐：经济推荐最小台数满足SLA与容量100%', async () => {
  api.setObjective('throughput');
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, g4N:5, nodeStoreBw:80, dwpd:1, lifeYr:5,
    freshSessionPct:5, wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  h.cfg({...base, g4N:5});
  await api.recommendG4N();
  const rec = Number(h.document.getElementById('g4N').value);
  assert.ok(Number.isInteger(rec) && rec >= 1 && rec < 100, `推荐台数应最小且非1000: ${rec}`);
  const rRec = h.compute({...base, g4N:rec});
  const targetRate = rRec.peakModel.fullHitRate;
  assert.ok(targetRate > 0);
  assert.ok(Math.abs(rRec.peakModel.capacityFraction - 1) < 1e-6, '推荐台数容量覆盖100%');
  assert.ok(rRec.pd.best.rate >= targetRate - 1e-3 * Math.max(1,targetRate), '推荐台数达到全命中理论服务率');
  if(rec > 0){
    const rPrev = h.compute({...base, g4N:rec - 1});
    assert.ok(!rPrev.peakModel || rPrev.peakModel.capacityFraction < 1 - 1e-5 ||
      (rPrev.usePD ? rPrev.pd.best.rate : 0) < targetRate, 'rec-1未达服务率/容量目标（最小台数）');
  }
  h.cfg({...base, g4On:false});
  api.render();
  assert.equal(h.document.getElementById('recoG4N').disabled, true, 'G4关闭时推荐按钮禁用');
  const page = fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  assert.ok(page.includes('.btn-mini:disabled,.btn-mini[disabled]{background:#f2f4f7;border-color:var(--line);color:#98a2b3;cursor:not-allowed;opacity:.65}'), '禁用推荐按钮灰色样式');
});

test('交互性能：主渲染异步分层对比占位，flushLayerCompare可同步补齐', () => {
  h.cfg({ gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'coding', histLen:123840, newLen:5160, outLen:200, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g4N:6,
    freshSessionPct:5, wsHours:2 });
  api.render();
  let html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('<div id="layerCompareSlot"></div>'), '先渲染主结果，分层对比异步占位');
  api.flushLayerCompare();
  html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('分层叠加收益对比'), 'flush后补齐分层对比');
  assert.ok(!html.includes('<div id="layerCompareSlot"></div>'), '占位已替换');
});

test('智能体场景：服务吞吐已达理论天花板时，推荐最小容量台数而不是为Q整数批次翻倍', async () => {
  const S = api.SCENARIOS.agent;
  const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'agent',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:4400, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, nodeStoreBw:80, dwpd:1, lifeYr:5,
    freshSessionPct:5, wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  const r6 = h.compute({...base, g4N:6});
  assert.ok(r6.peakModel);
  assert.ok(Math.abs(r6.pd.best.rate - r6.peakModel.fullHitRate) < 1e-6, '6台服务率已达全命中理论上限');
  h.cfg({...base, g4N:6});
  await api.recommendG4N();
  const rec = Number(h.document.getElementById('g4N').value);
  assert.equal(rec, 3, '最小容量台数3，不是为Q整数批次跳到12');
  assert.ok(rec < 12);
  h.cfg({...base, g4N:6});
  api.render();
  assert.ok(!h.document.getElementById('out').innerHTML.includes('KV存储性能受限'), '吞吐已达理论上限时不应报KV性能受限');
});

test('默认四层KV缓存全部勾选', () => {
  const page = fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  for(const id of ['g1On','g2On','g25On','g4On']){
    assert.ok(new RegExp(`<input type="checkbox" id="${id}" checked`).test(page), `${id}默认勾选`);
  }
  h.cfg({});
  const c = api.readCfg();
  assert.equal(c.g1On, true);
  assert.equal(c.g2On, true);
  assert.equal(c.g25On, true);
  assert.equal(c.g4On, true);
});

test('27B持久化候选回退仍显示SSD寿命估算；1000台不再误报写带宽/舍入红字', () => {
  api.setObjective('throughput');
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'qwen27b', wq:'bf16', kq:'bf16', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, nodeStoreBw:80, dwpd:1, lifeYr:5, freshSessionPct:5, wsHours:2,
    kvHitDist:'uniform', slaPct:'95' };
  h.cfg({...base, g4N:6});
  api.render();
  let html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('SSD 寿命'), '候选回退时仍显示SSD寿命KPI');
  assert.ok(html.includes('1.1 年'), '按配置G4容量与当前生成写入量估算1.1年');
  assert.ok(html.includes('持久化回退配置估算'));
  h.cfg({...base, g4N:1000});
  api.render();
  html = h.document.getElementById('out').innerHTML;
  assert.ok(!html.includes('KV存储性能受限'), '1000台不应误报写带宽受限');
  assert.ok(html.includes('class="pill">历史前缀覆盖 100%'), '覆盖率显示100%不应标红');
  assert.ok(html.includes('class="pill ok">总输入命中 91.2%'), '命中率到理论与值时正常绿色');
});

test('27B推荐：理论服务率受节点带宽限制不可达时，推荐最小容量台数并提示，而非1000台', async () => {
  api.setObjective('throughput');
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'qwen27b', wq:'bf16', kq:'bf16', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, g4N:6, nodeStoreBw:80, dwpd:1, lifeYr:5, freshSessionPct:5,
    wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  h.cfg(base);
  await api.recommendG4N();
  assert.equal(String(h.document.getElementById('g4N').value), '26', '含1个recurrent checkpoint后 C_full 增大，按最接近服务率推荐26台');
  const note = h.document.getElementById('g4NRecNote').textContent;
  assert.ok(note.includes('SLA达标且容量覆盖100%') && (note.includes('已达到可实现最大') || note.includes('达到可实现最大')) && note.includes('全命中理论最大'), '经济推荐说明给出SLA/容量/实现最大值（满配时注明理论最大）');
});

test('设备台数输入框随字段行控件列拉伸，支持3位以上数字且推荐按钮不挤压', () => {
  const page = fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  assert.ok(page.includes('.kv-field-row{display:grid;grid-template-columns:minmax(0,190px) minmax(0,1fr);gap:10px;align-items:center}'), '统一字段行');
  assert.ok(page.includes('.g4n-ctl input{flex:1;min-width:0}'), '台数输入随控件列拉伸');
  assert.ok(page.includes('.g4n-ctl .btn-mini{white-space:nowrap;flex-shrink:0}'), '推荐按钮不换行不收缩');
});

test('覆盖≠容量比例：qwen27b推荐26台容量比例100%且HBM直用后有效覆盖100%，KPI副标题明确区分', () => {
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'qwen27b', wq:'bf16', kq:'bf16', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, g4N:26, nodeStoreBw:80, dwpd:1, lifeYr:5, freshSessionPct:5,
    wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  const r = h.compute(base);
  assert.ok(Math.abs(r.peakModel.capacityFraction - 1) < 1e-9);
  assert.ok(Math.abs(r.kv.cache.coverage - 1) < 1e-6, 'HBM前缀直接使用，容量覆盖100%时有效覆盖100%');
  h.cfg(base); api.render();
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('容量比例 100%'), 'KPI副标题显示容量比例100%');
  assert.ok(html.includes('有效覆盖受各层份额/读回约束'));
  assert.ok(html.includes('覆盖率≠容量比例'), '帮助区分容量比例与有效覆盖');
});

test('并行形态等价类审查：每个模型config固化自检、DP/EP/TP/PP约束与推荐形态真实可部署', () => {
  const models = ['qwen38','qwen4','glm53','glm53flash','dsv41','qwen27b','kimi31'];
  const mk = (model, TP, PP, dp, epOverride) => {
    const m = api.MODELS[model];
    let ep = 0;
    if(m.experts){
      ep = Math.min(TP,64);
      while(ep > 1 && m.experts % ep !== 0) ep >>= 1;
    }
    return {TP, PP, gpus:TP*PP, epDeg: epOverride != null ? epOverride : ep, dpDeg:dp, dpa:dp>1};
  };
  // 1) config.json关键维度固化核查（不把完整组合矩阵展开为用例；每个模型只抽查约束等价类）
  for(const model of models){
    const m = api.MODELS[model];
    assert.deepEqual(api.modelConfigIssues(m), [], `${model} config固化自检`);
    const raw = JSON.parse(fs.readFileSync(path.join(__dirname,'..','model_configs',model+'.json'),'utf8'));
    const c = raw.text_config || raw;
    assert.deepEqual(m.config.architectures, raw.architectures, `${model} HF architecture固化`);
    if(m.parallel.sglangArchSupported === false){
      assert.ok(m.config.architectures.some(a => /KimiK31|KimiLinear/.test(a)), '架构不支持标记应针对Kimi31未注册架构');
    }
    assert.equal(m.config.numHiddenLayers, c.num_hidden_layers, `${model} layers`);
    assert.equal(m.config.numAttentionHeads, c.num_attention_heads, `${model} attn heads`);
    assert.equal(m.config.numKeyValueHeads, c.num_key_value_heads, `${model} kv heads`);
    assert.equal(m.config.hiddenSize, c.hidden_size, `${model} hidden`);
    if(c.intermediate_size != null) assert.equal(m.config.intermediateSize, c.intermediate_size);
    if(c.moe_intermediate_size != null) assert.equal(m.config.moeIntermediateSize, c.moe_intermediate_size);
    const ex = c.num_experts ?? c.n_routed_experts;
    if(ex != null) assert.equal(m.config.numExperts, ex, `${model} experts`);
    if(c.shared_expert_intermediate_size != null) assert.equal(m.config.sharedIntermediateSize, c.shared_expert_intermediate_size, `${model} shared expert intermediate`);
    if(c.sliding_window != null) assert.equal(!!m.config.hasSwa, true, `${model} SWA标记`);
    const topk = c.num_experts_per_tok ?? c.num_experts_per_token;
    if(topk != null) assert.equal(m.moeTopk, topk, `${model} moe topk`);
  }

  // 2) 约束等价类：valid full-DP、non-DP、uneven-PP / partial-DP，以及每模型的invalid边界
  for(const model of models){
    const m = api.MODELS[model];
    if(m.parallel.sglangArchSupported === false){
      const errs = api.shapeDeployErrors(m,mk(model,64,1,64));
      assert.ok(errs.some(x => x.includes('无法加载')), `${model} 架构不支持时必须拒绝`);
      continue;
    }
    const fullTp = model === 'qwen4' ? 16 : 64; // Qwen4 attention 16 heads, TP 上限 16
    const full = mk(model,fullTp,1,fullTp);
    assert.deepEqual(api.shapeDeployErrors(m,full), [], `${model} full DP应可部署`);
    const nonDp = mk(model,2,1,1);
    assert.deepEqual(api.shapeDeployErrors(m,nonDp), [], `${model} non-DP TP2应可部署`);
    if(m.parallel.ppSupported !== false){
      const pp = [3,5,7,11,13,16].find(p => p > 1 && p <= m.layers && m.layers % p !== 0);
      assert.ok(pp, `${model} 存在不等层PP代表`);
      assert.deepEqual(api.shapeDeployErrors(m,mk(model,2,pp,1)), [], `${model} PP${pp}不等层应可部署`);
    }
    if(m.parallel.attnDp === 'any'){
      assert.deepEqual(api.shapeDeployErrors(m,mk(model,16,1,4)), [], `${model} partial DP4应可部署`);
    } else if(m.parallel.attnDp === 'full'){
      const e = api.shapeDeployErrors(m,mk(model,16,1,4));
      assert.ok(e.some(x => x.includes('full DP')), `${model} 不允许partial DP`);
    }
    // invalid边界等价类：attention/linear heads、EP不整除专家、PP不支持
    const inv = {
      qwen38: mk('qwen38',64,1,1),      // linear key heads=16 不整除64
      qwen4: mk('qwen4',32,1,1),        // attention/linear key heads=16 不整除32
      glm53: mk('glm53',4,1,1,3),       // EP3不整除256专家
      glm53flash: mk('glm53flash',4,1,1,3),
      dsv41: mk('dsv41',4,2,4),         // PP不支持
      qwen27b: mk('qwen27b',16,1,1),    // qheads24不整除16
      kimi31: mk('kimi31',64,1,1)       // qheads96不整除64
    }[model];
    assert.ok(api.shapeDeployErrors(m,inv).length > 0, `${model} invalid边界应被拒绝`);
  }

  // PD兼容性等价类：decode PP==prefill PP或1；attention TP一侧整除另一侧
  assert.ok(api.pdParallelCompatible({TP:16,PP:2,dpDeg:4},{TP:8,PP:2,dpDeg:2}), 'PP相等可配对');
  assert.ok(api.pdParallelCompatible({TP:16,PP:2,dpDeg:4},{TP:8,PP:1,dpDeg:2}), 'decode PP1可配对');
  assert.ok(!api.pdParallelCompatible({TP:16,PP:2,dpDeg:4},{TP:8,PP:3,dpDeg:2}), 'decode PP不同且非1应拒绝');
  assert.ok(!api.pdParallelCompatible({TP:16,PP:2,dpDeg:4},{TP:8,PP:2,dpDeg:1},{config:{hasSwa:true}}), 'SWA混合+PP>1不允许不同attention TP');
  // 3) 每个模型在auto/split/PD与prefill/decode负载等价类下的推荐形态必须通过同一引擎约束校验
  const wqMap = { qwen38:['bf16','bf16'], qwen4:['bf16','bf16'], glm53:['fp8','fp8'], glm53flash:['fp8','fp8'], dsv41:['fp8','fp4'], qwen27b:['bf16','bf16'], kimi31:['fp4','fp8'] };
  api.setObjective('concurrency');
  try{
    for(const model of models){
      const [wq,kq] = wqMap[model];
      const m = api.MODELS[model];
      for(const pdMode of ['auto','split','pd']){
        for(const scenario of ['coding','math']){
          const cfg = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32,
            model, wq, kq, scenario, pdMode, slaPct:'95' };
          const r = h.compute(cfg);
          if(m.parallel.sglangArchSupported === false){
            assert.ok(r.unsupportedModel && String(r.error).includes('无法加载'), `${model} 架构不支持应拒绝推荐`);
            continue;
          }
          assert.ok(!r.error, `${model}/${pdMode}/${scenario} 应可计算`);
          const totalGpus = cfg.nodes * cfg.gpuPerNode;
          if(r.usePD){
            assert.ok(r.pd.pMix.length && r.pd.dMix.length);
            assert.ok(r.pd.best.gpusUsed <= totalGpus);
            for(const x of [...r.pd.pMix, ...r.pd.dMix]){
              assert.deepEqual(api.shapeDeployErrors(m,x.shape), [], `${model}/PD推荐 ${JSON.stringify(x.shape)} 不可部署`);
            }
            for(const p of r.pd.pMix) for(const d of r.pd.dMix){
              assert.ok(api.pdParallelCompatible(p.shape,d.shape), `${model} PD P${JSON.stringify(p.shape)}/D${JSON.stringify(d.shape)}不兼容`);
            }
          } else {
            assert.deepEqual(api.shapeDeployErrors(m,r.shape), [], `${model}/${pdMode}推荐 ${JSON.stringify(r.shape)} 不可部署`);
            assert.ok(r.nopd.nInst * r.shape.gpus <= totalGpus);
          }
          assert.ok(!/undefined|NaN/.test(JSON.stringify(r)));
        }
      }
    }
  } finally { api.setObjective('concurrency'); }
});

test('KV告警阈值：仅相对理论天花板差距超过30%才告警', () => {
  const sev = api.kvAlertSeverity;
  assert.equal(sev(69,100,0,1), 'strong', '31%缺口→告警');
  assert.equal(sev(70,100,0,1), 'none', '30%缺口→不告警');
  assert.equal(sev(80,100,0,1), 'none', '20%缺口→不告警');
  assert.equal(sev(91,100,0,1), 'none', '9%缺口→不告警');
  assert.equal(sev(0,null,0.31,1), 'strong', '命中缺口31%→告警');
  assert.equal(sev(0,null,0.30,1), 'none', '命中缺口30%→不告警');
  const page = fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  assert.ok(page.includes('ratio > 0.30 + 1e-12'), '告警阈值30%');

  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  h.cfg({ gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, g4N:6, nodeStoreBw:80, dwpd:1, lifeYr:5, freshSessionPct:5,
    wsHours:2, kvHitDist:'uniform', slaPct:'95' });
  api.render();
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(!html.includes('KV存储性能受限'), '14.8%缺口不显示KV告警');
  // 容量严重受限（命中缺口约99%）仍应强告警
  h.cfg({ gpu:'h200', gpuPerNode:8, nodes:64, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8',
    scenario:'custom', histLen:5000000, newLen:2000, outLen:700, ttftTarget:200000, tpsTarget:80,
    pdMode:'split', g1On:true, freshSessionPct:0 });
  api.render();
  assert.ok(h.document.getElementById('out').innerHTML.includes('class="alert strong"'), '严重受限仍显示强告警');
});;


test('页脚单独一行列出场景数据来源网站', () => {
  const page = fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  const m = page.match(/<footer>([\s\S]*?)<\/footer>/);
  assert.ok(m, '存在页脚');
  assert.ok(m[1].includes('场景数据来源网站：'), '页脚有场景数据来源标签');
  assert.ok(m[1].includes('https://arxiv.org/html/2612.11778v1'), '包含2612.11778场景trace来源');
  assert.ok(m[1].includes('https://arxiv.org/html/2608.00101v1'), '包含2608.00101 AI coding分位交叉参考');
  assert.ok(m[1].includes('https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon'), '包含百炼trace数据链接');
  assert.ok(/margin-top:4px[^>]*>场景数据来源网站/.test(m[1]), '来源单独一行');
});

test('KV输出新增：每token/每请求历史前缀KV容量、容量台数、带宽台数、写入量容量换算', () => {
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, g4N:6, nodeStoreBw:80, dwpd:1, lifeYr:5, freshSessionPct:5,
    wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  h.cfg(base);
  h.document.getElementById('slaPct').value='95';
  const cfg = api.readCfg();
  const r = api.computeAuto(cfg);
  const sizing = api.g4SizingInfo(r, cfg);
  assert.equal(sizing.capNeed, 5, '默认配置按容量需5台');
  assert.equal(sizing.bwNeed, 1, '按目标请求率×每请求G3.5读入量，需1台带宽');
  assert.equal(sizing.bwNote, '');
  const g4Layer=r.kv.cache.layers.find(l=>/G3\.5/.test(l.name));
  assert.ok(g4Layer && g4Layer.readBytes>0);
  assert.ok(Math.abs(sizing.bwAggregate - r.peakModel.fullHitRate*g4Layer.readBytes/1e9) < 1e-6, '聚合读带宽=目标请求率×每请求G3.5读回字节');
  assert.ok(Math.abs(sizing.bwReqPerP - sizing.bwAggregate/Math.max(1,r.pd.best.pInstances)) < 1e-6);
  api.render();
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('每token KV容量'));
  assert.ok(html.includes(`<td class="num">${api.bytes(r.kvTok)} / token</td>`), '每token KV容量展示');
  const rawH = Number.isFinite(r.cfg._rawHistLen) ? r.cfg._rawHistLen : r.cfg.histLen;
  assert.ok(html.includes('每请求历史前缀KV容量'));
  const distIdx = html.indexOf('KV命中分布');
  assert.ok(distIdx >= 0 && html.slice(distIdx, distIdx + 240).includes('<td class="num">统一分布</td>'), 'KV命中分布文本值与其他数值统一右对齐');
  assert.ok(html.includes(`<td class="num">${api.bytes(rawH * r.kvTok)}</td>`), '每请求历史前缀容量展示');
  const capIdx = html.indexOf('按容量需要G3.5台数');
  assert.ok(capIdx >= 0 && html.slice(capIdx, capIdx + 300).includes('>5 台<'), '容量台数5');
  const ssdIdx = html.indexOf('全闪持久化层');
  const bwIdx = html.indexOf('按带宽需要G3.5台数');
  assert.ok(capIdx > ssdIdx && bwIdx > ssdIdx, '容量/带宽台数两行应位于下方全闪持久化层');
  const realityEnd = html.indexOf('全闪持久化层');
  assert.ok(!html.slice(0, realityEnd).includes('按容量需要G3.5台数'), '现实工作集表不再包含容量台数行');
  assert.ok(!html.slice(0, realityEnd).includes('按带宽需要G3.5台数'), '现实工作集表不再包含带宽台数行');
  assert.ok(bwIdx >= 0 && html.slice(bwIdx, bwIdx + 500).includes('>1 台<'), '按带宽台数1');
  assert.ok(html.slice(bwIdx,bwIdx+600).includes(`每请求G3.5读回约${api.bytes(sizing.bwReqBytes)}`) && html.slice(bwIdx,bwIdx+600).includes(`聚合≈${api.fmt(sizing.bwAggregate/1000,2)} TB/s`), '带宽行显示读入量/聚合修正值');
  const wrIdx = html.indexOf('每请求写入量');
  const wrSeg = html.slice(wrIdx, wrIdx + 300);
  assert.ok(wrSeg.includes(api.bytes(r.kv.writeBytesPerReq)), '每请求写入量转容量');
  assert.ok(wrSeg.includes(`${api.fmt(r.kv.writeTok,1)} tok / 请求`), '保留token换算说明');
  // fresh比例改变时，按容量恒5台；按带宽会随P形态切换（8/3/9台）而非单调
  for(const pct of [15,25]){
    h.cfg({...base, freshSessionPct:pct, g4N:5});
    const c2 = api.readCfg();
    const r2 = api.computeAuto(c2);
    const s2 = api.g4SizingInfo(r2,c2);
    assert.equal(s2.capNeed, 5, `fresh${pct}% 按容量仍为5台`);
    assert.ok(s2.bwNeed === null || Number.isFinite(s2.bwNeed), `fresh${pct}% 按带宽为—或有限台数`);
  }
});

test('KV存储输入区统一分组：设备参数与计算节点带宽不混排、无空白半行', () => {
  const page = fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  assert.ok(!/g4n-row/.test(page), '不再使用旧拼配行');
  assert.ok(!/<div class="row two">\s*<div>.*?设备台数/.test(page), '设备台数不与节点带宽成对');
  const groups = page.match(/<div class="kv-group">/g) || [];
  assert.equal(groups.length, 4, '四组字段：G2/G2.5容量、G3.5设备、节点链路、SSD寿命');
  assert.ok(page.includes('G2 / G2.5 每计算节点缓存容量'));
  assert.ok(page.includes('G3.5 持久化存储设备'));
  assert.ok(page.includes('计算节点侧存储链路'));
  assert.ok(page.includes('SSD 写入寿命'));
  const g4Start = page.indexOf('G3.5 持久化存储设备');
  const nodeStart = page.indexOf('计算节点侧存储链路');
  const g4Seg = page.slice(g4Start, nodeStart);
  assert.ok(g4Seg.includes('id="g4CapTB"') && g4Seg.includes('id="g4Bw"') && g4Seg.includes('id="g4N"') && g4Seg.includes('id="recoG4N"'), 'G3.5设备三项同组');
  assert.ok(!g4Seg.includes('id="nodeStoreBw"'), '节点存储带宽不在设备组');
  const nodeEnd = page.indexOf('SSD 写入寿命');
  const nodeSeg = page.slice(nodeStart, nodeEnd);
  assert.ok(nodeSeg.includes('id="nodeStoreBw"'), '节点带宽单独成组');
});

test('对齐吞吐口径：首卡请求吞吐率reqs/min，平均并发在说明；无独立并发卡', () => {
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, g4N:8, nodeStoreBw:80, dwpd:1, lifeYr:5, freshSessionPct:5,
    wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  h.cfg(base);
  h.document.getElementById('slaPct').value='95';
  api.render();
  let html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('<div class="k">请求吞吐率</div>'), '首卡标题请求吞吐率');
  assert.ok(html.indexOf('<div class="k">请求吞吐率</div>') < html.indexOf('<div class="k">总吞吐量</div>'), '请求吞吐率卡在最前');
  assert.ok(!html.includes('class="kpi"><div class="k">并发请求</div>'), '不再以平均并发为主卡');
  let r=h.compute(base);
  assert.ok(html.includes(`<div class="v">${api.rpm(r.pd.best.rate,2)}<span class="u">reqs/min</span></div>`), '主值=实际请求吞吐率reqs/min');
  assert.ok(html.includes(`平均并发（满载稳态） ${api.fmt(r.pd.best.conc,1)} 条`), '说明文字中保留平均并发');
  assert.ok(html.includes(`平均停留 ${api.fmt(r.pd.best.conc/r.pd.best.rate,2)} s`), '说明文字显示平均请求停留时间');
  const page = fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  assert.ok(page.includes('.kpis{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;padding:14px 16px}'), 'KPI网格5列');
  assert.ok(!page.includes('reqs/s'), '页面不再使用reqs/s（reqs/min 含 reqs/m 子串，按 reqs/s 检查）');

  h.cfg({...base, pdMode:'split'});
  h.document.getElementById('slaPct').value='95';
  api.render();
  html = h.document.getElementById('out').innerHTML;
  r=h.compute({...base, pdMode:'split'});
  const splitRate = r.nopd.nInst * r.nopd.tInst / Math.max(1,r.cfg.inLen+r.cfg.outLen);
  assert.ok(html.includes('<div class="k">请求吞吐率</div>'), '不分离首卡请求吞吐率');
  assert.ok(html.includes(`<div class="v">${api.rpm(splitRate,2)}<span class="u">reqs/min</span></div>`), '不分离主值=请求吞吐率reqs/min');
  assert.ok(html.includes(`平均并发（满载稳态） ${api.fmt(r.nopd.concurrency,1)} 条`), '不分离说明中保留平均并发');
  assert.ok(html.includes(`平均停留 ${api.fmt(r.nopd.concurrency/splitRate,2)} s`), '不分离说明显示平均请求停留时间');
});;;

test('qwen38默认512GPU纯D未达80 tok/s时，理论三视角显示最高单流decode', () => {
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'qwen38', wq:'bf16', kq:'bf16', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, g4N:6, nodeStoreBw:80, dwpd:1, lifeYr:5, freshSessionPct:5,
    wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  h.cfg(base);
  h.document.getElementById('slaPct').value='95';
  const cfg=api.readCfg(); const r=api.computeAuto(cfg);
  assert.ok(!r.auto.pdSlaOk && !r.auto.splitSlaOk, '默认SLA确实未达');
  assert.equal(r.allD.valid, false, '无纯D形态达到decode SLA');
  assert.ok(r.allD.bestDecodePerStream > 70 && r.allD.bestDecodePerStream < 80,
    '纯D最高单流decode约74.4 tok/s，仍低于80');
  assert.equal(r.allD.bestDecodeShape.TP, 16);
  assert.equal(r.allD.bestDecodeShape.PP, 4);
  assert.ok(r.sla.tpsVal < 80, '默认PD decode未达80');
  api.render();
  const html=h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('D-only 最高单流 decode'), '理论三视角第三卡改为最高单流decode');
  assert.ok(html.includes(`<div class="num">${api.fmt(r.allD.bestDecodePerStream,1)}<span class="u">tok/s</span></div>`), '显示最高可达值');
  assert.ok(html.includes('目标 80 tok/s') && html.includes('缺口'), '显示目标与缺口');
  assert.ok(html.includes('全部重算理论地板') && html.includes('当前场景全命中理论天花板'), '另外两视角仍显示');
  assert.ok(!html.includes('<div class="cap">请求吞吐率</div>'), '不再有独立请求吞吐率卡');
  assert.ok(!html.includes('D-only理论天花板暂无可用值'), '不再显示暂无可用值');
});

test('默认目标：1M前缀60s口径为0.06ms/token；超大模型decode50，其余含Flash为80', () => {
  const sc = h.document.getElementById('scenario');
  h.cfg({ model:'glm53', scenario:'coding' });
  sc.value='coding'; api.syncScenario(); api.syncLoadInputs();
  assert.equal(Number(h.document.getElementById('ttftTarget').value), Math.round(api.SCENARIOS.coding.inLen * 0.06), 'coding默认TTFT按60s/1M');
  assert.equal(Number(h.document.getElementById('tpsTarget').value), 80, 'glm53默认decode80');
  assert.equal(api.defaultDecodeTarget('glm53flash'), 80, 'Flash默认80');
  assert.equal(api.defaultDecodeTarget('dsv41'), 80, 'DSV Flash默认80');
  assert.equal(api.defaultDecodeTarget('qwen38'), 50, '2.4T超大模型默认50');
  assert.equal(api.defaultDecodeTarget('kimi31'), 50, '2.78T超大模型默认50');
  h.document.getElementById('model').value='qwen38';
  api.syncModelWeight(); api.syncModelKv(); api.syncDecodeTarget();
  assert.equal(Number(h.document.getElementById('tpsTarget').value), 50, '切到qwen38自动填decode50');
  assert.equal(Number(h.document.getElementById('ttftTarget').value), Math.round(api.SCENARIOS.coding.inLen * 0.06), 'TTFT默认按60s/1M');
  h.document.getElementById('model').value='glm53flash';
  api.syncModelWeight(); api.syncModelKv(); api.syncDecodeTarget();
  assert.equal(Number(h.document.getElementById('tpsTarget').value), 80, '切回Flash自动填decode80');
  const page=fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  assert.ok(page.includes('const TARGET_PREFILL_TPS_RATIO = 1000 / (1e6 / 60);'), 'TTFT比例常量60s/1M');
  assert.ok(page.includes('function defaultDecodeTarget(modelKey)') && page.includes('m.total > 2000 ? TARGET_DECODE_TPS_LARGE : TARGET_DECODE_TPS'));
});

test('推荐算法：目标服务率不可达时推荐最接近台数（非退回容量最小值）', async () => {
  api.setObjective('throughput');
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, g4N:6, nodeStoreBw:1.4, dwpd:1, lifeYr:5, freshSessionPct:5,
    wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  h.cfg(base);
  await api.recommendG4N();
  const rec = Number(h.document.getElementById('g4N').value);
  const note = h.document.getElementById('g4NRecNote').textContent;
  assert.equal(rec, 5, 'satN=5时选5台最接近目标（不是退回更小容量台数）');
  assert.ok(note.includes('经济推荐最小 5 台') && note.includes('SLA达标且容量覆盖100%') && note.includes('为可实现最大') && note.includes('未找到达到全命中理论最大'), '经济推荐说明给出SLA/容量/最大实现值与不可达说明');
  assert.ok(!note.includes('已达到容量覆盖100% + 全命中理论服务率'), '目标不可达不谎称已达到');
  const r = h.compute({...base, g4N:rec});
  const full = r.peakModel.fullHitRate;
  const rate = r.usePD ? r.pd.best.rate : (r.nopd ? r.nopd.tInst * r.nopd.nInst / Math.max(1,r.cfg.inLen+r.cfg.outLen) : 0);
  assert.ok(rate < full - 1e-3 * Math.max(1, full), '该配置确实未达理论服务率');
  assert.ok(r.sla.ttftOk && r.sla.tpsOk, '推荐台数仍满足SLA');
});

test('默认SLA口径正确；TTFT单位ms，5秒=5000ms时GLM5.3可达标', () => {
  const page = fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  assert.ok(page.includes('id="ttftTarget" value="7740" min="1" max="600000" autocomplete="off"'), '默认编码TTFT=7740');
  assert.ok(page.includes('TTFT 目标 <span class="q">ms / 流</span>') && !page.includes('5秒填5000'), 'TTFT标签只保留单位ms/流，去掉括号提示');
  const S = api.SCENARIOS.coding; const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:7740, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, g4N:6, nodeStoreBw:80, dwpd:1, lifeYr:5, freshSessionPct:5,
    wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  const r = h.compute(base);
  assert.ok(r.sla.ttftOk && r.sla.tpsOk, '默认7740ms配置SLA应达标');
  assert.ok(r.sla.ttftVal <= 7740 && r.sla.tpsVal >= 80, '默认实际TTFT/decode满足目标');
  const r5 = h.compute({...base, ttftTarget:5000});
  assert.ok(r5.sla.ttftOk && r5.sla.tpsOk, 'TTFT目标设为5秒=5000ms时SLA达标（通过降低并发）');
  assert.ok(r5.sla.ttftVal <= 5000 && r5.sla.tpsVal >= 80, '5000ms目标下实际TTFT/decode满足');
  assert.ok(r5.usePD, '默认PD推荐仍可行');
});

test('未达理论最大吞吐率时输出区给出差距与限制因素，满吞吐不提示', () => {
  api.setObjective('throughput');
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:6000, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, g4N:2, nodeStoreBw:80, dwpd:1, lifeYr:5, freshSessionPct:5,
    wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  h.cfg(base); h.document.getElementById('slaPct').value='95'; api.render();
  const html=h.document.getElementById('out').innerHTML;
  const r=api.computeAuto(api.readCfg()); const rate=r.usePD?r.pd.best.rate:(r.nopd?.tInst*r.nopd?.nInst/Math.max(1,r.cfg.inLen+r.cfg.outLen)||0);
  const full=r.peakModel.fullHitRate; const gap=full-rate;
  assert.ok(gap>0.10*full, '当前配置吞吐差距>10%，触发告警');
  assert.ok(html.includes('>未达理论最大吞吐率</div>'), '显示未达到理论最大吞吐率');
  assert.ok(html.includes(`当前请求吞吐率 ${api.rpm(rate,2)} reqs/min`) && html.includes(`全命中理论最大 ${api.rpm(full,2)} reqs/min`), '显示当前与理论值(reqs/min)');
  assert.ok(html.includes(`缺口 ${api.rpm(gap,2)} reqs/min`), '显示缺口reqs/min');
  assert.ok(html.includes('限制因素：') && html.includes('P侧受限'), '指出P侧受限');
  assert.ok(html.includes('KV读回：G3.5') || html.includes('G3.5持久化存储'), '指出KV读回');
  // 默认5台达到全命中吞吐时不应出现该提示
  h.cfg({...base, ttftTarget:7740, g4N:5}); api.render();
  assert.ok(!h.document.getElementById('out').innerHTML.includes('>未达理论最大吞吐率</div>'), '达到理论最大吞吐率时不提示');
});

test('全局P95混合批次：TTFT6000下10台G4（80%带宽折算）达到理论全命中吞吐且B可为小数', () => {
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:6000, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, g4N:10, nodeStoreBw:80, dwpd:1, lifeYr:5, freshSessionPct:5,
    wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  h.cfg(base); h.document.getElementById('slaPct').value='95'; api.render();
  const r=api.computeAuto(api.readCfg());
  assert.ok(r.usePD && r.pd.pSlaOk && r.sla.ttftOk && r.sla.tpsOk, '混合批次SLA达标');
  assert.ok(r.pd.pConc > 7 && r.pd.pConc < 8, `B应为小数: ${r.pd.pConc}`);
  assert.ok(r.pd.pConc <= r.pd.pSlots + 1e-9, '小数B不超过HBM槽位');
  assert.ok(r.pd.pTtftQ <= 6000, '全局P95 TTFT≤6000ms');
  assert.ok(r.pd.best.rate >= r.peakModel.fullHitRate - 1e-3 * Math.max(1,r.peakModel.fullHitRate), '7台达到理论最大请求吞吐率');
  assert.ok(Math.abs(r.pd.best.conc / (r.pd.best.rate * 1)) > 0 && r.pd.best.conc % 1 !== 0, '平均并发可为小数');
  const html=h.document.getElementById('out').innerHTML;
  assert.ok(!html.includes('>未达理论最大吞吐率</div>'), '达到理论最大吞吐率时不告警');
  // ttftQueue混合分位：整数7的P95取第7条；7.368约等于阈值仍取7；7.5超过5%请求落第8条，取8
  assert.equal(api.ttftQueueMs(1000, 7, '95'), 7000);
  assert.equal(api.ttftQueueMs(1000, 7.3684, '95'), 7000);
  assert.equal(api.ttftQueueMs(1000, 7.5, '95'), 8000);
});

test('ttftQueueMs小数混合分布：全分位表驱动与整数退化', () => {
  // 独立按权重CDF核对 P50/P75/P95/P99/mean（B=7.5：低批权重0.5，高批1/1.5；每请求低批0.5/B，高批0.5/B）
  assert.equal(api.ttftQueueMs(1000, 7, '50'), 4000);
  assert.equal(api.ttftQueueMs(1000, 7, '95'), 7000);
  assert.equal(api.ttftQueueMs(1000, 7, '99'), 7000);
  assert.equal(api.ttftQueueMs(1000, 7, 'mean'), 4000);
  assert.equal(api.ttftQueueMs(1000, 7.5, '50'), 4000);
  assert.equal(api.ttftQueueMs(1000, 7.5, '75'), 6000);
  assert.equal(api.ttftQueueMs(1000, 7.5, '95'), 8000);
  assert.equal(api.ttftQueueMs(1000, 7.5, '99'), 8000);
  assert.ok(Math.abs(api.ttftQueueMs(1000, 7.5, 'mean') - 1000 * (3.5 * 4 + 4 * 4.5) / 7.5) < 1e-6);
  assert.equal(api.ttftQueueMs(1000, 7.3684, '95'), 7000);
  // 各分位求解路径均允许小数B（或受slots/解码约束的整数上限），且均满足SLA
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:6000, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, g4N:10, nodeStoreBw:80, dwpd:1, lifeYr:5, freshSessionPct:5,
    wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  for(const q of ['50','75','95','99','mean']){
    h.cfg({...base, slaPct:q});
    const r=h.compute({...base, slaPct:q});
    assert.ok(!r.error && r.pd && r.pd.pSlaOk, `q=${q} SLA应达标`);
    assert.ok(r.pd.pConc >= 1 && r.pd.pConc <= r.pd.pSlots + 1e-9, `q=${q} B不超过槽位`);
    if(q === '75' || q === '95') assert.notEqual(r.pd.pConc, Math.round(r.pd.pConc), `q=${q} 应为小数B而非固定整数`);
    assert.ok(r.pd.pTtftQ <= 6000 + 1e-6, `q=${q} P Q≤6000`);
  }
});

test('推荐按钮进度条：计算期间显示、完成后隐藏并恢复按钮', async () => {
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, g4N:5, nodeStoreBw:80, dwpd:1, lifeYr:5, freshSessionPct:5,
    wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  h.cfg(base);
  const page = fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  assert.ok(page.includes('id="g4Progress"') && page.includes('g4-progress-track') && page.includes('g4-progress-fill'), '页面含进度条结构/CSS');
  const p = api.recommendG4N();
  assert.equal(h.document.getElementById('g4Progress').hidden, false, '计算开始即显示进度条');
  assert.ok(h.document.getElementById('g4ProgressText').textContent.includes('推荐计算') || h.document.getElementById('g4ProgressText').textContent.includes('候选') || h.document.getElementById('g4ProgressText').textContent.includes('定位') || h.document.getElementById('g4ProgressText').textContent.includes('准备'), '显示进度文字');
  assert.equal(h.document.getElementById('recoG4N').disabled, true, '计算期间按钮禁用');
  await p;
  assert.equal(h.document.getElementById('g4Progress').hidden, true, '完成后隐藏进度条');
  assert.equal(h.document.getElementById('recoG4N').disabled, false, '完成后恢复按钮');
  assert.ok(h.document.getElementById('g4ProgressText').textContent.includes('推荐完成'), '完成文字');
});

;


test('G3.5全闪设备带宽按80%有效折算：带宽台数与缓存带宽均用有效值', () => {
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'glm53', wq:'fp8', kq:'fp8', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:6000, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, g4N:10, nodeStoreBw:80, dwpd:1, lifeYr:5, freshSessionPct:5,
    wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  h.cfg(base); h.document.getElementById('slaPct').value='95'; api.render();
  const cfg=api.readCfg(); const r=api.computeAuto(cfg); const sizing=api.g4SizingInfo(r,cfg);
  assert.equal(api.CAL.g4BwEff, 0.8, '有效带宽折算系数80%');
  assert.equal(sizing.bwEffDeviceBw, 192, '240GB/s物理带宽→192GB/s有效带宽');
  assert.equal(sizing.bwNeed, Math.ceil(sizing.bwAggregate / 192), '带宽台数按有效单设备带宽计算');
  const g4=r.kv.cache.layers.find(l=>/G3\.5/.test(l.name));
  assert.ok(g4 && g4.readBw <= 240 * 0.8 * 1e9 * 1e-9 * 1e9, 'G4有效读带宽不超过物理240×80%');
  const html=h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('单设备有效带宽 192 GB/s（输入 240×80%）'), '带宽行显示有效带宽及折算');
  const page=fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  assert.ok(page.includes('g4BwEff: 0.8'), '模型常量记录80%效率');
});

test('分层叠加收益表：主行改为请求吞吐率reqs/min，加载更多KV层吞吐不下降', () => {
  h.cfg({});
  api.render();
  api.flushLayerCompare();
  const html=h.document.getElementById('out').innerHTML;
  const i=html.indexOf('分层叠加收益对比');
  const seg=html.slice(i,i+4000);
  assert.ok(seg.includes('请求吞吐率 reqs/min'), '主行显示请求吞吐率');
  assert.ok(seg.includes('请求吞吐率相对重算'), '相对收益按请求吞吐率');
  assert.ok(!seg.includes('最大在途请求数'), '不再以平均并发作为主收益行');
  const cfg=api.readCfg();
  const states=[{label:'重算',kvOn:false,g2On:false,g25On:false,g4On:false},
    {label:'仅HBM',kvOn:true,g2On:false,g25On:false,g4On:false},
    {label:'HBM+G2',kvOn:true,g2On:true,g25On:false,g4On:false},
    {label:'HBM+G2+G2.5',kvOn:true,g2On:true,g25On:true,g4On:false},
    {label:'全部',kvOn:true,g2On:true,g25On:true,g4On:true}];
  let prev=null;
  for(const st of states){
    const r=api.computeAuto({...cfg,...st});
    const rate=r.usePD?r.pd.best.rate:(r.nopd.tInst*r.nopd.nInst/Math.max(1,r.cfg.inLen+r.cfg.outLen));
    if(prev!=null) assert.ok(rate >= prev - 1e-6, `${st.label}请求吞吐率不得低于前一层: ${rate} < ${prev}`);
    prev=rate;
  }
});

test('页面刷新自动执行推荐：真实默认参数（nvBW900/fresh5）自动推荐5台', async () => {
  api.setObjective('throughput');
  const page=fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  assert.ok(page.includes('setTimeout(() => { Promise.resolve(recommendG4N()).catch(() => {}); }, 0)'), 'init中自动触发一次推荐');
  assert.ok(page.includes('刷新页面后按当前默认参数执行一次推荐'), '注释说明刷新推荐');
  h.cfg({gpu:'s2000',gpuPerNode:4,nodes:128,nodesPerDomain:32,nvBW:900,rdmaBW:320,pcieBW:120,ddrBW:960,memUtil:90,
    model:'glm53',wq:'fp8',kq:'fp8',scenario:'coding',g2GB:384,g25GB:640,g4CapTB:384,g4Bw:240,g4N:6,
    nodeStoreBw:80,dwpd:1,lifeYr:5,wsHours:2,freshSessionPct:5,kvHitDist:'uniform',ttftTarget:7740,tpsTarget:80,
    pdMode:'auto',g1On:true,g2On:true,g25On:true,g4On:true});
  h.document.getElementById('scenario').value='coding';
  h.document.getElementById('slaPct').value='95';
  api.syncScenario();
  const cfg=api.readCfg();
  assert.equal(cfg.g4N,6,'初始输入框仍先填6，推荐异步覆盖');
  await api.recommendG4N();
  const rec=Number(h.document.getElementById('g4N').value);
  assert.notEqual(rec,6,'默认参数下不固定为6');
  assert.equal(rec,5,'真实默认参数自动推荐5台');
  const note=h.document.getElementById('g4NRecNote').textContent;
  assert.ok(note.includes('推荐最小 5 台：SLA达标') && !note.includes('容量需') && !note.includes('聚合带宽需'), '推荐说明只给SLA与最大请求吞吐率，不单独解释容量/带宽');
  const html=h.document.getElementById('out').innerHTML;
  const recRow=html.indexOf('推荐最小G3.5台数（经济推荐）');
  assert.ok(recRow>=0 && html.slice(recRow, recRow+500).includes('>5 台<'), '输出区经济推荐行与推荐按钮对齐');
  assert.ok(html.slice(recRow,recRow+700).includes('SLA达标、容量覆盖100%下按每台G4请求吞吐最优的最小台数'), '经济行说明SLA/容量/每台G4吞吐最优');
});

test('推荐读取当前SLA分位：P99结果与输出综合行匹配；推荐中途改参数丢弃旧结果', async () => {
  h.cfg({gpu:'s2000',gpuPerNode:4,nodes:128,nodesPerDomain:32,nvBW:900,rdmaBW:320,pcieBW:120,ddrBW:960,memUtil:90,
    model:'glm53',wq:'fp8',kq:'fp8',scenario:'coding',g2GB:384,g25GB:640,g4CapTB:384,g4Bw:240,g4N:6,
    nodeStoreBw:80,dwpd:1,lifeYr:5,wsHours:2,freshSessionPct:5,kvHitDist:'uniform',ttftTarget:7740,tpsTarget:80,
    pdMode:'auto',g1On:true,g2On:true,g25On:true,g4On:true});
  h.document.getElementById('scenario').value='coding';
  h.document.getElementById('slaPct').value='99';
  api.syncScenario();
  await api.recommendG4N();
  const rec=Number(h.document.getElementById('g4N').value);
  assert.ok(rec>=1 && rec<=1000);
  const html=h.document.getElementById('out').innerHTML;
  const row=html.indexOf('推荐最小G3.5台数（经济推荐）');
  assert.ok(row>=0 && html.slice(row,row+500).includes(`>${rec} 台<`), 'P99推荐后经济推荐行台数与推荐按钮一致');
  // 中途改参数：旧答案不得写回
  h.cfg({gpu:'s2000',gpuPerNode:4});
  h.document.getElementById('scenario').value='coding';
  api.syncScenario();
  h.document.getElementById('slaPct').value='95';
  h.document.getElementById('g4N').value='6';
  const p=api.recommendG4N();
  h.document.getElementById('ttftTarget').value='5600';
  await p;
  assert.equal(h.document.getElementById('g4N').value,'6','参数变化后保留原输入，不写回旧推荐答案');
  const note=h.document.getElementById('g4NRecNote').textContent;
  assert.ok(note.includes('参数已变化') && note.includes('已丢弃'), '显示推荐期间参数变化提示');
});

test('用户反馈修复：跨午夜忙时窗口、PP/TP覆盖提示、每实例在途标签与输入clamp提示', () => {
  // 跨午夜 20:00→05:00 =9h，不应清零
  h.cfg({gpu:'s2000',gpuPerNode:4,busyFrom:20,busyTo:5,busyLoad:100,idleLoad:30});
  h.document.getElementById('scenario').value='coding';
  api.syncScenario();
  const r=api.computeAuto(api.readCfg());
  assert.ok(r && !r.error);
  assert.equal(r.busyIdle.busyHours,9,'20→5跨午夜应9小时');
  assert.ok(Math.abs(r.busyIdle.weighted - (9*100+15*30)/24/100)<1e-9,'日均加权按跨午夜权重');
  // PP不等层支持与非法覆盖原因
  const page=fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  assert.ok(page.includes('1≤PP≤层数') && !page.includes('1≤PP≤层数，允许不等层') && !page.includes('0=自动；需整除层数'),'PP覆盖标签去掉允许不等层，避免贴边');
  h.cfg({gpu:'s2000',gpuPerNode:4,ppForce:5});
  h.document.getElementById('scenario').value='coding'; api.syncScenario();
  const pp5=api.computeAuto(api.readCfg());
  assert.ok(!pp5.error && pp5.shape.PP===5,'PP5合法（SGLang允许不等层）');
  h.cfg({gpu:'s2000',gpuPerNode:4,ppForce:79});
  h.document.getElementById('scenario').value='coding'; api.syncScenario();
  const badPP=api.computeAuto(api.readCfg());
  assert.ok(badPP.error && badPP.error.includes('超过模型层数'),'PP79给明确层数错误');
  h.cfg({gpu:'s2000',gpuPerNode:4,tpForce:3});
  h.document.getElementById('scenario').value='coding'; api.syncScenario();
  const badTP=api.computeAuto(api.readCfg());
  assert.ok(badTP.error && badTP.error.includes('2的幂'),'TP3给明确2的幂错误');
  // 术语：底部每实例口径标注
  h.cfg({});
  api.render();
  let html=h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('每实例平均在途'),'底部标明每实例平均在途');
  assert.ok(!html.includes('平均在途 ${fmt(r.inflightPerInst') && !html.includes('平均在途 <'),'不再混淆集群平均并发与每实例在途');
  // 越界输入clamp提示
  h.cfg({dwpd:0});
  api.render();
  html=h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('输入校正') && html.includes('DWPD 输入 0') && html.includes('本页按 0.1 计算'),'DWPD0显示clamp提示');
  h.cfg({wsHours:0});
  api.render();
  html=h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('全量工作集参考时间h 输入 0') && html.includes('本页按 0.1 计算'),'wsHours0显示clamp提示');
});

test('用户反馈修复：SSD额定写入量按容量×DWPD×目标寿命计算而非容量', () => {
  h.cfg({gpu:'s2000',gpuPerNode:4,g4N:5,g4CapTB:384,dwpd:1,lifeYr:5});
  const cfg=api.readCfg(); api.render();
  const html=h.document.getElementById('out').innerHTML;
  const g4GB=cfg.g4CapTB*1000*cfg.g4N; // GB capacity
  const rated=g4GB*cfg.dwpd*api.CAL.ssdLifeYr;
  assert.ok(html.includes(`SSD 额定写入量（容量×DWPD×${api.CAL.ssdLifeYr}年）`),'额定写入量标签含计算口径');
  assert.ok(html.includes(`>${api.fmt(rated,0)} GB<`),'值=容量×DWPD×5年，不是容量');
  assert.ok(!html.includes(`>${api.fmt(g4GB,0)} GB<`),'不再把容量当额定写入量');
});


test('吞吐仅略低于理想天花板（0.75%）不显示未达理论最大告警；理论口径说明零读回上界', () => {
  const base={gpu:'bw1100',gpuPerNode:4,nodes:256,nodesPerDomain:32,nvBW:900,rdmaBW:320,pcieBW:120,ddrBW:960,memUtil:90,model:'glm53',wq:'fp8',kq:'fp8',scenario:'coding',g2GB:384,g25GB:640,ttftTarget:7740,tpsTarget:80,pdMode:'auto',g1On:true,g2On:true,g25On:true,g4On:true,g4Bw:240,g4CapTB:384,g4N:4,nodeStoreBw:80,dwpd:1,lifeYr:5,freshSessionPct:5,wsHours:2,kvHitDist:'uniform',slaPct:'95'};
  h.cfg(base); h.document.getElementById('scenario').value='coding'; h.document.getElementById('slaPct').value='95'; api.syncScenario();
  const htmlBefore=h.document.getElementById('out').innerHTML;
  api.render();
  const html=h.document.getElementById('out').innerHTML;
  const r=api.computeAuto(api.readCfg()); const rate=r.usePD?r.pd.best.rate:(r.nopd.tInst*r.nopd.nInst/Math.max(1,r.cfg.inLen+r.cfg.outLen));
  const full=r.peakModel.fullHitRate; const gap=full-rate;
  assert.ok(gap>0 && gap<0.10*full, `差距${(gap/full*100).toFixed(2)}%应小于10%`);
  assert.ok(!html.includes('>未达理论最大吞吐率</div>'), '小差距不输出未达理论最大告警');
  assert.ok(html.includes('理论天花板口径：') && html.includes('KV读回耗时为0'), '理论说明注明零读回理想上界');
  assert.ok(html.includes('仅当差距显著（>10%）或SLA未达时才提示'));
});

test('默认参数经济推荐随节点规模单调：64节点3台、128节点5台', async () => {
  api.setObjective('throughput');
  for(const [nodes, expect] of [[64,3],[128,5]]){
    h.cfg({gpu:'s2000',gpuPerNode:4,nodes,nodesPerDomain:32,nvBW:900,rdmaBW:320,pcieBW:120,ddrBW:960,memUtil:90,
      model:'glm53',wq:'fp8',kq:'fp8',scenario:'coding',g2GB:384,g25GB:640,g4CapTB:384,g4Bw:240,g4N:6,
      nodeStoreBw:80,dwpd:1,lifeYr:5,wsHours:2,freshSessionPct:5,kvHitDist:'uniform',ttftTarget:7740,tpsTarget:80,
      pdMode:'auto',g1On:true,g2On:true,g25On:true,g4On:true});
    h.document.getElementById('scenario').value='coding';
    h.document.getElementById('slaPct').value='95';
    api.syncScenario();
    await api.recommendG4N();
    const rec=Number(h.document.getElementById('g4N').value);
    assert.equal(rec,expect,`${nodes}节点默认真实参数经济推荐${expect}台，不应出现反直觉倒挂`);
    const note=h.document.getElementById('g4NRecNote').textContent;
    assert.ok(note.includes('SLA达标且容量覆盖100%') && !note.includes('容量需'), '经济推荐说明简洁');
  }
});

test('输出区展示满足SLA的最大在途条数，且推荐卡不再出现B术语', () => {
  const base={gpu:'s2000',gpuPerNode:4,nodes:128,nodesPerDomain:32,nvBW:900,rdmaBW:320,pcieBW:120,ddrBW:960,memUtil:90,model:'glm53',wq:'fp8',kq:'fp8',scenario:'coding',g2GB:384,g25GB:640,g4CapTB:384,g4Bw:240,g4N:5,nodeStoreBw:80,dwpd:1,lifeYr:5,wsHours:2,freshSessionPct:5,kvHitDist:'uniform',ttftTarget:7740,tpsTarget:80,pdMode:'auto',g1On:true,g2On:true,g25On:true,g4On:true};
  h.cfg(base);h.document.getElementById('scenario').value='coding';h.document.getElementById('slaPct').value='95';api.syncScenario();api.render();
  const r=api.computeAuto(api.readCfg());
  const pMax=r.pd.pMix.reduce((a,x)=>a+x.n*Math.ceil(x.conc),0);
  const dMax=r.pd.dMix.reduce((a,x)=>a+x.n*x.conc,0);
  const html=h.document.getElementById('out').innerHTML;
  assert.ok(html.includes(`最大在途 ${api.fmt(pMax+dMax,0)} 条`),'KPI说明显示最大在途');
  assert.ok(html.includes('满足SLA的最大在途请求') && html.includes(`P ${pMax} 条 + D ${dMax} 条`),'HBM布局表显示最大在途构成');
  assert.ok(html.includes(`>${api.fmt(pMax+dMax,0)} 条<`),'最大在途总数一致');
  assert.ok(!html.includes('完整输入·B=1基准'),'推荐卡不再显示B基准术语');
  assert.ok(!html.includes('下一档B=') && !html.includes('小数B为时间混合'),'告警不再出现B术语');
});

test('GPU型号含 NVIDIA A100 SXM 40GB 官方规格；自定义GPU可编辑算力/显存参数', () => {
  // NVIDIA 官方 A100 40GB SXM 规格：BF16 稠密 312 TFLOPS、40GB HBM2、1,555 GB/s、NVLink 600 GB/s，无 FP8/FP4
  const a = api.GPUS.a100;
  assert.equal(a.n, 'NVIDIA A100 SXM 40GB');
  assert.equal(a.bf16, 312);
  assert.equal(a.mem, 40);
  assert.equal(a.bw, 1555);
  assert.equal(a.nv, 600);
  assert.equal(a.fp4, null);
  assert.equal(a.fp8, null);
  api.renderGPU(api.GPUS.a100);
  let gh = h.document.getElementById('gpuSpec').innerHTML;
  assert.ok(gh.includes('1.56 TB/s') && gh.includes('312 TF'), 'A100 卡片显示 312 TF / 1.56 TB/s');
  // 自定义型号：卡片必须提供可编辑输入，而不是只读的 S2000 默认值
  api.renderGPU(api.GPUS.custom);
  gh = h.document.getElementById('gpuSpec').innerHTML;
  for(const id of ['gpuFp4','gpuFp8','gpuBf16','gpuMem','gpuBw']){
    assert.ok(gh.includes(`id="${id}"`) && gh.includes(`<input type="number" id="${id}"`), `自定义 GPU 可编辑 ${id}`);
  }
  // 手改 BF16 算力真实参与计算
  const base = { gpu:'custom', gpuFp4:0, gpuFp8:0, gpuBf16:665, gpuMem:144, gpuBw:3400,
                 wq:'bf16', kq:'fp8', model:'glm53', scenario:'coding' };
  h.cfg(base);
  const r1 = api.compute(api.readCfg());
  h.cfg({...base, gpuBf16:1330});
  const r2 = api.compute(api.readCfg());
  assert.equal(r2.g.bf16, 1330, '自定义 BF16 算力生效');
  assert.equal(r2.tier.flops, 1330, '算力档位使用手改值');
  const agg1 = (r1.nopd?.tInst || 0) * (r1.nopd?.nInst || 0) + (r1.usePD ? r1.computeTok : 0);
  const agg2 = (r2.nopd?.tInst || 0) * (r2.nopd?.nInst || 0) + (r2.usePD ? r2.computeTok : 0);
  assert.ok(agg2 > agg1, '提高 BF16 算力应提高聚合服务能力');
  // 显存容量与显存带宽也真实生效
  h.cfg({...base, gpuMem:288, gpuBw:6800});
  const r3 = api.compute(api.readCfg());
  assert.equal(r3.g.mem, 288, '自定义显存容量生效');
  assert.equal(r3.g.bw, 6800, '自定义显存带宽生效');
  // 无效自定义参数：明确提示而不是按 S2000 默认继续算
  h.cfg({...base, gpuBf16:0});
  api.render();
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('自定义 GPU 参数无效') && html.includes('BF16 算力'), 'BF16=0 给出明确参数无效提示');
  h.cfg({...base, gpuMem:0});
  api.render();
  assert.ok(h.document.getElementById('out').innerHTML.includes('自定义 GPU 参数无效'), '显存=0 给出参数无效提示');
});

test('混合线性模型缓存前缀容量计入 1 个 recurrent checkpoint；纯注意力模型不变', () => {
  // Qwen3.8-27B coding 场景：每条缓存前缀应含 fixedStateBytesOf（1 个 checkpoint，不是 5 个运行槽）
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'s2000', gpuPerNode:4, nodes:128, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'qwen27b', wq:'bf16', kq:'bf16', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:5160, tpsTarget:80,
    pdMode:'auto', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:512, g25GB:1024,
    g4CapTB:384, g4Bw:240, g4N:26, nodeStoreBw:80, dwpd:1, lifeYr:5, freshSessionPct:5,
    wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  const r = h.compute(base);
  const m = api.MODELS.qwen27b;
  const cp = api.fixedStateBytesOf(m);
  assert.equal(cp, 153944064, 'Qwen3.8-27B 单个 checkpoint = conv+recurrent FP32');
  assert.equal(r.peakModel.checkpointBytes, cp, 'peakModel 暴露 checkpoint 字节');
  const rawHist = r.cfg._rawHistLen ?? r.cfg.histLen;
  const expEntry = rawHist * r.kvTok + cp;
  assert.ok(Math.abs(r.peakModel.CfullCluster - r.peakModel.idealPeakRequests * expEntry) < 1e-3 * r.peakModel.CfullCluster,
    'C_full 每条工作集前缀 = histLen×kvTok + 1 checkpoint');
  // 可存条数也按含 checkpoint 的条目大小
  const layers = r.kv.cache.layers;
  const pers = layers.find(l => /G3\.5/.test(l.name));
  const uniqueCap = pers ? pers.cap : Math.max(...layers.map(l => l.cap));
  assert.ok(Math.abs(r.kv.cache.cacheEntries - uniqueCap / expEntry) < 1e-6, 'cacheEntries 按 KV+checkpoint 条目计');
  // GLM-5.3 无线性状态：checkpoint=0，C_full 仍是纯 KV
  const g = h.compute({...base, model:'glm53', wq:'fp8', kq:'fp8', g2GB:384, g25GB:640});
  assert.equal(g.peakModel.checkpointBytes, 0);
  assert.ok(Math.abs(g.peakModel.CfullCluster - g.peakModel.idealPeakRequests * g.peakModel.histBytes) < 1e-3 * g.peakModel.CfullCluster);
});

test('SGLang 状态槽：PP=1 为 5 槽、PP>1 为 4 槽（按形态生效）', () => {
  const base = { gpu:'rt4090', gpuPerNode:4, nodes:1, nodesPerDomain:1, nvBW:30, rdmaBW:32,
    memUtil:60, model:'qwen27b', wq:'int4', kq:'fp8', histLen:0, newLen:56000, outLen:700,
    scenario:'custom', pdMode:'split', ttftTarget:100000, tpsTarget:80 };
  h.cfg({...base, ppForce:2, tpForce:2});
  const r2 = h.compute({...base, ppForce:2, tpForce:2});
  assert.ok(!r2.error);
  assert.ok(r2.nopd && r2.nopd.shape.PP === 2);
  assert.equal(r2.mambaSlots, 4, 'PP>1 overlap 关闭，取 4 槽');
  h.cfg({...base, ppForce:1, tpForce:4});
  const r1 = h.compute({...base, ppForce:1, tpForce:4});
  assert.equal(r1.mambaSlots, 5, 'PP=1 默认 5 槽');
  assert.equal(r1.fixedReqBytes, 769720320);
  assert.equal(r2.fixedReqBytes, 4 * 153944064, 'PP>1 每请求固定状态 = 4×单槽');
});

test('选择GPU自动填入SCALE-UP/NVLink带宽；GPU算力含INT8/INT4规格', () => {
  // 选择型号时 nvBW 跟随 GPU.nv
  h.cfg({ gpu:'a100' });
  api.syncGpuNvBw();
  assert.equal(h.document.getElementById('nvBW').value, '600', 'A100 SXM 40GB NVLink 600 GB/s');
  h.cfg({ gpu:'h200' });
  api.syncGpuNvBw();
  assert.equal(h.document.getElementById('nvBW').value, '900');
  h.cfg({ gpu:'b200' });
  api.syncGpuNvBw();
  assert.equal(h.document.getElementById('nvBW').value, '1800');
  h.cfg({ gpu:'rt4090' });
  api.syncGpuPcieBw();
  api.syncGpuNvBw();
  assert.equal(h.document.getElementById('nvBW').value, '32', '4090 无 NVLink，SCALE-UP 取 PCIe 4.0 x16 带宽 32 GB/s');
  assert.equal(h.document.getElementById('pcieBW').value, '32', '选择 4090 时 PCIe 带宽默认填 32 GB/s');
  assert.equal(api.GPUS.rt4090.mem, 48, 'RTX 4090 为 48GB 魔改版');
  assert.equal(api.GPUS.rt4090.bw, 1008, '其余规格同公版 4090');
  assert.equal(api.GPUS.rt4090.nvLink, false, '4090 无 NVLink');
  // 页面 change 监听器与 init 均调用同步函数
  const page=fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
  assert.ok(page.includes('function syncGpuNvBw(g){'));
  assert.ok(page.includes('$("gpu").addEventListener("change", () => {\n    const g = GPUS[$("gpu").value];\n    syncGpuPcieBw(g);\n    syncGpuNvBw(g);'));
  assert.ok(page.includes('fillSelects();\n  syncGpuNvBw();'));
  assert.ok(page.includes('$("pcieBW").addEventListener("input", syncPcieToNvBw);'), 'PCIe 带宽输入变化时同步 4090 的 SCALE-UP 带宽');
  // 4090：用户改 PCIe 带宽后 SCALE-UP 跟随；有 NVLink 的卡不跟随 PCIe
  h.cfg({ gpu:'rt4090', pcieBW:28 });
  api.syncPcieToNvBw();
  assert.equal(h.document.getElementById('nvBW').value, '28', '4090 的 SCALE-UP 带宽取 PCIe 带宽输入');
  // 切回有 NVLink 的卡：恢复进入 4090 前的 PCIe 带宽，不残留 4090 的 32/28
  h.cfg({ gpu:'h200', pcieBW:28 });
  api.syncGpuPcieBw();
  api.syncGpuNvBw();
  assert.equal(h.document.getElementById('pcieBW').value, '120', '切回 H200 时恢复原 PCIe 带宽，不残留 4090 值');
  assert.equal(h.document.getElementById('nvBW').value, '900', 'H200 仍用 NVLink 900 GB/s');
  // 官方INT8稠密TOPS
  assert.equal(api.GPUS.h200.int8, 1979);
  assert.equal(api.GPUS.h100.int8, 1979);
  assert.equal(api.GPUS.b200.int8, 4500);
  assert.equal(api.GPUS.b300.int8, 153.5);
  assert.equal(api.GPUS.a100.int8, 624);
  assert.equal(api.GPUS.rt4090.int8, 660.6);
  assert.equal(api.GPUS.a100.int4, null, 'A100 官方规格表未列 INT4 稠密 TOPS');
  assert.equal(api.GPUS.h200.int4, null);
  // 规格卡片显示 INT8/INT4
  api.renderGPU(api.GPUS.a100);
  let gh=h.document.getElementById('gpuSpec').innerHTML;
  assert.ok(gh.includes('INT8 稠密') && gh.includes('624 TOPS'), 'A100 显示 INT8 624 TOPS');
  assert.ok(gh.includes('INT4 稠密') && gh.includes('—'), '无 INT4 时显示—');
  // computeTier 使用 INT8 算力；INT4 无官方值时回退 BF16
  const ti=api.computeTier(api.GPUS.a100,'int8');
  assert.equal(ti.flops,624); assert.equal(ti.tier,'INT8');
  const t4=api.computeTier(api.GPUS.a100,'int4');
  assert.equal(t4.tier,'BF16'); assert.equal(t4.flops,312);
  assert.ok(page.includes('<option value="int8">INT8</option>'), '权重精度提供INT8选项');
  // 自定义型号可填 INT8/INT4 算力并进入 computeTier
  api.renderGPU(api.GPUS.custom);
  gh=h.document.getElementById('gpuSpec').innerHTML;
  assert.ok(gh.includes('id="gpuInt8"') && gh.includes('id="gpuInt4"'), '自定义型号可编辑INT8/INT4');
  h.cfg({gpu:'custom',gpuFp4:2660,gpuFp8:1330,gpuBf16:665,gpuInt8:500,gpuInt4:1000,gpuMem:144,gpuBw:3400,wq:'int8',kq:'fp8',model:'glm53',scenario:'coding'});
  const cf=api.readCfg();
  assert.equal(cf.gpuInt8,500); assert.equal(cf.gpuInt4,1000);
  const cg=api.gpuSpecOf(cf);
  assert.equal(cg.int8,500); assert.equal(cg.int4,1000);
  assert.equal(api.computeTier(cg,'int8').flops,500);
  assert.equal(api.computeTier(cg,'int4').flops,1000);
  // 既有 INT4 标定口径（W4A16/无官方int4字段）不被破坏
  assert.equal(api.computeTier(api.GPUS.rt4090,'int4').tier,'BF16');
});


test('Qwen4-35B-A3B：HF 参数/KV/QSA indexer/状态与 kvcache.ai 对齐', () => {
  const m = api.MODELS.qwen4;
  assert.equal(m.id, 'Qwen/Qwen4-35B-A3B');
  assert.deepEqual(api.modelConfigIssues(m), [], 'config 固化字段自查通过');
  assert.equal(m.total * 1e9, 56823261843, 'HF 全部逻辑参数（含 20.48B n-gram 表、0.859B MTP、0.447B 视觉塔）');
  assert.equal(m.ngramParams * 1e9, 20480458752, 'PLE n-gram 表 20.48B 参数（128 shard × 1,250,028 × 128）');
  assert.equal(m.ngramBytes, 40960917504, 'n-gram 表 BF16 字节（40.96GB）');
  assert.equal(m.ngramHost, true, '按 SGLang CUDA BF16 默认卸载到主机内存');
  assert.ok(Math.abs(api.gpuWeightParamsOf(m) * 1e9 - 36342803091) < 1e-3, 'GPU 常驻参数 = 总参数 − n-gram 表');
  assert.equal(m.active * 1e9, 3831985315, '文本主干逐 token 激活（8/256 路由专家 + 共享专家 + 全部注意力/PLE 投影/超连接）');
  assert.equal(m.embedParams * 1e9, 508559360, '单份 token embedding = 248320×2048');
  assert.ok(Math.abs((m.active - 2 * m.embedParams) - 2.814866595) < 1e-9, 'prefill 激活 = active − embedding − lm_head');
  assert.equal(m.weightBytes, 113646523896, 'HF 张量字节（metadata.total_size）');
  assert.equal(m.defaultWq, 'bf16');
  assert.equal(m.ctx, 1048576);
  assert.equal(m.layers, 40);
  assert.equal(m.attnLayers, 10);
  assert.equal(m.experts, 256);
  assert.equal(m.moeTopk, 8);
  assert.equal(m.expertParams, 32.21225472, '路由专家 32.212B');
  assert.equal(m.attnParams, 1297298560, '30 层 GDN 1.0116B + 10 层 QSA/indexer 0.2857B');
  assert.equal(m.stateHeads, 32);
  assert.equal(m.topk, 2048, 'QSA budget 2048 tokens / 512 blocks');
  // KV：10 层全注意力 × 2 KV heads × 2 × 256；QSA indexer 每 4 token 1 个 128 维 shared key
  const bf = api.kvProfile(m, 'bf16');
  assert.equal(bf.kvBytesTok, 20480);
  assert.equal(bf.idxBytesTok, 640);
  assert.equal(bf.kvBytesTok + bf.idxBytesTok, 21120, '同 kvcache.ai BF16 默认 21,120 B/token');
  const fp8 = api.kvProfile(m, 'fp8');
  assert.equal(fp8.kvBytesTok, 10240);
  assert.equal(fp8.idxBytesTok, 640, 'QSA indexer 精度与 KV 解耦，固定 BF16');
  assert.equal(fp8.kvBytesTok + fp8.idxBytesTok, 10880, '同 kvcache.ai FP8 KV + BF16 indexer 10,880 B/token');
  // 状态：GDN conv/recurrent + QSA pending + PLE continuation（kvcache.ai 逻辑 checkpoint）
  assert.equal((m.convElem * m.convBpe + m.recurrentElem * m.recurrentBpe), 64389120);
  assert.equal(m.qsaPendingBytes, 10336);
  assert.equal(m.pleContinuationBytes, 147472);
  assert.equal(api.fixedStateBytesOf(m), 64546928, '单 checkpoint 状态 64,546,928 B');
  assert.equal(1024 * 21120 + api.fixedStateBytesOf(m), 86173808, '同 kvcache.ai state on：21,626,880 + 64,546,928');
  // 运行时 5 槽状态与 1 个 checkpoint 的缓存前缀容量
  assert.equal(api.fixedStateBytesOf(m) * api.CAL.mambaSlotsPerReq, 322734640);
  assert.equal(m.parallel.ppSupported, true);
  assert.equal(m.parallel.attnDp, 'any');
});


test('Qwen4 n-gram/PLE 表与普通权重区分：不计 GPU 显存、不计 active 计算', () => {
  const m = api.MODELS.qwen4;
  assert.equal(api.ngramHostBytesOf(m, 2, true), 40960917504, '默认 BF16：主机 ngram 表按 checkpoint 表字节');
  assert.equal(api.ngramHostBytesOf(m, 1, false), 20480458752, '非默认精度按 ngramParams × B_P[wq] 近似');
  assert.ok(m.active * 1e9 < m.ngramParams * 1e9, 'active 只是逐 token 路径，不含 20.48B 整张表');
  const S = api.SCENARIOS.coding;
  const hist = Math.round(S.inLen * S.hist / 100);
  const base = { gpu:'h200', gpuPerNode:8, nodes:16, nodesPerDomain:32, nvBW:900, rdmaBW:320,
    pcieBW:120, ddrBW:960, memUtil:90, model:'qwen4', wq:'bf16', kq:'bf16', scenario:'coding',
    histLen:hist, newLen:S.inLen-hist, outLen:S.outLen, ttftTarget:7740, tpsTarget:80,
    pdMode:'split', g1On:true, g2On:true, g25On:true, g4On:true, g2GB:384, g25GB:640,
    g4CapTB:384, g4Bw:240, g4N:6, nodeStoreBw:80, dwpd:1, lifeYr:5, freshSessionPct:0,
    wsHours:2, kvHitDist:'uniform', slaPct:'95' };
  const r = h.compute(base);
  assert.ok(!r.error, r.error);
  assert.equal(r.wBytes, 72685606392, 'GPU 常驻权重 = HF 张量 113.65GB − 主机 ngram 表 40.96GB');
  assert.equal(r.ngramHostBytes, 40960917504);
  assert.equal(r.wBytes + r.ngramHostBytes, m.weightBytes, 'HF 权重总量 = GPU 常驻 + 主机 ngram 表');
  assert.equal(r.actBytes, m.active * 1e9 * 2, '每 token 激活权重按 active × 2B（不含 ngram 表）');
  // 非默认权重精度：GPU 权重扣除 ngram 表，主机表按所选 B_P 近似
  const rfp8 = h.compute(Object.assign({}, base, { wq:'fp8' }));
  assert.ok(!rfp8.error, rfp8.error);
  assert.equal(rfp8.wBytes, 36342803091, 'FP8 均匀近似 GPU 权重 = (56.823B − 20.480B) × 1B');
  assert.equal(rfp8.ngramHostBytes, 20480458752);
  assert.equal(rfp8.actBytes, m.active * 1e9);
  // 页面：权重表明确区分 GPU 常驻权重与主机 n-gram 表
  h.cfg(base); api.render();
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('模型权重总量（GPU 驻留）'), '权重总量标注 GPU 驻留');
  assert.ok(html.includes('不含主机 n-gram 表'), '默认权重行明确扣除 ngram 表');
  assert.ok(html.includes('n-gram / PLE 表（主机内存）'), '单独列出主机 ngram 表');
  assert.ok(html.includes(`${api.bytes(r.ngramHostBytes)}`), '显示 40.96GB 主机表');
  assert.ok(html.includes('每 token 稀疏查表'), '激活权重说明不含 ngram 表');
  // 回归：shapeCandidates 不能用 wBytes/total 反推 B/参数（把 ngram 表摊薄后 Attention 复制被低估）
  const tiny = {mem:12};
  const cfg2 = { model:'qwen4', gpuPerNode:8, nodes:1, nodesPerDomain:8, memUtil:91, tpForce:0, ppForce:0 };
  const cands = api.shapeCandidates(tiny, cfg2, r.wBytes, 0, 8);
  assert.ok(cands.length > 0, '存在候选形态');
  assert.ok(!cands.some(s => s.TP === 8 && s.PP === 1 && s.dpDeg === 8), 'TP8 full-DP attention 复制后超预算，不应放行');
  assert.ok(cands.some(s => s.TP === 8 && s.PP === 1 && s.dpDeg === 1), '非 DPA 的 TP8 仍可行');
});
