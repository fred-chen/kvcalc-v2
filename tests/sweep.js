/* 参数扫描：遍历 GPU × 模型 × 场景 × PD/KV，检查不变量并汇总反直觉结果。 */
const fs = require('node:fs');
const path = require('node:path');
const { loadCalculator } = require('./harness.js');

const h = loadCalculator();
const api = h.api;

function scenarioInputs(key){
  const s = api.SCENARIOS[key];
  const hist = Math.round(s.inLen * s.hit / 100);
  return { histLen: hist, newLen: Math.max(1, s.inLen - hist), outLen: s.outLen,
           ttftTarget: Math.max(1, Math.round(s.inLen * 1000 / (1e6 / 40))),
           tpsTarget: 80, scenario: key };
}

const lines = [];
const out = (s = '') => { lines.push(s); console.log(s); };

const gpus = Object.keys(api.GPUS).filter(k => k !== 'custom');
const models = Object.keys(api.MODELS);
const loads = Object.keys(api.SCENARIOS).filter(k => k !== 'custom');
const rows = [];
const violations = [];
const kvGains = [];
const slaFails = [];

for(const gpu of gpus){
  for(const model of models){
    for(const load of loads){
      for(const pd of [false, true]){
        for(const kvOn of [false, true]){
          const base = { gpu, model, pd, kvOn, ...scenarioInputs(load) };
          if(gpu === 'rt4090'){
            Object.assign(base, { gpuPerNode: 2, nodes: 1, nodesPerDomain: 1, nvBW: 32,
              wq: 'int4', ttftTarget: 30000 });
          } else {
            const g = api.GPUS[gpu];
            Object.assign(base, { gpuPerNode: 8, nodes: 16, nodesPerDomain: 32, nvBW: g.nv });
          }
          let r;
          try { r = h.compute(base); }
          catch(e){ violations.push(`EXC ${gpu}/${model}/${load}/pd=${pd}/kv=${kvOn}: ${e.message}`); continue; }
          if(r.error){ rows.push({ gpu, model, load, pd, kvOn, error: r.error }); continue; }
          const m = api.MODELS[model];
          const sh = r.shape;
          if(m.layers % sh.PP !== 0) violations.push(`PP ${model} ${sh.PP} 不整除 ${m.layers}`);
          if(!sh.dpa && m.qheads && m.qheads % sh.TP !== 0) violations.push(`qheads ${model} TP${sh.TP}`);
          if(sh.epDeg > 1 && m.experts % sh.epDeg !== 0) violations.push(`EP ${model} ${sh.epDeg}`);
          const vals = [r.nopd.bRes, r.nopd.slots, r.nopd.concurrency, r.perf.prefillTps,
            r.perf.prefillTpsCold, r.perf.decodePerStream, r.perf.tpsP99, r.sla.ttftVal,
            r.sla.tpsVal, r.perf.stepUs, r.perf.memStepUs];
          if(vals.some(v => !Number.isFinite(v))) violations.push(`nonfinite ${gpu}/${model}/${load} pd=${pd} kv=${kvOn}`);
          if(r.nopd.bRes < 1 || r.nopd.slots < 1) violations.push(`b/slots<1 ${gpu}/${model}/${load}`);
          if(r.usePD){
            if(r.pd.best.gpusUsed > r.cfg.nodes * r.cfg.gpuPerNode)
              violations.push(`PD over GPU ${gpu}/${model}/${load}`);
          } else {
            if(!sh.dpa && m.qheads && m.qheads % sh.TP !== 0) violations.push(`shape ${model} ${sh.TP}`);
          }
          if(!r.sla.ttftOk || !r.sla.tpsOk)
            slaFails.push({ gpu, model, load, pd, kvOn, ttftOk: r.sla.ttftOk, tpsOk: r.sla.tpsOk,
                            ttft: r.sla.ttftVal, target: r.cfg.ttftTarget, tps: r.sla.tpsVal });
          rows.push({
            gpu, model, load, pd, kvOn,
            shape: `TP${sh.TP}×PP${sh.PP}${sh.dpa ? '+DPA' : ''}${sh.epDeg ? '/EP' + sh.epDeg : ''}`,
            nInst: r.nInst, b: r.nopd.bRes, slots: r.nopd.slots,
            conc: r.usePD ? Math.round(r.pd.best.conc) : r.nopd.concurrency,
            ttft: r.sla.ttftVal, tftOk: r.sla.ttftOk, tps: r.sla.tpsVal, tpsOk: r.sla.tpsOk,
            prefill: r.perf.prefillTps, cold: r.perf.prefillTpsCold,
            decode: r.decPerf ? r.decPerf.decodePerStream : r.perf.decodePerStream,
            memUs: r.perf.memStepUs, stepUs: r.perf.stepUs,
            evict: r.nopd.bRes > r.nopd.slots,
            kvBase: r.kv ? r.kv.base.conc : null, kvWith: r.kv ? r.kv.withKV.conc : null
          });
          if(kvOn && r.kv && !r.usePD){
            const off = h.compute({ ...base, kvOn: false });
            if(!off.error){
              const gain = r.nopd.concurrency - off.nopd.concurrency;
              if(Math.abs(gain) > 0) kvGains.push({ gpu, model, load, gain, on: r.nopd.concurrency, off: off.nopd.concurrency });
            }
          }
        }
      }
    }
  }
}

out(`# 参数扫描 ${new Date().toISOString()}`);
out(`组合数 ${rows.length}，违规 ${violations.length}，SLA 未达标 ${slaFails.length}`);
out('');
out('## 违规');
out(violations.length ? violations.slice(0, 50).join('\n') : '（无）');
out('');
out('## SLA 未达标（按 GPU/模型/场景，去重前 30）');
for(const x of slaFails.slice(0, 30)){
  out(`${x.gpu}/${x.model}/${x.load} pd=${x.pd} kv=${x.kvOn}: TTFT ${Math.round(x.ttft)}/${x.target}ms ${x.ttftOk ? 'ok' : 'BAD'}, decode ${x.tps.toFixed(1)} ${x.tpsOk ? 'ok' : 'BAD'}`);
}
out('');
out('## KV 开启带来的并发变化（非零项前 30）');
for(const x of kvGains.slice(0, 30)){
  out(`${x.gpu}/${x.model}/${x.load}: ${x.off} → ${x.on} (${x.gain >= 0 ? '+' : ''}${x.gain})`);
}
if(!kvGains.length) out('（无：所有组合 KV 存储都不改变推荐并发）');
out('');
out('## 形态分布（非 PD）');
const dist = {};
for(const r of rows){
  if(r.error || r.pd) continue;
  dist[r.shape] = (dist[r.shape] || 0) + 1;
}
for(const [k, v] of Object.entries(dist).sort((a, b) => b[1] - a[1])) out(`${k}: ${v}`);
out('');
out('## 代表行（每模型取 coding 场景、b200、非 PD）');
for(const model of models){
  const x = rows.find(r => r.gpu === 'b200' && r.model === model && r.load === 'coding' && !r.pd && !r.kvOn);
  if(x && !x.error) out(`${model}: ${x.shape} ×${x.nInst} b=${x.b} slots=${x.slots} conc=${x.conc} TTFT=${Math.round(x.ttft)}ms decode=${x.decode.toFixed(1)}`);
}

out('');
out('## 关键案例');
{
  const r = h.compute({
    gpu: 'rt4090', nvBW: 32, gpuPerNode: 2, nodes: 1, nodesPerDomain: 1,
    model: 'qwen27b', wq: 'int4', histLen: 0, newLen: 56000, outLen: 700,
    ttftTarget: 30000, tpsTarget: 80
  });
  out(`27B/2×4090 标定点：TP${r.shape.TP}×PP${r.shape.PP} b=${r.nopd.bRes} ` +
      `TTFT=${Math.round(r.ttft.ttftMiss)}ms decode=${r.perf.decodePerStream.toFixed(1)} ` +
      `SLA=${r.nopd.slaOk}（P95，tpsQ=${r.sla.tpsVal.toFixed(1)}）`);
}
{
  const base = { model: 'glm53', histLen: 850000, newLen: 150000, outLen: 700,
                 ttftTarget: 40000, tpsTarget: 80 };
  for(const [label, extra] of [
    ['纯 HBM', { kvOn: false }],
    ['加 KV（默认带宽）', { kvOn: true }],
    ['加 KV + 大 G2.5', { kvOn: true, g25GB: 200000, g2GB: 0 }]
  ]){
    const r = h.compute({ ...base, ...extra });
    out(`GLM 1M ctx / ${label}：b=${r.nopd.bRes} conc=${r.nopd.concurrency} ` +
        `penalty=${r.kv.penaltyMs.toFixed(1)}ms recompute=${r.kv.recomputeMs.toFixed(1)}ms ` +
        `tiers=${r.kv.tiers.map(t => t.k.split(' ')[0] + ':' + t.readBw.toFixed(0) + 'GB/s/' + t.latMs.toFixed(0) + 'ms').join(', ')}`);
  }
}
{
  const s = api.SCENARIOS.math;
  const hist = Math.round(s.inLen * s.hit / 100);
  const r = h.compute({ gpu: 'b200', nodes: 8, gpuPerNode: 8, model: 'glm53', pd: true,
                        histLen: hist, newLen: s.inLen - hist, outLen: s.outLen,
                        ttftTarget: Math.max(1, Math.round(s.inLen * 1000 / (1e6 / 40))),
                        tpsTarget: 80 });
  out(`PD / 数学短提示：TTFT=${Math.round(r.sla.ttftVal)}ms（目标 ${r.cfg.ttftTarget}ms，` +
      `RDMA 交接 ${r.pd.xferMs.toFixed(1)}ms）→ ${r.sla.ttftOk ? '达标' : '不达标'}`);
}
{
  const base = { model: 'glm53', histLen: 850000, newLen: 150000, outLen: 700,
                 ttftTarget: 40000, tpsTarget: 80 };
  const r = h.compute({ ...base, kvOn: true, g25GB: 200000, g2GB: 0 });
  out(`KV 命中/读回：G2.5 大池时 ${r.nopd.concurrency} vs 纯 HBM 6976（示例，当前配置）`);
}

const file = path.join(__dirname, 'sweep-report.txt');
fs.writeFileSync(file, lines.join('\n') + '\n');
console.log('\n报告写入', file);
