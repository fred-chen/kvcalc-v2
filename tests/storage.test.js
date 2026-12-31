const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { loadStorageCalculator } = require('./storage-harness.js');

const h = loadStorageCalculator();
const api = h.api;
const approx = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) <= eps * Math.max(1, Math.abs(a), Math.abs(b)), `${a} vs ${b}`);

test('storage-only 默认：单token/每请求/每日 KV 与读写带宽', () => {
  const r = h.compute();
  assert.ok(!r.error, r.error);
  assert.equal(r.kvTok, 47616, 'GLM-5.3 FP8 KV：44928+2688 B/token');
  assert.equal(r.tokens.histEff, 117648);
  assert.equal(r.tokens.newPromptEff, 11352);
  assert.equal(r.perReq.histBytes, 117648 * 47616);
  assert.equal(r.perReq.newBytes, (11352 + 200) * 47616);
  assert.equal(r.perReq.totalReqBytes, (129000 + 200) * 47616);
  assert.equal(r.req.perHour, 100);
  assert.equal(r.req.perDay, 2400);
  assert.equal(r.req.perWeek, 16800);
  assert.equal(r.volumes.read.hour, 100 * 117648 * 47616);
  assert.equal(r.volumes.write.hour, 100 * 11552 * 47616);
  assert.equal(r.volumes.read.day, r.volumes.read.hour * 24);
  assert.equal(r.volumes.read.week, r.volumes.read.hour * 168);
  assert.equal(r.volumes.write.day, r.volumes.write.hour * 24);
  assert.equal(r.volumes.write.week, r.volumes.write.hour * 168);
  approx(r.volumes.read.bw, r.volumes.read.hour / 3600 / 1e9);
  approx(r.volumes.write.bw, r.volumes.write.hour / 3600 / 1e9);
  approx(r.volumes.bwAuto, r.volumes.read.bw + r.volumes.write.bw);
  assert.equal(r.capacity.historyBytes, 100 * 2 * 117648 * 47616, '2h 命中间隔');
  // 默认 G2.5 20% / G3.5 80%，1 节点 / 1 台即可满足（容量、带宽与寿命都不超 1 台/节点）
  assert.equal(r.g25.capBytes, r.capacity.historyBytes * 0.2);
  assert.equal(r.g35.capBytes, r.capacity.historyBytes * 0.8);
  // G2.5 是计算节点内内存池：128 台节点均摊，每节点约 1.75 GB；当前 640 GB/节点满足
  approx(r.g25.memPerNodeGB, r.g25.capBytes / 1e9 / 128);
  approx(r.g25.bwPerNode, r.g25.bwNeed / 128);
  assert.equal(r.g25.capOk, true);
  assert.equal(r.g25.bwOk, true);
  assert.equal(r.g25.computeNodes, 128);
  assert.equal(r.g35.devices, 1);
  assert.ok(r.g35.projectedLifeYr >= 5);
});

test('请求速率单位：每分钟×1 等于每小时×60；命中间隔单位换算一致', () => {
  const hour = h.compute({ reqRate: 60, reqUnit: 'hour' });
  const minute = h.compute({ reqRate: 1, reqUnit: 'minute' });
  assert.ok(!hour.error && !minute.error);
  assert.equal(minute.req.perHour, hour.req.perHour);
  assert.equal(minute.volumes.read.hour, hour.volumes.read.hour);
  assert.equal(minute.volumes.write.day, hour.volumes.write.day);
  assert.equal(minute.capacity.historyBytes, hour.capacity.historyBytes);
  assert.equal(minute.g25.memPerNodeGB, hour.g25.memPerNodeGB);
  assert.equal(minute.g25.bwPerNode, hour.g25.bwPerNode);
  assert.equal(minute.g25.capOk, hour.g25.capOk);
  assert.equal(minute.g35.devices, hour.g35.devices);
  const minuteInterval = h.compute({ hitInterval: 120, hitIntervalUnit: 'minute' });
  const hourInterval = h.compute({ hitInterval: 2, hitIntervalUnit: 'hour' });
  assert.equal(minuteInterval.capacity.historyBytes, hourInterval.capacity.historyBytes);
  assert.equal(minuteInterval.g25.capBytes, hourInterval.g25.capBytes);
});

test('新会话比例：有效历史下降，新增前缀含新会话全量；100% 时历史读为 0', () => {
  const p0 = h.compute({ freshSessionPct: 0 });
  const p100 = h.compute({ freshSessionPct: 100 });
  assert.equal(p0.tokens.histEff, 123840);
  assert.equal(p0.tokens.newPromptEff, 5160);
  assert.equal(p100.tokens.histEff, 0);
  assert.equal(p100.tokens.newPromptEff, 129000);
  assert.equal(p100.perReq.histBytes, 0);
  assert.equal(p100.perReq.newBytes, (129000 + 200) * 47616);
  assert.equal(p100.volumes.read.hour, 0);
  assert.equal(p100.volumes.write.hour, 100 * (129000 + 200) * 47616);
  assert.equal(p100.capacity.historyBytes, 0);
});

test('命中时间间隔：容量线性增长，带宽不变；G2.5/G3.5 容量按占比分摊', () => {
  const a = h.compute({ hitInterval: 1 });
  const b = h.compute({ hitInterval: 2 });
  const c = h.compute({ hitInterval: 4 });
  approx(b.capacity.historyBytes, 2 * a.capacity.historyBytes);
  approx(c.capacity.historyBytes, 4 * a.capacity.historyBytes);
  assert.equal(b.volumes.read.bw, a.volumes.read.bw);
  assert.equal(b.volumes.write.bw, a.volumes.write.bw);
  assert.equal(b.g25.capBytes, b.capacity.historyBytes * 0.2);
  assert.equal(b.g35.capBytes, b.capacity.historyBytes * 0.8);
  const s50 = h.compute({ g25SharePct: 50 });
  assert.equal(s50.g25.capBytes, s50.capacity.historyBytes * 0.5);
  assert.equal(s50.g35.capBytes, s50.capacity.historyBytes * 0.5);
  const s0 = h.compute({ g25SharePct: 0 });
  assert.equal(s0.g25.memPerNodeGB, 0);
  assert.equal(s0.g25.capBytes, 0);
  assert.equal(s0.g25.bwNeed, 0);
  assert.equal(s0.g25.bwPerNode, 0);
  assert.ok(s0.g35.devices > 0);
  const s100 = h.compute({ g25SharePct: 100 });
  assert.equal(s100.g35.devices, 0);
  assert.equal(s100.g35.capBytes, 0);
  assert.ok(s100.g25.memPerNodeGB > 0);
  // 计算节点台数：总需求不变时，每节点需求与节点数成反比
  const n64 = h.compute({ computeNodes: 64 });
  const n128 = h.compute({ computeNodes: 128 });
  const n256 = h.compute({ computeNodes: 256 });
  approx(n128.g25.memPerNodeGB, n64.g25.memPerNodeGB / 2);
  approx(n256.g25.memPerNodeGB, n64.g25.memPerNodeGB / 4);
  assert.equal(n128.g35.devices, n64.g35.devices, 'G3.5 独立设备台数不受计算节点台数影响');
});

test('总带宽需求：输入作为需求；低于流量计算时取流量值并告警', () => {
  const autoR = h.compute({ totalBwReq: 0 });
  const high = h.compute({ totalBwReq: 10 });
  assert.equal(high.volumes.bwUsed, 10);
  assert.equal(high.g25.bwNeed, 2);
  assert.equal(high.g35.bwNeed, 8);
  assert.ok(high.g35.devices >= Math.ceil(8 / (240 * 0.8)));
  assert.ok(!high.warnings.some(x => x.includes('低于流量')));
  assert.equal(high.g25.bwNeed, 10 * 0.2);
  approx(high.g25.bwPerNode, 2 / 128);
  const low = h.compute({ totalBwReq: 0.001 });
  approx(low.volumes.bwUsed, autoR.volumes.bwAuto);
  assert.ok(low.warnings.some(x => x.includes('低于流量')));
});

test('推荐配比：G2.5 按每计算节点内存/带宽校核；G3.5 按容量/带宽/寿命分别取整并取最大', () => {
  const r = h.compute({ computeNodes: 10, g25SharePct: 30, g25CapGB: 100, g25Bw: 1, g4CapTB: 1, g4Bw: 10, totalBwReq: 2 });
  assert.ok(!r.error, r.error);
  assert.equal(r.g25.bwNeed, 0.6);
  approx(r.g25.memPerNodeGB, r.g25.capBytes / 1e9 / 10);
  approx(r.g25.bwPerNode, 0.6 / 10);
  assert.equal(r.g25.capOk, r.g25.memPerNodeGB <= 100);
  assert.equal(r.g25.bwOk, true);
  approx(r.g25.availableCapGB, 10 * 100);
  const eff = 10 * 0.8;
  assert.equal(r.g35.bwDevices, Math.ceil(1.4 / eff));
  assert.equal(r.g35.capDevices, Math.ceil(r.g35.capBytes / 1e9 / 1000));
  assert.equal(r.g35.devices, Math.max(r.g35.capDevices, r.g35.bwDevices, r.g35.lifeDevices));
  // 每节点 G2.5 容量不足时给出告警，但仍输出每节点需求
  const tight = h.compute({ computeNodes: 10, g25SharePct: 30, g25CapGB: 1, g25Bw: 1 });
  assert.ok(!tight.error, '容量不足不应阻止推荐');
  assert.equal(tight.g25.capOk, false);
  assert.ok(tight.warnings.some(x => x.includes('每计算节点内存需求')));
});

test('G3.5 写入寿命约束：高写入但低历史容量时由 DWPD 决定台数', () => {
  const r = h.compute({ model: 'glm53', kq: 'fp8', scenario: 'custom', histLen: 0, newLen: 10000, outLen: 1000, freshSessionPct: 0, reqRate: 1000000, reqUnit: 'hour', g25SharePct: 0, g4CapTB: 384, g4Bw: 240, dwpd: 1, lifeYr: 5 });
  assert.ok(!r.error, r.error);
  assert.equal(r.capacity.historyBytes, 0);
  assert.ok(r.g35.lifeDevices > Math.max(r.g35.capDevices, r.g35.bwDevices), '寿命约束应主导');
  assert.equal(r.g35.devices, r.g35.lifeDevices);
  assert.ok(r.g35.projectedLifeYr >= 5 - 1e-9);
  assert.ok(r.warnings.some(x => x.includes('写入寿命约束')));
});

test('输入校验：计算节点台数与 G3.5 设备参数；G2.5 当前配置不足时告警而非报错', () => {
  assert.match(h.compute({ computeNodes: 0 }).error, /计算节点台数/);
  assert.match(h.compute({ computeNodes: 128.5 }).error, /计算节点台数/);
  assert.match(h.compute({ g25SharePct: 50, g4CapTB: 0 }).error, /G3.5 单设备容量/);
  assert.match(h.compute({ g25SharePct: 50, g4Bw: 0 }).error, /G3.5 单设备带宽/);
  assert.match(h.compute({ g25SharePct: 150 }).error, /G2.5 热数据容量占比/);
  assert.match(h.compute({ histLen: -1 }).error, /历史前缀长度/);
  assert.match(h.compute({ freshSessionPct: 101 }).error, /新会话比例/);
  // G2.5 当前单节点容量/带宽可以为 0（表示尚未配置），但应输出每节点需求并告警
  const noG25 = h.compute({ g25SharePct: 50, g25CapGB: 0, g25Bw: 0 });
  assert.ok(!noG25.error, noG25.error);
  assert.ok(noG25.warnings.some(x => x.includes('每计算节点内存需求')));
  assert.ok(noG25.warnings.some(x => x.includes('每计算节点带宽需求')));
  assert.equal(noG25.g25.capOk, false);
  assert.equal(noG25.g25.bwOk, false);
  // share=0 时不要求 G2.5 参数；share=100 时不要求 G3.5 参数
  assert.ok(!h.compute({ g25SharePct: 0, g25CapGB: 0, g25Bw: 0 }).error);
  assert.ok(!h.compute({ g25SharePct: 100, g4CapTB: 0, g4Bw: 0, dwpd: 0, lifeYr: 0 }).error);
});

test('输出渲染：包含全部要求的容量/读写量表与推荐配比，无 undefined/NaN', () => {
  const r = h.compute();
  api.renderResults(r);
  const html = h.document.getElementById('out').innerHTML;
  for (const s of ['单 token KV', '每请求历史 KV', '每请求新增 KV', '每日历史 KV（读）', '每日新增 KV（写）', '每小时写入量', '每日写入量', '每周写入量', '写带宽', '每小时读入量', '每日读入量', '每周读入量', '读带宽', 'G2.5 RDMA 内存池', 'G3.5 持久化存储', '推荐配比', 'G2.5 热数据容量占比']) {
    assert.ok(html.includes(s), `输出缺少：${s}`);
  }
  assert.ok(!/undefined|NaN/.test(html), '输出不得出现 undefined/NaN');
  assert.ok(html.includes('每计算节点 G2.5 内存需求'));
  assert.ok(html.includes('计算节点台数'));
  assert.ok(html.includes('GB/节点'));
  assert.ok(html.includes('G3.5 持久化存储'));
  assert.ok(html.includes('1 台'));
});

test('页面输入项：去除GPU/并行/SLA/忙闲与HBM/G2层，保留storage-only输入与大按钮', () => {
  const html = fs.readFileSync(path.join(__dirname, '..', 'storage.html'), 'utf8');
  const forbidden = ['id="gpu"','id="gpuPerNode"','id="nodes"','id="nodesPerDomain"','id="rdmaBW"','id="nvBW"','id="pcieBW"','id="ddrBW"','id="tpForce"','id="ppForce"','id="pdMode"','id="ttftTarget"','id="tpsTarget"','id="busyFrom"','id="busyTo"','id="busyLoad"','id="idleLoad"','id="g1On"','id="g2On"','id="g25On"','id="g4On"','id="g2GB"','id="nodeStoreBw"','id="g4N"'];
  for (const f of forbidden) assert.ok(!html.includes(f), `不应包含输入：${f}`);
  for (const f of ['id="model"','id="kq"','id="histLen"','id="newLen"','id="outLen"','id="reqRate"','id="reqUnit"','id="freshSessionPct"','id="hitInterval"','id="computeNodes"','id="g25SharePct"','id="totalBwReq"','id="g25CapGB"','id="g25Bw"','id="g4CapTB"','id="g4Bw"','id="dwpd"','id="lifeYr"','id="recoBtn"']) {
    assert.ok(html.includes(f), `缺少输入：${f}`);
  }
  assert.ok(html.includes('>推荐配比</button>'));
});

test('存储页 KV profile 与主计算器一致（所有模型与 KV 精度）', () => {
  const { loadCalculator } = require('./harness.js');
  const main = loadCalculator();
  for (const [key, m] of Object.entries(api.MODELS)) {
    assert.ok(main.api.MODELS[key], `主计算器缺少模型 ${key}`);
    for (const kq of ['bf16','fp8','fp4']) {
      assert.deepEqual(api.kvProfile(m, kq), main.api.kvProfile(main.api.MODELS[key], kq), `${key}/${kq}`);
    }
  }
});
