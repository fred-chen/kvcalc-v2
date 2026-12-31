const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { loadStorageCalculator } = require('./storage-harness.js');

const h = loadStorageCalculator();
const api = h.api;
const approx = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) <= eps * Math.max(1, Math.abs(a), Math.abs(b)), `${a} vs ${b}`);

test('storage-only 默认：KV 容量/读写带宽与 G2.5 CXL 默认配置', () => {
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
  assert.equal(r.capacity.historyBytes, 100 * 2 * 117648 * 47616, '2h 期望保留时长');
  // 默认 G2.5 20% / G3.5 80%
  assert.equal(r.g25.capBytes, r.capacity.historyBytes * 0.2);
  assert.equal(r.g35.capBytes, r.capacity.historyBytes * 0.8);
  // G2.5 为独立 CXL 设备：默认单台 6 TB、单台带宽 12 × PCIe 6.0 x16 单向 128 GB/s = 1,536 GB/s
  assert.equal(r.g25.enabled, true);
  assert.equal(r.g25.capTB, 6);
  assert.equal(r.g25.capGB, 6000);
  assert.equal(r.g25.bwGBs, 1536);
  assert.equal(r.g25.devices, Math.max(r.g25.capDevices, r.g25.bwDevices));
  assert.equal(r.g25.capDevices, Math.ceil(r.g25.capBytes / 1e9 / 6000));
  assert.equal(r.g25.bwDevices, Math.ceil(r.g25.bwNeed / 1536));
  assert.equal(r.g25.devices, 1);
  assert.equal(r.g25.actualCapGB, 6000);
  assert.equal(r.g25.actualBw, 1536);
  assert.equal(r.g35.devices, 1);
  assert.ok(r.g35.projectedLifeYr >= 5);
});

test('容量单位显示：GB/TB/PB 自动切换，不出现 k GB 等前缀混用', () => {
  assert.equal(api.capTB(6), '6 TB');
  assert.equal(api.capTB(21.01), '21.01 TB');
  assert.equal(api.capTB(0.5), '500 GB');
  assert.equal(api.capTB(1000), '1 PB');
  assert.equal(api.capTB(21010), '21.01 PB');
  // 大容量设备同样按 PB 显示
  const big = h.compute({ g25CapTB: 21010, g4CapTB: 1500 });
  assert.ok(!big.error, big.error);
  api.renderResults(big);
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(html.includes('21.01 PB'));
  assert.ok(html.includes('1.5 PB'));
  assert.ok(!/\d+(?:\.\d+)?k (?:GB|TB|PB)/.test(html), '不得出现 k GB / k TB / k PB 这类显示');
});

test('请求速率单位：每分钟×1 等于每小时×60；期望保留时长单位换算一致', () => {
  const hour = h.compute({ reqRate: 60, reqUnit: 'hour' });
  const minute = h.compute({ reqRate: 1, reqUnit: 'minute' });
  assert.ok(!hour.error && !minute.error);
  assert.equal(minute.req.perHour, hour.req.perHour);
  assert.equal(minute.volumes.read.hour, hour.volumes.read.hour);
  assert.equal(minute.volumes.write.day, hour.volumes.write.day);
  assert.equal(minute.capacity.historyBytes, hour.capacity.historyBytes);
  assert.equal(minute.g25.devices, hour.g25.devices);
  assert.equal(minute.g25.capBytes, hour.g25.capBytes);
  assert.equal(minute.g25.bwNeed, hour.g25.bwNeed);
  assert.equal(minute.g35.devices, hour.g35.devices);
  const minuteInterval = h.compute({ hitInterval: 120, hitIntervalUnit: 'minute' });
  const hourInterval = h.compute({ hitInterval: 2, hitIntervalUnit: 'hour' });
  assert.equal(minuteInterval.capacity.historyBytes, hourInterval.capacity.historyBytes);
  assert.equal(minuteInterval.g25.capBytes, hourInterval.g25.capBytes);
  assert.equal(minuteInterval.g25.devices, hourInterval.g25.devices);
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

test('期望保留时长：容量线性增长，带宽不变；G2.5/G3.5 容量按占比分摊', () => {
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
  assert.equal(s0.g25.capBytes, 0);
  assert.equal(s0.g25.bwNeed, 0);
  assert.equal(s0.g25.capDevices, 0);
  assert.equal(s0.g25.bwDevices, 0);
  assert.equal(s0.g25.devices, 0);
  assert.ok(s0.g35.devices > 0);
  const s100 = h.compute({ g25SharePct: 100 });
  assert.equal(s100.g35.devices, 0);
  assert.equal(s100.g35.capBytes, 0);
  assert.ok(s100.g25.capBytes > 0);
  assert.ok(s100.g25.devices > 0);
  // 期望保留时长拉长后，G2.5 CXL 设备由容量约束决定台数
  const longHold = h.compute({ hitInterval: 168 });
  assert.ok(!longHold.error, longHold.error);
  assert.equal(longHold.g25.capDevices, 4, '默认 168h 下 G2.5 容量约 18.82 TB，6 TB/台需 4 台');
  assert.equal(longHold.g25.bwDevices, 1);
  assert.equal(longHold.g25.devices, 4);
});

test('总带宽需求：由读带宽 + 写带宽自动计算，无需输入', () => {
  const r = h.compute();
  assert.ok(!r.error, r.error);
  approx(r.volumes.bwAuto, r.volumes.read.bw + r.volumes.write.bw);
  assert.equal(r.volumes.bwUsed, r.volumes.bwAuto);
  assert.equal(r.g25.bwNeed, r.volumes.bwUsed * 0.2);
  assert.equal(r.g35.bwNeed, r.volumes.bwUsed * 0.8);
  assert.ok(!('bwInput' in r.volumes));
  assert.ok(!r.warnings.some(x => x.includes('低于流量')));
  // 请求速率翻倍，总带宽同步翻倍
  const dbl = h.compute({ reqRate: 200 });
  assert.ok(!dbl.error, dbl.error);
  approx(dbl.volumes.bwUsed, 2 * r.volumes.bwUsed);
  approx(dbl.g35.bwNeed, 2 * r.g35.bwNeed);
});

test('推荐配比：G2.5 CXL 按容量/带宽约束取最大；G3.5 按容量/带宽/寿命取最大', () => {
  const r = h.compute({ g25SharePct: 30, g25CapTB: 0.1, g25Bw: 1, g4CapTB: 1, g4Bw: 10 });
  assert.ok(!r.error, r.error);
  assert.equal(r.g25.bwNeed, r.volumes.bwUsed * 0.3);
  assert.equal(r.g25.capDevices, Math.ceil(r.g25.capBytes / 1e9 / 100));
  assert.equal(r.g25.bwDevices, Math.ceil(r.g25.bwNeed / 1));
  assert.equal(r.g25.devices, Math.max(r.g25.capDevices, r.g25.bwDevices));
  assert.equal(r.g25.actualCapGB, r.g25.devices * 100);
  assert.equal(r.g25.actualBw, r.g25.devices * 1);
  assert.equal(r.g35.bwGBs, 10);
  assert.equal(r.g35.bwNeed, r.volumes.bwUsed * 0.7);
  assert.equal(r.g35.bwDevices, Math.ceil(r.g35.bwNeed / 10), 'G3.5 单设备带宽不再打 8 折');
  assert.equal(r.g35.capDevices, Math.ceil(r.g35.capBytes / 1e9 / 1000));
  assert.equal(r.g35.devices, Math.max(r.g35.capDevices, r.g35.bwDevices, r.g35.lifeDevices));
  // 带宽约束主导的 G2.5 推荐
  const bwBound = h.compute({ g25SharePct: 100, g25CapTB: 6, g25Bw: 0.01 });
  assert.ok(!bwBound.error, bwBound.error);
  approx(bwBound.g25.bwNeed, bwBound.volumes.bwUsed);
  assert.equal(bwBound.g25.bwDevices, Math.ceil(bwBound.g25.bwNeed / 0.01));
  assert.equal(bwBound.g25.capDevices, Math.ceil(bwBound.g25.capBytes / 1e9 / 6000));
  assert.ok(bwBound.g25.bwDevices > bwBound.g25.capDevices);
  assert.equal(bwBound.g25.devices, bwBound.g25.bwDevices);
  assert.equal(bwBound.g35.devices, 0);
  assert.ok(bwBound.warnings.some(x => x.includes('带宽约束决定')));
});

test('包含/不包含 G2.5：关闭后全部容量与带宽由 G3.5 承担', () => {
  const off = h.compute({ g25On: false });
  assert.ok(!off.error, off.error);
  assert.equal(off.g25.enabled, false);
  assert.equal(off.capacity.share, 0);
  assert.equal(off.g25.devices, 0);
  assert.equal(off.g25.capBytes, 0);
  assert.equal(off.g25.bwNeed, 0);
  assert.equal(off.g35.capBytes, off.capacity.historyBytes);
  assert.equal(off.g35.bwNeed, off.volumes.bwUsed);
  assert.ok(off.g35.devices > 0);
  assert.ok(!off.warnings.some(x => x.includes('未包含 G2.5 CXL 设备')), '关闭 G2.5 不再给出提示');
  api.renderResults(off);
  const html = h.document.getElementById('out').innerHTML;
  assert.ok(!/undefined|NaN/.test(html), '关闭 G2.5 时输出不得出现 undefined/NaN');
  assert.ok(!html.includes('不包含 G2.5 CXL 设备'), '关闭 G2.5 时不再显示状态提示');
  assert.ok(!html.includes('G2.5 未包含'), '关闭 G2.5 时不再显示 G2.5 未包含标签');
  assert.ok(html.includes('st-rec-grid one'));
  assert.ok(!html.includes('推荐 G2.5 CXL 设备台数'), '关闭时应隐藏 G2.5 推荐卡/表');
  assert.ok(!html.includes('未包含 G2.5 CXL 设备：'), '关闭 G2.5 不再输出提示文案');
  // 关闭时忽略 G2.5 输入是否有效
  const offInvalid = h.compute({ g25On: false, g25SharePct: 150, g25CapTB: 0, g25Bw: 0 });
  assert.ok(!offInvalid.error, offInvalid.error);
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

test('输入校验：G2.5 CXL 单台参数与持久化KV存储设备参数', () => {
  assert.match(h.compute({ g25SharePct: 50, g4CapTB: 0 }).error, /持久化KV存储单设备容量/);
  assert.match(h.compute({ g25SharePct: 50, g4Bw: 0 }).error, /持久化KV存储单设备带宽/);
  assert.match(h.compute({ g25SharePct: 150 }).error, /G2.5 热数据容量占比/);
  assert.match(h.compute({ g25SharePct: 50, g25CapTB: 0 }).error, /G2.5 单台 CXL 设备容量/);
  assert.match(h.compute({ g25SharePct: 50, g25Bw: 0 }).error, /G2.5 单台 CXL 设备带宽/);
  assert.match(h.compute({ hitInterval: -1 }).error, /期望保留时长/);
  assert.match(h.compute({ reqRate: -1 }).error, /请求速率/);
  assert.match(h.compute({ histLen: -1 }).error, /历史前缀长度/);
  assert.match(h.compute({ freshSessionPct: 101 }).error, /新会话比例/);
  // share=0 时不要求 G2.5 CXL 单台参数；share=100 时不要求 G3.5 参数
  assert.ok(!h.compute({ g25SharePct: 0, g25CapTB: 0, g25Bw: 0 }).error);
  assert.ok(!h.compute({ g25SharePct: 100, g4CapTB: 0, g4Bw: 0, dwpd: 0, lifeYr: 0 }).error);
});

test('输出渲染：包含全部容量/读写量表、CXL 推荐与开关状态，无 undefined/NaN', () => {
  const r = h.compute();
  api.renderResults(r);
  const html = h.document.getElementById('out').innerHTML;
  for (const s of ['单 token KV', '每请求历史 KV', '每请求新增 KV', '每日历史 KV（读）', '每日新增 KV（写）', '每小时写入量', '每日写入量', '每周写入量', '写带宽', '每小时读入量', '每日读入量', '每周读入量', '读带宽', 'G2.5 CXL 设备', '持久化KV存储', '推荐配比', 'G2.5 热数据容量占比']) {
    assert.ok(html.includes(s), `输出缺少：${s}`);
  }
  for (const s of ['业务产出', '存储相关指标', '单 token KV 大小', '每请求 KV 大小', '每小时 KV 总容量', '每小时新增 KV 容量', '每小时写入', '每小时读出', 'SSD预测寿命']) {
    assert.ok(html.includes(s), `顶部汇总缺少：${s}`);
  }
  assert.ok(!html.includes('STORAGE ONLY'), '不再显示 STORAGE ONLY 字样');
  assert.ok(html.includes('<div class="k">每小时 KV 总容量</div>'));
  assert.ok(html.includes('<div class="k">每小时写入</div>'));
  assert.ok(html.includes('<div class="k">每小时读出</div>'));
  assert.ok(html.includes('<div class="k">SSD预测寿命</div>'));
  assert.ok(!html.includes('<div class="k">每小时读写量</div>'));
  assert.ok(!html.includes('<div class="k">每日读写量</div>'));
  assert.ok(!html.includes('<div class="k">SSD 预期寿命</div>'));
  assert.ok(html.includes('<div class="k">SSD预测寿命</div><div class="v">5<span class="u">年</span></div>'), 'SSD 寿命超过 5 年时只显示 5 年');
  assert.ok(html.indexOf('业务产出') < html.indexOf('每小时 KV 总容量'));
  assert.ok(html.indexOf('每小时 KV 总容量') < html.indexOf('每小时新增 KV 容量'));
  assert.ok(html.indexOf('每小时新增 KV 容量') < html.indexOf('存储相关指标'));
  assert.ok(html.indexOf('存储相关指标') < html.indexOf('SSD预测寿命'));
  assert.ok(!/undefined|NaN/.test(html), '输出不得出现 undefined/NaN');
  const g35Start = html.indexOf('<article class="st-rec persist">');
  const g35Card = html.slice(g35Start, html.indexOf('</article>', g35Start));
  const g35Facts = [...g35Card.matchAll(/<div class="k">([^<]+)<\/div>/g)].map(m => m[1]);
  assert.deepEqual(g35Facts, ['容量需求', '带宽需求', '单设备配置', '容量约束', '带宽约束', '写入寿命约束'], '持久化卡事实顺序应为：需求、单设备配置、约束');
  assert.ok(html.includes('推荐 G2.5 CXL 设备台数'));
  assert.ok(html.includes('6 TB'));
  assert.ok(html.includes('1,536 GB/s'));
  assert.ok(html.includes('1 台'));
  assert.ok(!html.includes('每计算节点'));
  assert.ok(!html.includes('RDMA 内存池'));
  assert.ok(!html.includes('GB/节点'));
});

test('动态更新：输入变化后 recalc 立即重算并刷新输出，无需按钮', () => {
  const h2 = loadStorageCalculator();
  h2.setInputs({ scenario: 'custom', histLen: 1000, newLen: 500, outLen: 100, reqRate: 100 });
  const a = h2.api.recalc();
  assert.ok(!a.error, a.error);
  const htmlA = h2.document.getElementById('out').innerHTML;
  h2.document.getElementById('histLen').value = '2000';
  const b = h2.api.recalc();
  assert.equal(b.capacity.historyBytes, 2 * a.capacity.historyBytes);
  const htmlB = h2.document.getElementById('out').innerHTML;
  assert.notEqual(htmlB, htmlA);
  assert.ok(htmlB.includes('请求速率 100 次/小时'));
  h2.document.getElementById('reqRate').value = '200';
  const c = h2.api.recalc();
  assert.equal(c.req.perHour, 200);
  assert.equal(c.volumes.read.hour, 2 * b.volumes.read.hour);
  assert.ok(h2.document.getElementById('out').innerHTML.includes('请求速率 200 次/小时'));
});

test('负载默认：自定义场景、关联参数为空必填；预设场景显示红字提示与数据来源', () => {
  const html = fs.readFileSync(path.join(__dirname, '..', 'storage.html'), 'utf8');
  assert.ok(html.includes('$("scenario").value = "custom"'), '场景下拉默认应为自定义');
  for (const id of ['histLen', 'newLen', 'outLen']) {
    assert.ok(html.includes(`id="${id}" value=""`), `${id} 默认应为空`);
    assert.ok(new RegExp(`id="${id}"[^>]*\\brequired\\b`).test(html), `${id} 应标记必填`);
    assert.ok(new RegExp(`id="${id}"[^>]*aria-required="true"`).test(html), `${id} 应设置 aria-required`);
  }
  for (const id of ['reqRate', 'hitInterval']) {
    assert.ok(html.includes(`id="${id}" value=""`), `${id} 默认应为空`);
    assert.ok(new RegExp(`id="${id}"[^>]*\\brequired\\b`).test(html), `${id} 应标记必填`);
    assert.ok(new RegExp(`id="${id}"[^>]*aria-required="true"`).test(html), `${id} 应设置 aria-required`);
  }
  assert.ok(html.includes('<label>新会话比例<span class="req" title="必填">*</span> <span class="q">%</span></label>'), '新会话比例标为必填');
  assert.ok(new RegExp('id="freshSessionPct"[^>]*\\brequired\\b').test(html), '新会话比例应标记 required');
  assert.ok(new RegExp('id="freshSessionPct"[^>]*aria-required="true"').test(html), '新会话比例应设置 aria-required');
  assert.ok(html.includes('<label id="reqRateLabel">请求速率（RPM）<span class="req" title="必填">*</span></label>'));
  assert.ok(html.includes('<select id="reqUnit"><option value="minute" selected>每分钟</option><option value="hour">每小时</option></select>'), '单位默认应为每分钟');
  assert.ok(html.includes('<label>期望保留时长<span class="req" title="必填">*</span></label>'));
  assert.ok(!html.includes('请求完成速率'));
  assert.ok(html.includes('.unit-row select{width:88px'), '单位下拉框宽度已收窄');
  assert.ok((html.match(/class="req"/g) || []).length >= 7, '必填项与提示说明需红色星号');
  assert.ok(html.includes('.req{color:var(--warn)'), '必填星号需为红色');
  assert.ok(html.includes('id="scenarioHint" class="scenario-hint" hidden'));
  assert.ok(html.includes('场景参数为业界数据搜集，仅供参考。'));
  assert.ok(html.includes('https://arxiv.org/html/2612.11778v1'));
  assert.ok(html.includes('https://arxiv.org/html/2608.00101v1'));
  assert.ok(html.includes('https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon'));
  assert.ok(html.includes('$("scenarioHint").hidden = key === "custom"'), '仅预设场景显示提示');
  assert.ok(!html.includes('其余场景为初始估计'), '红字提示中不再包含“其余场景为初始估计”');
  const hReq = loadStorageCalculator();
  const blank = hReq.compute({ scenario: 'custom', histLen: '', newLen: '', outLen: '', reqRate: '', hitInterval: '', freshSessionPct: '' });
  assert.ok(blank.error, '必填项为空时应报错');
  assert.match(blank.error, /请填写历史前缀长度/);
  assert.match(blank.error, /请填写每请求新增前缀/);
  assert.match(blank.error, /请填写输出长度/);
  assert.match(blank.error, /请填写请求速率/);
  assert.match(blank.error, /请填写期望保留时长/);
  assert.match(blank.error, /请填写新会话比例/);
  hReq.api.renderResults(blank);
  assert.ok(hReq.document.getElementById('out').innerHTML.includes('请填入必要参数'), '初始缺参提示标题应为“请填入必要参数”');
  const oneMissing = hReq.compute({ outLen: '' });
  assert.match(oneMissing.error, /请填写输出长度/);
  assert.ok(!oneMissing.error.includes('请填写历史前缀长度'));
});

test('页面输入项：去除GPU/并行/SLA/忙闲与HBM/G2主机层；CXL 参数与开关保留；无推荐按钮', () => {
  const html = fs.readFileSync(path.join(__dirname, '..', 'storage.html'), 'utf8');
  const forbidden = ['id="gpu"','id="gpuPerNode"','id="nodes"','id="nodesPerDomain"','id="rdmaBW"','id="nvBW"','id="pcieBW"','id="ddrBW"','id="tpForce"','id="ppForce"','id="pdMode"','id="ttftTarget"','id="tpsTarget"','id="busyFrom"','id="busyTo"','id="busyLoad"','id="idleLoad"','id="g1On"','id="g2On"','id="g4On"','id="g2GB"','id="nodeStoreBw"','id="g4N"','id="computeNodes"','id="g25CapGB"','id="wq"','id="totalBwReq"','id="recoBtn"','id="dirtyNote"'];
  for (const f of forbidden) assert.ok(!html.includes(f), `不应包含输入：${f}`);
  for (const f of ['id="model"','id="kq"','id="histLen"','id="newLen"','id="outLen"','id="reqRate"','id="reqUnit"','id="freshSessionPct"','id="hitInterval"','id="g25On"','id="g25SharePct"','id="g25CapTB"','id="g25Bw"','id="g4CapTB"','id="g4Bw"','id="dwpd"','id="lifeYr"']) {
    assert.ok(html.includes(f), `缺少输入：${f}`);
  }
  assert.ok(html.includes('id="g25CapTB" value="6"'), '默认单台 CXL 容量 6 TB');
  assert.ok(html.includes('id="g25Bw" value="1536"'), '默认单台 CXL 带宽 1,536 GB/s');
  assert.ok(html.includes('包含 G2.5 CXL 设备'));
  assert.ok(html.includes('<input type="checkbox" id="g25On">'), 'G2.5 CXL 设备默认不勾选');
  assert.ok(!html.includes('id="g25On" checked'), 'G2.5 CXL 设备不得默认勾选');
  assert.ok(html.includes('<label>期望保留时长<span class="req" title="必填">*</span></label>'), '标签已改为期望保留时长');
  assert.ok(!html.includes('历史 KV 命中时间间隔'));
  assert.ok(!html.includes('期望历史 KV 命中时间间隔'));
  assert.ok(!html.includes('权重量化精度'), '已移除权重量化精度输入');
  assert.ok(!html.includes('仅参考，不影响KV存储'));
  assert.ok(!html.includes('STORAGE ONLY'));
  assert.ok(!html.includes('有效 80%'), 'G3.5 带宽不再显示 80% 折算');
  assert.ok(!html.includes('G3.5'), '界面不再特别提 G3.5');
  assert.ok(!html.includes('<button'), '页面不应再有“推荐配比”按钮');
  assert.ok(html.includes('右侧结果随左侧输入自动更新'));
  assert.ok(html.includes('addEventListener("input", recalc)'), '数字输入应绑定动态重算');
});

test('KV 精度选项：只提供模型实际支持的 KV 格式，Kimi packed/plain FP8 区分', () => {
  const expected = {
    qwen38: ['bf16','fp8','fp4'],
    qwen4: ['bf16','fp8'],
    glm53: ['bf16','fp8','fp4'],
    glm53flash: ['bf16','fp8','fp4'],
    dsv41: ['fp4'],
    qwen27b: ['bf16','fp8','fp4'],
    kimi31: ['fp8_plain','fp8']
  };
  for (const [key, opts] of Object.entries(expected)) {
    assert.deepEqual(api.MODELS[key].kvOptions, opts, `${key} KV 精度选项`);
    assert.ok(api.MODELS[key].kvOptions.includes(api.MODELS[key].defaultKq), `${key} 默认精度应在选项中`);
  }
  assert.equal(api.MODELS.dsv41.kvLabels.fp4, 'FP4（原生固定）');
  assert.equal(api.MODELS.kimi31.kvLabels.fp8_plain, 'FP8 / INT8');
  assert.equal(api.MODELS.kimi31.kvLabels.fp8, 'FP8 (SGLang packed, 656 B/row)');
  const bytesOf = (key, kq) => {
    const p = api.kvProfile(api.MODELS[key], kq);
    return p.kvBytesTok + p.idxBytesTok;
  };
  assert.equal(bytesOf('qwen4', 'bf16'), 21120);
  assert.equal(bytesOf('qwen4', 'fp8'), 10880);
  assert.equal(bytesOf('dsv41', 'fp4'), 890);
  assert.equal(bytesOf('kimi31', 'fp8_plain'), 16992);
  assert.equal(bytesOf('kimi31', 'fp8'), 18912);
  const hM = loadStorageCalculator();
  for (const [model, opts] of Object.entries(expected)) {
    for (const kq of opts) {
      const r = hM.compute({ model, kq });
      assert.ok(!r.error, `${model}/${kq} 应可计算: ${r.error}`);
    }
  }
  for (const [model, kq] of [['qwen4','fp4'], ['dsv41','bf16'], ['dsv41','fp8'], ['kimi31','bf16'], ['kimi31','fp4']]) {
    const r = hM.compute({ model, kq });
    assert.match(r.error, /不支持该 KV 量化精度/, `${model}/${kq} 应被拒绝`);
  }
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
