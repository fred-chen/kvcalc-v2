#!/usr/bin/env node
'use strict';
/* 并发运行 tests/kvcalc.test.js 的顶层测试。
 *
 * 背景：node:test 在单个测试文件内的顶层测试是串行的；单进程内 async 并发对 CPU 密集
 * 计算（本套件绝大多数是同步 computeCore 循环）不会提速。
 * 做法：按耗时估算（LPT）把顶层测试均衡分成 N 个批次，每批在一个独立 Node 进程中串行执行，
 * N 个进程并发跑。每个进程只注册分配给它的测试（KV_TEST_ONLY=逗号分隔的测试序号，0 基，
 * 顺序与源码中 ^test(' 出现顺序一致）。相比“一个测试一个进程”保留 JIT/模块预热，开销小。
 *
 * 用法：
 *   node tests/kvcalc.test.js                       （自动委托本脚本）
 *   node tests/run-parallel.js                      （等价）
 *   KV_TEST_JOBS=4 node tests/kvcalc.test.js        （指定并发进程数）
 *   KV_TEST_JOBS=1 node tests/kvcalc.test.js        （禁用自动并行，保持原单进程串行）
 *   node --test tests/kvcalc.test.js                （node:test 标准单文件串行入口）
 *
 * 耗时基线存于 tests/kvcalc-timings.json（由串行全量运行实测），运行时实测叠加到系统临时
 * 目录缓存以更新调度顺序；耗时数据只影响批次划分，不影响测试逻辑与结果。
 */
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const crypto = require('node:crypto');
const { spawn } = require('node:child_process');

const TEST_FILE = path.join(__dirname, 'kvcalc.test.js');
const TIMINGS_FILE = path.join(__dirname, 'kvcalc-timings.json');

function parseTestNames(testFile = TEST_FILE){
  // 统计所有以 test(' 开头的顶层声明（与 kvcalc.test.js 的 testSeq 注册顺序一一对应）；
  // 单引号名字解析失败时仍保留占位名，确保测试不会被漏掉或重复执行。
  const lines = fs.readFileSync(testFile, 'utf8').split('\n');
  const names = [];
  for(const line of lines){
    if(!line.startsWith('test(')) continue;
    const m = /^test\('((?:[^'\\]|\\.)*)'/.exec(line);
    names.push(m ? m[1].replace(/\\(['\\])/g, '$1') : `test#${names.length}`);
  }
  return names;
}

function timingsCacheFile(testFile = TEST_FILE){
  const hash = crypto.createHash('sha1').update(path.resolve(testFile)).digest('hex').slice(0, 12);
  return path.join(os.tmpdir(), `kvcalc-test-timings-${hash}.json`);
}

function loadTimings(testFile = TEST_FILE){
  const out = {};
  try {
    const base = JSON.parse(fs.readFileSync(TIMINGS_FILE, 'utf8'));
    for(const [k, v] of Object.entries(base)) if(Number.isFinite(v)) out[k] = v;
  } catch(e) { /* 基线缺失时按顺序均分 */ }
  try {
    const cacheFile = timingsCacheFile(testFile);
    if(fs.existsSync(cacheFile)){
      const cache = JSON.parse(fs.readFileSync(cacheFile, 'utf8'));
      for(const [k, v] of Object.entries(cache)) if(Number.isFinite(v)) out[k] = v;
    }
  } catch(e) { /* ignore cache errors */ }
  return out;
}

function defaultJobs(){
  const env = Number(process.env.KV_TEST_JOBS);
  if(Number.isFinite(env) && env >= 1) return Math.floor(env);
  const n = typeof os.availableParallelism === 'function'
    ? os.availableParallelism()
    : ((os.cpus() && os.cpus().length) || 4);
  // 默认最多 6 路并发：10 核(6P+4E) 实测 6 路最快（CPU/内存带宽争用随并发上升），可用 KV_TEST_JOBS 覆盖
  return Math.max(1, Math.min(n, 6));
}

function partition(queue, jobs){
  // LPT：估算耗时降序，依次放入当前估算负载最小的批次
  const sorted = queue.slice().sort((a, b) => b.est - a.est || a.idx - b.idx);
  const shards = Array.from({ length: jobs }, () => ({ cases: [], load: 0 }));
  for(const job of sorted){
    let target = shards[0];
    for(const sh of shards) if(sh.load < target.load) target = sh;
    target.cases.push(job);
    target.load += job.est;
  }
  return shards.filter(sh => sh.cases.length);
}

function runShard(testFile, cases, timeoutMs, onLine){
  return new Promise(resolve => {
    const idxList = cases.map(c => c.idx).join(',');
    const child = spawn(process.execPath, [testFile], {
      env: Object.assign({}, process.env, { KV_TEST_ONLY: idxList }),
      stdio: ['ignore', 'pipe', 'pipe']
    });
    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    let outBuf = '', errBuf = '', timer = null, timedOut = false;
    let passN = null, failN = null;
    const stripAnsi = s => String(s).replace(/\x1b\[[0-9;]*m/g, '');
    const handleLine = (line, isErr) => {
      // 去掉可能由 FORCE_COLOR/CI 带入的 ANSI 颜色码，保证汇总行与耗时解析稳定
      const clean = stripAnsi(line);
      const passM = /^ℹ pass (\d+)$/.exec(clean);
      const failM = /^ℹ fail (\d+)$/.exec(clean);
      if(passM) passN = Number(passM[1]);
      if(failM) failN = Number(failM[1]);
      // Worker 自己的总结行不转发；由协调进程输出统一汇总
      if(isErr){ process.stderr.write(clean + '\n'); return; }
      if(clean.startsWith('ℹ ')) return;
      if(onLine) onLine(clean);
      process.stdout.write(clean + '\n');
    };
    child.stdout.on('data', chunk => {
      outBuf += chunk;
      let nl;
      while((nl = outBuf.indexOf('\n')) >= 0){
        const line = outBuf.slice(0, nl);
        outBuf = outBuf.slice(nl + 1);
        handleLine(line, false);
      }
    });
    child.stderr.on('data', chunk => {
      errBuf += chunk;
      let nl;
      while((nl = errBuf.indexOf('\n')) >= 0){
        const line = errBuf.slice(0, nl);
        errBuf = errBuf.slice(nl + 1);
        handleLine(line, true);
      }
    });
    if(timeoutMs > 0){
      timer = setTimeout(() => { timedOut = true; try { child.kill('SIGKILL'); } catch(e) {} }, timeoutMs);
    }
    let settled = false;
    const finish = (code, signal) => {
      if(settled) return;
      settled = true;
      if(timer) clearTimeout(timer);
      if(outBuf) handleLine(outBuf, false);
      if(errBuf) handleLine(errBuf, true);
      resolve({ cases, code, signal, timedOut, passN, failN, ms: Date.now() - started });
    };
    const started = Date.now();
    child.on('error', err => {
      process.stderr.write(String((err && err.stack) || err) + '\n');
      finish(-1, null);
    });
    child.on('close', (code, signal) => finish(code, signal));
  });
}

function runParallel(testFile = TEST_FILE){
  const names = parseTestNames(testFile);
  const timings = loadTimings(testFile);
  // 未登记耗时的测试按单位 1 估算，保证仍能被均匀分到各批
  const queue = names.map((name, idx) => ({ idx, name, est: Number(timings[name]) || 1 }));
  const jobs = Math.max(1, Math.min(defaultJobs(), Math.max(1, queue.length)));
  const shards = partition(queue, jobs);
  const timeoutMs = Math.max(0, Number(process.env.KV_TEST_TIMEOUT_MS) || 0);
  const started = Date.now();
  const measured = {};
  const parseDuration = (line) => {
    const m = /^(?:✔|✖) (.*) \(([0-9.]+)ms\)$/.exec(line);
    if(m && Number.isFinite(Number(m[2]))) measured[m[1].replace(/\\(['\\])/g, '$1')] = Number(m[2]);
  };
  return new Promise(resolve => {
    let pending = shards.length, passed = 0, failed = 0, badExit = false;
    const finishAll = () => {
      try { fs.writeFileSync(timingsCacheFile(testFile), JSON.stringify(measured)); } catch(e) {}
      if(badExit && failed === 0) failed = 1; // 进程异常退出但未解析到失败计数时仍判失败
      const dur = Date.now() - started;
      process.stdout.write(
        `ℹ tests ${queue.length}\n` +
        `ℹ pass ${passed}\n` +
        `ℹ fail ${failed}\n` +
        `ℹ cancelled 0\n` +
        `ℹ skipped 0\n` +
        `ℹ todo 0\n` +
        `ℹ workers ${shards.length}\n` +
        `ℹ duration_ms ${dur}\n`
      );
      resolve(badExit || failed > 0 ? 1 : 0);
    };
    if(!shards.length){ finishAll(); return; }
    for(const sh of shards){
      runShard(testFile, sh.cases, timeoutMs, parseDuration).then(res => {
        if(res.code !== 0 || res.timedOut) badExit = true;
        // 优先用子进程的 node:test 汇总计数；若子进程崩溃没有汇总，按本批注册数兜底
        passed += res.passN != null ? res.passN : (res.code === 0 ? res.cases.length : 0);
        failed += res.failN != null ? res.failN : (res.code === 0 ? 0 : res.cases.length - (res.passN || 0));
        pending--;
        if(pending === 0) finishAll();
      }).catch(err => {
        process.stderr.write(String((err && err.stack) || err) + '\n');
        badExit = true;
        pending--;
        if(pending === 0) finishAll();
      });
    }
  });
}

if(require.main === module){
  runParallel(TEST_FILE).then(code => { process.exitCode = code; })
    .catch(err => { console.error(err); process.exitCode = 1; });
}

module.exports = { runParallel, parseTestNames, defaultJobs, partition };
