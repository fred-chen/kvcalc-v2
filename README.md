# kvcalc-v2

大模型推理容量计算器 **v2.24** · 计算节点 + HBM + 四层 KV 前缀缓存（容量覆盖 / 工作集+复用距离 trace 校准）+ 分层叠加收益对比 + 并发吞吐模型 + D-only 理论天花板 + 可选推荐目标。

单文件 `index.html`，零依赖、纯前端，双击即可用；同一份文件发布到 GitHub Pages 与 NAS。

**本计算器的范围：** 只计算最大同时在途请求数（已接收、排队/prefill/decode 的请求）。**不建模在线人数、订阅人数或可卖席位**；如何把请求并发转为在线/订阅人数属于商务策略选择，不在本工具范围内。缓存命中采用公开 trace 的块级复用距离/工作集与请求年龄统计（Qwen Bailian 2h production traces），用于评估历史前缀复用；场景无公开校准数据时回退容量覆盖并明确标注。

## 这一版算什么

给定 GPU、模型、精度、负载与 SLA，回答：

- 推荐哪种并行形态（TP / PP / DP attention / EP），每实例多少 GPU、多少实例；
- **SLA 达标下最多能支持多少并发请求**（在 HBM 槽位内求解，批内 FIFO 排队计入 TTFT）；
- 输出区提供推荐目标单选：**按并发数最高** 或 **按吞吐Token数最高**；切换后重算形态、实例数、并发/吞吐与全部派生指标；
- KV 开启后输出**分层叠加收益对比**：只按已启用层从 HBM 起累计（如重算 / 仅HBM / HBM+G2 / HBM+G2+持久化，未启用的 G2.5 自动跳过），每列按当前模式重新求解（auto 会重新比较不分离/PD）并对比推荐形态、并发、吞吐、历史前缀覆盖率、总输入命中与 TTFT；
- 每请求 TTFT / decode 延迟、集群 prefill / decode 吞吐，以及并发上升时的聚合吞吐增益；输出区另给 **D-only 理论天花板**（全节点纯D、无P、无前缀、请求KV已就绪的诊断上界）：同时显示最大 decode 活跃并发与理论最高 decode tok/s（吞吐独立做 GPU 槽位背包优化，最优组合可能与并发最优组合不同，分别列出组合）；
- 权重与 KV 在 HBM 中占多少、还能缓存多少前缀；默认计算 HBM 前缀命中（不需要打开 KV 存储开关），按工作集/复用距离 profile 或容量覆盖模型计算命中、带宽和读回耗时；负载区“完全重算”打开时命中=0、全部输入重算；
- 四层 KV 缓存（HBM / G2 主机内存 / G2.5 RDMA / G3/G3.5/G4 持久化）的容量、有效读写带宽、覆盖比例、读回耗时、写入量与寿命；命中结果反馈进 TTFT、SLA 并发和形态推荐。

输出区默认折叠明细，只展开结论与关键数字；顶部「展开全部明细」可一次展开。

## 输入

1. **计算节点**：GPU 型号（只影响算力与显存，不推断互联带宽）、单节点 GPU 数、节点总数、超节点域内节点数、RDMA 每节点带宽、域内互联带宽、PCIe 带宽（每 GPU）、DDR 内存带宽（每节点）、显存利用率。
2. **模型**：模型、权重精度、KV 精度、部署形态（自动 / 不分离 / PD 分离）、TP/PP 覆盖（0 = 自动；TP 仅支持 2 的幂，PP 必须整除层数）。
3. **负载**：场景、历史前缀 / 每轮新增 / 输出长度、TTFT 目标、decode 目标、忙闲时段；新增 **完全重算** 开关（默认关闭）。默认关闭时 HBM 前缀缓存默认参与命中，无需打开任何 KV 总开关；打开“完全重算”后忽略 HBM/G2/G2.5/持久化前缀缓存命中，命中=0、按全部输入重算，KV 下层开关/参数冻结。**只有选择“自定义”场景时才可编辑历史前缀/每轮新增/输出长度/TTFT目标/decode目标**；非自定义场景由预设锁定并灰掉。切到“自定义”会保留上一场景的当前数值。自定义下修改历史前缀/每轮新增长度时，TTFT 目标默认按总前缀 ÷ 25,000 tok/s 估算（1M 前缀约 40s）；用户直接输入 TTFT 后以手工值为准，不再自动覆盖。另有 **固定并发观察** 数值框，默认留空关闭；填入后表示「每实例并发 B」，用于查看当前推荐形态在该 B 下的 TTFT / decode。
4. **KV 存储**：不再保留 KV 总开关。**HBM 层默认启用并参与前缀命中**；G2 主机内存、G2.5 RDMA、持久化存储各有独立开关，默认关闭，可逐层叠加。**未勾选对应层时，该层容量/带宽等参数输入灰掉冻结，不能编辑；勾选后才解锁对应参数；负载区打开“完全重算”时所有下层开关、参数和缓存模型都被冻结。**各层容量输入：G2 每节点 GB、G2.5 每节点 GB、持久化单设备容量/带宽/台数、每节点存储带宽、DWPD/寿命。输出区新增 **KV 保存周期**：把当前已启用各层的前缀缓存总容量（每实例份额）按当前每实例请求率与每请求写入 KV 折算，展示容量按持续写入填满/轮转所需的时间；若各层容量增加，周期相应增加。该数值是容量/写入时间尺度，不是目标命中率或“一周必命中”保证。新增 **缓存命中模型**：`自动`（当前场景有公开 trace 校准 profile 时用工作集+复用距离，否则回退容量覆盖）/ `工作集+复用距离（trace校准）` / `容量覆盖（旧模型）`。当前自动可用的 profile：chat/agent/coding/math 已嵌入 Qwen Bailian 2小时生产trace的 prefix年龄/唯一新前缀比例（chat=traceA To-C、agent=traceB To-B、coding=Coder trace、math=Thinking trace）；doc/sci/custom 暂无对应公开时间年龄profile，自动回退容量覆盖并明确标注。旧stack-distance/working-set元数据仍保留用于口径说明；当前工作模型默认使用时间年龄口径。默认自动展开「KV 分层缓存」，输出各层容量覆盖/有效带宽/读回耗时、历史前缀覆盖率、总输入命中、SSD 寿命，以及**分层叠加收益对比**。

## 输出

- SLA 口径（P95 / P99 / P75 / P50 / 平均）与判定；
- 推荐配置卡片：自动模式会先显示「不分离 / PD」的并发比较与选择理由；PD 时 P/D 两卡（节点数、实例 × 节点、形态、prefill/decode 供给、吞吐），一体化时一张卡；「吞」=输入（含命中缓存），「吐」=输出；
- 推荐部署指标：实例数、GPU 占用、最大同时在途请求数（含排队/预填充/解码）、计算吞吐、prefill（新算）、decode、单 token KV；
- 每请求时间：TTFT / TPOT / 总时长，当前口径与 SLA 目标；
- 折叠明细：容量与产能、忙闲时段、已部署实例 HBM 布局、模式对比、KV 分层（PD 下含纯 HBM 与含下层命中收益对比）、口径与实测校准。

## 推荐算法

推荐目标在输出区切换：**按并发数最高**（默认）或 **按吞吐Token数最高**，两者都只在 SLA 达标候选里选择。吞吐目标比较结果卡片的“计算吞吐”= prefill新算 + decode（不含缓存命中）；并发目标比较 `Little law 并发 = 请求率 × (TTFT + decode单流时长)`。若所有形态都无法达标，仍按 B=1 单流计算 SLA 裕度选「最不坏」的形态并标红；TTFT 与 decode 任一不达标都走同一退回口径。两种目标可能选出不同形态：并发目标会包含排队/单流较慢带来的停留时间，吞吐目标只看集群计算 token 速率；Qwen 样例中并发优先选 TP2×PP1、吞吐优先选 TP4×PP1。

**固定并发观察**（输入框留空=关闭）分两阶段：

1. 先完全按未填写并发数的同一份输入求解默认推荐（形态、实例数、GPU 占用、KV/SLA 口径都不变）；
2. 再锁定该推荐形态（TP / PP / DPA / EP）与实例数，只把观察点改为输入的每实例并发 B，输出该 B 的 TTFT、单流 decode、聚合 decode 与吞吐，并按 B 做 HBM 槽位校验。B 超过槽位、或当前推荐为 PD 分离时明确报错，不会悄悄夹到别的形态或换配置。

集群同时在途并发显示为 `B × 实例数`；TTFT / 每流 decode 是每实例口径。所有候选 B（普通枚举、SLA 二分、PD 的 P/D 两侧）用同一套 chunk/FIFO/TTFT 分位与 decode 并发成本口径。

- **部署形态自动比较**：同时求解「不分离」和「PD 分离」；先判断两种形态是否满足 TTFT / decode SLA，再在达标形态中取并发更大者；都不达标时按 SLA 裕度选择。也可以手动固定形态。
- 枚举 `(TP, PP)`；PP 必须整除层数；TP attention 要求 `qheads % TP == 0`；DPA 不做 attention TP 切分，但要满足 MoE / MLA 条件；EP 取不超过 `min(TP,64)` 且整除专家数的最大 2 的幂。
- 权重占用按真实复制关系计：DPA attention 在 TP 个 rank 上复制；EP < TP 时专家权重在 TP/EP 个组间复制。
- TP 组限制在一个超节点域内；PP 可跨域；PP 候选按模型层数的约数生成（如 78 层的 13/26/39）。
- **HBM 在途 KV 是硬上限**：批大小 `b` 不超过 HBM 槽位（扣除权重与运行时开销后的槽位），在槽位内二分求解满足 SLA 的最大批；不假设「溢出后读回还能维持并发」。剩余槽位只用于 HBM 前缀布局统计。
- TTFT 按 FIFO 排队：默认 HBM 前缀缓存参与命中，服务间隔按命中后的剩余 tokens 计；按所启用缓存模型的历史前缀命中比例折减重算（新版工作集+复用距离按 profile CDF；无 profile 回退四层容量覆盖），并把命中层读回耗时计入 TTFT。打开“完全重算”时命中=0，服务间隔按全部输入 tokens 计。B 条时第 j 条的完成时间 = j×间隔。均值用 (B+1)/2 个间隔，P50/P75/P95/P99 取实际完成序位（默认 SLA=95 不再等于均值）；再加 PP 首 token 流水填充与交接。
- PD 分离：P/D 各自持有完整权重；P 池按 TTFT 约束求最大批，D 池按 HBM 槽位与 decode 单流约束求最大批；再用 Little's law `并发 = 到达率 × (TTFT + outLen / decodePerStream)` 枚举 `nP/nD`，取并发最大的组合。
- **混合形态补满 GPU**：选定 P/D 主形态后，只有在剩余GPU无法再组成任一主形态实例时，才允许用剩余GPU补入更小的P或D实例；**不主动拆除主实例来制造补位**，也不在剩余GPU仍能组成同形主实例时改成不同形态。补入实例必须自身满足SLA，最终并发放进P/D供给侧重新计算；优先保持同形/满配主形态。一体化形态按整实例复制，剩余卡不足以再放一个实例时保持空闲并说明原因。
- **PD 模式下 KV 分层只服务 P 池**：P 池使用自己的 HBM/G2 及共享 G2.5/持久化层；D 池 HBM 不作前缀缓存，D 输出不回写缓存；关闭 KV 时命中=0。P 池活跃 KV 作为**临时工作空间**预留（新一批同规模请求仍需同等空间，不当作下一批前缀缓存；完成请求的 KV 不保留在 P 池）。参考 SGLang：prefill 完成 transfer 后会 `release_kv_cache(..., checkpoint=True)` 将可缓存前缀交给 radix tree，因此本工具把“活跃工作 KV”和“独立前缀缓存池”分开，不把前一批活跃 KV 当缓存。混合 P 实例按请求吞吐权重加权缓存/TTFT 指标，并另外报告最坏实例 TTFT；全部 P 实例达标才判 P 池达标。**PD 混合 P 命中率采用保守保证态**：每个 P 条目在固定 conc 和实际份额下做自上而下迭代 e←min(e,T(e))，每个假设都重新计算 HBM 带宽，收敛时保证 e≤T(e)；最终 cache/perf/pReq/SLA/stateStats 都由同一个 e 重建，不再按固定轮数迭代，也不会输出乐观不稳定上限。共享 G2.5/持久化池保持按实例数平均分；P conc 仍来自外层预估（本轮不重优化）。

## 工作集 + 复用距离缓存模型（v2.20 起）

**证据与 profile 来源**

- 方法参考 [KVSET（The KV Cache Working Set）](https://arxiv.org/abs/2609.27746) 的 LRU stack distance / 工作集思路，并用 [PrefixBench-H100](https://www.alphaxiv.org/abs/2609.19657) 的工作集/容量比命中趋势做 sanity check。
- 当前内嵌的 profile 由公开 trace 离线计算得到：
  - `chat` / `agent`：来自 [Mooncake FAST'25 trace](https://github.com/kvcache-ai/Mooncake/blob/main/FAST25-release/README.md)（Apache-2.0，512-token block hash `hash_ids` + timestamp）：
    - `chat`：conversation trace，12,031 requests、288,500 block 引用；命中上限约36.6%；
    - `agent`：tool-agent trace，23,608 requests、409,616 block 引用；命中上限约55.3%；
  - `coding`：来自 [CacheWise coding-agent traces](https://github.com/cachewise-project/cachewise-coding-traces)。CacheWise 公开事件提供 session/timestamp、input/cache_creation/cache_read token，但**没有原始 block hash 或 prompt 内容**；因此 `coding` profile 是由真实 coding-agent 会话/token缓存统计**合成重建**的 block trace，不是原始 prompt hash 的精确曲线，界面标注为“近似profile”。当前结果：81 sessions、11,498 unique LLM calls、1,905,075 block 引用；合成曲线命中上限约93.10%，与 trace 实测 block 读命中比例约93.37%相符；50%命中工作集约214 blocks。重建方法写入 profile 元数据。
- profile 元数据（来源/许可证/trace/block size/请求数/命中上限/工作集/近似方法）随结果输出并显示在 KV 面板；不是凭空拟合的常数。可用 `tools/build_mooncake_profiles.py` 与 `tools/build_coding_profile.py` 从公开 trace 重新计算内嵌 CDF/工作集曲线。
- FreeInference/Copilot 等用于场景/行为 sanity check；不用其聚合命中率伪造精确 CDF。当前工作模型已改用 Qwen Bailian trace 的prefix年龄分布和唯一新前缀写入比例；`math/doc/sci/custom` 无对应公开时间年龄profile的场景回退旧容量覆盖并明确标注，不静默套用其他场景曲线。
- `coding` 的 stack-distance工作集曲线仍来自 CacheWise 近似重建（无原始prompt hash）；时间年龄数据来自 Qwen Coder trace（2小时采样，age support≤2h），两者来源和限制分别标注。

**命中计算**

- 每个 block 512 tokens；对场景 profile 查 `命中率 = P(LRU栈复用距离 ≤ 累计可用容量 blocks)`，容量从各层容量字节换算为 block 数。
- 对 HBM → 本地 G2 → 共享 G2.5 → 共享持久化，按**累计容量** CDF 差值计算各层命中比例；HBM/G2本地、G2.5/持久化共享池按参与 P 实例公平分摊（第一版 partitioned-shared 近似）；当前 PD 只对 P 池应用前缀缓存模型，D 池不变。
- 每层读写带宽、读回耗时入 TTFT、读回慢于重算按重算、活跃请求 KV 临时空间扣除等规则保持不变；命中比例不再使用“当前并发×历史长度÷容量”的需求覆盖。
- 工作集模型下，未命中历史前缀与当前新增提示词完成后写入最快可写层（completed prompt prefix 可被未来请求复用）；输出 token 不缓存。旧容量覆盖模型仍只写入未命中历史前缀。该模型不模拟逐请求用户会话/LFU 精确淘汰；持久化层当前用 LRU 栈距离近似，非精确 LFU（后续需单独 trace/频率模型）。`coding` 的 profile 是 CacheWise token/session统计重建的近似值（无原 prompt hash）；math/doc/sci/custom 无 profile 场景回退旧模型；切换模型/场景会重新计算所有相关指标。

## 时间/年龄缓存模型（v2.25 起）

**为什么改成时间年龄口径**

之前的工作集CDF只看LRU复用距离，不包含请求到达量、换批和旧前缀年龄。它会在HBM容量很大时把全部复用判为可命中，无法体现“每小时大量新请求把旧前缀挤出HBM、旧KV在G2/G2.5/持久化里”的场景。

**Qwen Bailian实证画像**

数据来自 [Qwen-Bailian Anonymous Dataset](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon)（Apache-2.0，2小时单集群采样；block=16 tokens，含timestamp/hash_ids/chat结构）：

| profile | trace | requests/2h | requests/h（trace全局） | 中位到达间隔 | mean input | 新前缀比例(novel ratio) | seen block fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| chat | traceA To-C | 43,058 | 21,530.6 | 0.113s | 2,331 | 40.3% | 59.8% |
| agent | traceB To-B | 172,800 | 86,400.4 | 0.028s | 915 | 38.8% | 61.5% |
| coding | Coder | 43,011 | 21,508.8 | 0.115s | 5,748 | 33.7% | 66.4% |
| math | Thinking | 10,812 | 5,412.2 | 0.369s | 4,763 | 53.9% | 46.2% |

年龄桶为“已见prefix block访问”的年龄占比（<1min/1–5min/5–15min/15–60min/1–2h）；profile中保存实际比例。年龄数据只覆盖trace的**2小时support**；超过此范围的长尾没有实证数据，不外推成“一周必命中”。

**计算**

```text
每实例当前请求率 = 结果总请求率 / 缓存实例数（PD为P实例数）

novelRatio × 当前inLen × 每token KV = 每请求唯一新前缀KV
U_hour = 每实例当前请求率 × 每请求唯一新前缀KV

当前每实例并发 B（P侧为P实例平均conc）
batchesPerHour = 每实例当前请求率 × 3600 / B
batchIntervalSec = B / 每实例当前请求率

各层累计容量 C_cum ÷ U_hour = 该累计容量可保留的时间（秒）
年龄CDF(保留时间) = 年龄≤该时间的已见block比例 × seenFraction
层命中 = 年龄CDF(累计到该层) − 年龄CDF(累计到上一层)
```

命中后仍受各层读回耗时、读带宽、读回慢于重算、写带宽、活跃KV临时空间等约束；最终TTFT/SLA/并发/形态用新的分层命中反馈求解。请求换批周期、每小时批数、每请求/每小时唯一新前缀写入、各层保留时间显示在KV面板。

**支持范围/限制**

- Qwen trace的年龄分布能支撑分钟级/小时级缓存行为；不能支撑1天/1周精确年龄分布；
- coding-agent长尾可参考CacheWise/FreeInference/Copilot统计，但当前模型不把请求间隔直接当作block年龄；
- 持久化LFU仍按LRU/逐层近似；共享池按实例公平份额；
- doc/sci无对应公开trace时回退旧容量覆盖并标注，不能伪装成经验profile；
- 当前KV保存周期按“总容量 ÷ 每实例请求率 × 每请求唯一新前缀写入”显示（无年龄profile时退回每请求写入KV）。
- **最终P实际SLA保护**：实际P份额/年龄缓存算出后若P侧SLA失败，会保守下调P并发并重算实际缓存/stateStats，避免缓存命中反而令PD被自动模式误判为不可行；HBM缓存不应让最终并发低于完全重算。层叠对比中的“计算量 tok/s”=新算prefill+decode，不含命中复用；缓存使这个计算量下降是预期现象，不代表服务能力变差。

## 计算口径

```
每 token KV     = 模型 KV/indexer 字节 profile（GLM/Qwen 元素×精度；Kimi packed 656B/row；
                  DSV 原生 FP4+scale；Flash indexer 11层/Kpool4 + FP8 scale）
每请求固定状态  = (conv 历史×2B + recurrent 矩阵×4B) × 5 个运行时 mamba 槽（Qwen/Flash/Kimi）
每请求 KV       = 上下文 × 每 token KV + 每请求固定状态
每卡显存需求    = (实例权重占用 + 常驻 KV) ÷ 实例 GPU 数
KV/state 分流   = KV 按 kvShard=PP×min(TP,kvh) 或 DPA=PP×TP 切分；state 另按
                  stateShard=PP×min(TP,linear_value_heads) 切分，二者不能共用除数

prefill 每 token FLOPs = 2 × prefill 激活参数 + 2 × 注意力层 × qheads × attnDim × 有效 prefill 上下文
chunkTokens     = min(8192, inLen)
每级 chunk 时间 = chunkTokens ÷ (TP×PP×单卡算力×η_prefill ÷ 每 token FLOPs) + 该 chunk 的 TP all-reduce 时间
prefill 单流吞吐 = chunkTokens ÷ 每级 chunk 时间（B=1 参考）
prefill 聚合吞吐 = 单流吞吐 × prefillConcurrencyFactor(B, shape)
                  PP>1 / DPA / TP≤2：B=1/2/4/8 → 1 / 1.075 / 1.105 / 1.15（之后饱和）
                  纯 TP≥4 卡：因子=1（实测 c1→c4 基本持平）
TTFT 均值       = FIFO 均值服务时间 + (PP−1)×每级 chunk 时间 + 交接
                  （服务时间 = 新增 tokens ÷ 当前并发下的有效 prefill 吞吐）
TTFT P95        = ceil(0.95×B)×服务时间 + (PP−1)×每级 chunk 时间 + 交接

decode 每步    = max(显存腿, 算力腿) + 逐层通信 + MoE all-to-all
显存腿         = [每卡权重 + 单 microbatch KV 读取 + GDN/KDA 状态读写(2×槽×B)] ÷ 单卡带宽
               （DPA attention 权重按每卡复制；普通 TP 按 TP 切分；state 用独立 stateShard）
算力腿         = 批大小 × 每 token decode FLOPs ÷ (TP × PP × 单卡算力)
decode 单流    = 1 ÷ (每级步长 × PP + 交接) × η_decode × PP 均衡 × PD 折损 × 并发成本(B)
并发成本(B)    = MoE 或稠密 PP：decodeConcurrencyFactor(B)；稠密 TP/DP：1
平均 decode    = 单流 × (1 − stall)，stall = ρ×(B−1)/B（PD 的 D 池为 0）
```

- **chunk prefill + 有限并发增益**：单流 MoE `η₁ = 0.0561`（GLM 实测锚点），稠密 `η₁ = 0.85`；多流参考平台 `η∞ = 0.45` 不再作为无限上限。每个 chunk 的算力时间与 TP all-reduce 时间相加，消息量 = `chunk × hidden bytes`；PP 稳态吞吐由最慢 stage 决定，首 token 另加 `(PP−1)×stage` 的流水填充。聚合 prefill 不再恒定：PP>1、DPA、TP≤2 的形态在 B=1/2/4/8 按 `1 / 1.075 / 1.105 / 1.15` 提升后饱和；纯 TP≥4 卡按实测持平处理，因子=1。来源是 Qwen3.8-27B 4×4090 冷 prefill 的有效 c1/c4 点（PP2 7,327→8,095 tok/s、DP2 每副本 B1→B2 4,283→4,604 tok/s、PD 4,178→4,428、TP4 4,756→4,532），c8/c16 受测试并发封顶影响的点不用于拟合。
- **decode 并发成本与聚合吞吐**：MoE 用实测争用因子 B=1/2/4/8/16 → `1 / 0.888 / 0.623 / 0.553 / 0.470`（来自 LocalMaxxing GLM-5.3 / vLLM 0.29）；稠密 TP/DP 的逐请求 state/KV 已按字节随 B 线性计入显存腿，不再叠乘 MoE 曲线（因子=1）；稠密 PP 保留流水线气泡因子。该因子改变 decode 单流速度，但聚合 decode 吞吐 = 单流速度 × B，随并发上升后饱和；GLM 实测聚合 decode B=1/2/4/8/16 为 170→296→395→662→1,057 tok/s，模型按同一曲线回归。集群总吞吐取 prefill 与 decode 两条腿的较小值，因此会随并发上升，直到瓶颈切换/饱和。
- **KV/state 的模型结构口径**：GLM-5.3 的 KV 与 indexer 元素/精度与参考一致；Flash 的 indexer 按 11 个 DSA 层 `index_kpool=4` 折算为 352 元素/token + FP8 scale 11B/token；Kimi 的 FP8 默认使用 SGLang packed MLA 656B/row×24 + indexer 3072+96B scale/token；DSV 默认使用原生 FP4 global（720B/tok）+ MXFP4 indexer（170B/tok，含 scale），其 SWA(128) 固定项按参考默认 `bounded replay` 不计；Qwen 的 full-attention KV 与参考元素一致。线性状态拆成 conv（BF16）/recurrent（FP32）分别计字节，并保留运行时 5 个 mamba 槽；state 按 linear value heads 独立切分（`stateShard`），不再借用 KV 的 `kvShard`。
- **prefill 注意力按因果平均上下文计**：h 为当前有效命中（开启 KV 时=历史前缀占比；关闭时=0），平均看 `inLen × (1+h)/2`；冷启动参考仍看 `inLen/2`；DSA 按 top-k。
- **decode 平均速度计入其他请求的 prefill 插空**：停顿比例按 `rho × (B−1)/B` 计，rho 中的 prefill 时间使用当前并发下的有效 prefill 吞吐（含有限并发增益）；平均 decode 与 P95/P99 峰值都扣；B=1 时不把自身 prefill 当停顿；PD 的 D 池隔离，不扣此项。P99 峰值另留 `stall × (1+1/B)` 的有限批次余量，封顶 0.90。
- **PP**：PP 必须整除层数，层数不均按最重 stage 扣效率；chunked prefill 用稳态流水 + 首 token 填充；稠密 decode 保留 PP 并发成本，MoE 走统一争用曲线。
- **历史前缀命中默认由 HBM 前缀缓存计算**：输入框「历史前缀占比」= `histLen / (histLen + newLen)`；默认 HBM 前缀缓存参与命中，打开负载区“完全重算”后有效命中=0，所有输入 tokens 重新 prefill（TTFT 与 decode 的 prefill 插空均按全部输入计）。
  - HBM 前缀池 = HBM 总预算 − 权重 − 运行时开销 − 当前并发活跃请求 KV；活跃请求 KV 完整占用，下一批不复用，只有剩余前缀池可供复用；
  - 需求 = 当前并发数 × 历史前缀 token 数 × 每 token KV；只缓存历史前缀，不缓存新提示词/输出；
  - 按 HBM → G2 → G2.5 → 持久化顺序逐层容量覆盖；历史前缀覆盖率 = `min(1, 各层可用容量/需求)`，受各层有效读写带宽和“读回慢于重算按重算”约束；共享层（G2.5/持久化）按参与实例均分集群容量份额，不每个实例重复使用完整集群容量；
  - 总输入 token 命中率 = 历史前缀覆盖率 × 历史前缀占比；prefill 重算 tokens = 历史前缀×(1−覆盖率)+新提示词；
  - 读回耗时计入 TTFT；未命中历史写入最快可用层，消耗写带宽；缓存已热、稳态，按 token 比例覆盖，不模拟 LRU/逐条淘汰；读回时间不短于重算的层按重算；
  - 每个候选形态/并发迭代计算容量→命中→TTFT/SLA，并扫描候选并发以应对命中率与 HBM 余量的非单调耦合。
- **有效带宽**：HBM 读/写带宽 = GPU HBM 带宽扣除活跃请求占用；G2 = min（节点 DDR 内存带宽, 单 GPU PCIe × 可用 GPU），本节点私有；G2.5 受每节点 RDMA 带宽限制，集群共享；持久化存储受设备总带宽与每节点存储网络带宽共同限制，集群共享。共享层按 P/实例公平份额分配容量与带宽，读与写共享层带宽；输入为 0 的带宽在缓存、NV/RDMA 计算与 PD 交接路径都保持 0（不静默变可用）。写回目的层选择“有效写带宽最高”的可用层，而不是固定顺序取第一个；只有实际落到持久化层的写入才计 SSD 磨损。
- **容量守恒与求解回写**：PD 混合 P 池按实际 P 实例的 GPU/节点占用计算本地 G2 容量；G2 按“每实例至少占一个节点”取 ceil(实例GPU/节点GPU) 个节点的 G2 容量/带宽，若实例总节点超过集群则按集群总量等比例缩放。共享 G2.5/持久化池按实际 P 实例数公平分份额，并按形态 readers 限制路径带宽（G2: readers×PCIe；G2.5: readers×RDMA；持久化: readers×节点存储网络）。最终实际 cache/eff 会回写重算每条 P 的 perf/pReq/SLA，再重算 stateStats/rate/conc/tput；不是输出后处理。`kv.tiers` 与缓存 layers 由同一最终实例份额生成。混合 P 的缓存/TTFT/P95/P99/Q 按请求吞吐加权，另报最坏实例 TTFT；所有 P 实例都达标才判 P 池达标。
- **固定点与固定并发**：缓存命中率迭代收敛时使用同一轮 perf/cache/TTFT；震荡时按保守最低命中率继续重评（最多80轮），直到 perf 的命中率假设与封顶后的 cache 命中率一致（层覆盖/readMs/写入量与命中率一致）；若仍未一致，回落到 e=0 的完整一致保守态并提示，不会拼接不同轮次；PD 混合 P 改为主推自上而下保守保证态，不展示乐观不稳定上限。固定并发页面同时展示“观察均值”和“SLA判定值（当前分位）”；红色达标判定与总时长检查按 SLA 判定值。`perGPUMem` 按 per-GPU KV 分片与独立 stateShard 计算。稀疏并发扫描只在新 B 大于当前 Bsla 时更新 bestVal，并在扫描结束用 evalAt(Bsla) 对齐。
- **KV 分层输出**：每层显示可用容量（每实例份额）、需求覆盖率、读写带宽、读回耗时、每请求读写量；不再使用旧“全命中/下层不参与”的简化口径。SSD 写入量只计未命中历史前缀的缓存回填（不写新提示词/输出）。
- **分层开关与叠加对比**：HBM 默认启用；G2/G2.5/持久化各自由开关控制，默认关闭；打开“完全重算”时全部前缀缓存关闭。输出按 HBM→G2→G2.5→持久化只对已启用且有容量的层做累计对比；每个累计配置用同一 SLA/推荐目标重新求解（auto 模式重新比较不分离/PD），因此能分别看到每层带来的覆盖率、TTFT、并发/吞吐与形态变化。


## 实测校准（2026-12）

### GLM-5.3 FP8 / 8×H200 / vLLM 0.29

来源：[LocalMaxxing GLM-5.3 benchmark](https://www.localmaxxing.com/hi/inference-benchmarks/cmvq4jbo506l8ng01l6frbeav)。页面启动是**纯 TP8**（无 DP attention）、`ctx=262144`、BF16 KV、`gpu-memory-utilization=0.88`、`dtype=bfloat16`、`speculative dflash=7`。回归工况取页面 decode 曲线同口径：FP8 权重、BF16 KV、8K 入 / 4K 出、历史前缀 0、HBM 8 卡，`tpForce=8,ppForce=1` 约束纯 TP8。

| decode 总吞吐 (tok/s) | B=1 | B=2 | B=4 | B=8 | B=16 |
|---|---:|---:|---:|---:|---:|
| 模型 | 164.2 | 284.2 | 389.6 | 661.6 | 1038.4 |
| 页面实测 | 170.2 | 295.6 | 394.9 | 661.9 | 1056.5 |
| 残差 | −3.5% | −3.9% | −1.3% | ≈0% | −1.7% |

- **decode 权重效率**：H200 `decodeEff=0.80`（其他卡默认 0.75）由这组曲线反推；这是硬件/引擎可达带宽效率，不是把 workload 整体乘一个拟合系数。旧 DPA 权重漏算复制导致 decode 被高估 13–27%，现在 DPA 的 attention 权重按每卡复制、普通 TP 才按 TP 切分；B=1 纯 TP8 权重 5.14 GB，DPA 权重 16.57 GB。
- **prefill chunk 吞吐**：模型单流（B=1 参考）约 **9805 tok/s**；纯 TP8 无额外并发因子，聚合吞吐在该形态保持单流水平。页面单请求 prefill：8K 11,893、64K 10,673、262K 7,887 tok/s，残差分别约 −17.6% / −8.1% / +24.3%。长上下文的 DSA/indexer 扫描没有完全建模，这是 prefill 残差的主因；页面 warm TTFT 不含冷 prefill，所以不拿 warm TTFT 去拟合冷启动。
- **容量边界**：8K BF16 KV 模型 20 槽（页面 c16 可行、c32 超限）；16K 10 槽（c8 可行、c16 超限）；32K 5 槽（c4 可行、c8 超限）；128K 1 槽（c1 可行）。64K 模型 3 槽而页面 c4 仍可行、251K 模型趋近 0 而页面 c1 可行，容量侧在长上下文边界偏保守，保留为已知误差。
- **DPA 推荐**：页面同口径 hist0 下，纯 TP8 / TP8PP1 的 B8 达 SLA，`tpsQ≈82.6`；设 TTFT SLA=1s、decode SLA=80 自动推荐纯 TP8 B1。开启 KV 后按四层容量覆盖命中；默认 coding 场景 HBM 足够覆盖历史前缀时 DPA 不再因 HBM 缓存槽位优势被优先选中，H200 单机通常推荐纯 TP8。打开“完全重算”时命中=0，推荐可能回到 DPA/纯 TP 按无缓存竞争，且 SLA 更易不达标。DPA 仍作为候选，按 decode 吞吐与权重内存竞争胜出；需要核对纯 TP 实测形态时可用 hist=0 或固定 TP/PP。
- **D-only 理论天花板**：只做诊断、不参与推荐/求解。资源单位为GPU槽位，枚举 D 形态并用无界背包混合实例；分别求 `max Σ n_inst × B_D`（并发）和 `max Σ n_inst × B_thr × decodePerStream(B_thr)`（decode tok/s）；并发用满足 SLA 的最大活跃批 `B_D`；吞吐则对每个形态在满足 SLA 的 batch 范围内找 `batch × 单流 decode` 的峰值（小范围全扫描；大范围32点采样+邻域细化），因为最大 SLA batch 不一定是最大总吞吐 batch。它使用 `kind="donly"`：不含 PD 的 0.88 折损、不含 prefill 插空，也不使用前缀命中。输出给出对应纯D组合、HBM槽位/剩余、瓶颈和当前方案活跃批对比。注意：它只是“无 P、无前缀、KV已就绪”的 decode 活跃上界，不等同于含 P 队列的总在途请求数；也不能直接当作可部署方案。
- **测试上限不进入模型**：报告里的 `--max-running-requests`、`--max-total-tokens` 只是跑测试的波次封顶；计算器仍按生产不限并发、按推荐形态求解。

### Qwen3.8-27B-INT4 / 4×4090

报告与原始运行：[冷 prefill 报告](../tokpress_bench/report_cold_prefill_20261218.md)。工况为 prompt 56,000 / decode 700 / hist=0；启动 `mem-fraction-static=0.60`、`chunked-prefill-size=8192`、`kv-cache-dtype=fp8_e4m3`、`--max-mamba-cache-size=160`。每 running request 需要 5 个 mamba 槽（每 rank 每槽约 80.5 MB），对应模型每请求固定状态 5×156.88 MB。回归用 `nvBW=30 GB/s, memUtil=60, int4权重, fp8 KV, 5槽`。

| 形态/并发 | 实测 TTFT 均值 / P95 | 模型 TTFT 均值 / P95 | 有效 decode tok/s（完成均值−TTFT） | 模型单流 decode |
|---|---:|---:|---:|---:|
| TP4 c1 | 11.77 / 11.77 s | 9.64 / 9.64 s | 125 | 149.6 |
| TP4 c4 | 28.25 / 46.70 s | 24.09 / 38.55 s | 47.3 | 55.4 |
| PP2 c1 | 7.64 / 7.64 s | 8.24 / 8.24 s | 66.7 | 81.7 |
| PP2 c4 | 17.66 / 26.65 s | 17.31 / 27.07 s | 28.0 | 33.7 |
| DP2/副本 B1（全局 c1） | 13.08 / 13.08 s | 14.37 / 14.37 s | 85.7 | 81.8 |
| DP2/副本 B2（全局 c4） | 18.51 / 24.32 s | 20.06 / 26.74 s | 44.5 | 49.3 |

- 以上六个 c1/c4 有效点 TTFT 均值/P95 残差在 ±18% 内，decode 单流相对有效速率在 ±22% 内；报告另有“单流 decode 速率”表（在 decode 窗口内计，不受全部排队影响），与完成均值−TTFT 推导的有效速率是不同口径，不混用。
- c8/c16 的 TP4/PP 受测试启动 `max-running-requests=4` 的波次排队，DP c8/c16 也超过每副本 4 个有效运行位；这些点不能证明或否定生产理论 B8/B16，本次验证只采用 c1/c4 有效点。
- 聚合 prefill（报告口径 = Σprompt ÷ 最慢 TTFT）实测 PP2 c1→c4 7,327→8,095 tok/s（+10.5%）、DP2 每副本 c1→B2 约 4,283→4,604（+7.5%）、PD 4,178→4,428（+6.0%）；TP4 4,756→4,532 持平/下降。计算器用 `PREFILL_CONC_POINTS` 的有限饱和曲线建模 PP>1/DPA/TP≤2，纯 TP≥4 卡保持单流吞吐，避免把 TP4 已饱和的算力乘 B。
- TP4 的 c1 冷 prefill 与 decode 仍偏高约 18–20%（模型按固定带宽效率估计）；PP2/DP c1/c4 与 state 读写方向一致。`max-mamba-cache-size=160` 是测试启动容量上限，不写入计算器；模型以每请求 5 个运行时 mamba 槽的物理需求计容量（参考 logical payload 只算 1 个 prompt-end checkpoint，口径不同）。

### 旧 2×4090 标定锚点

Qwen3.8-27B-INT4、TP=2（2×RTX4090，每卡 24GB、BF16 165 TF、1008 GB/s）：冷启动 TTFT（56,000 tok）模型 **14.22 s** 对实测 **13.08 s**（+8.7%）；prefill 单流约 **3938 tok/s**；decode 单流 B1 模型 **81.8 tok/s** 对实测 **86.5 tok/s**（−5.4%）。稠密 decode 不叠乘 MoE 争用曲线，`η_decode=0.75`、`η_prefill=0.85`；GDN state 每步读写、conv/recurrent 字节和按 linear value heads 的 TP/PP 切分已计入。

## 数据来源

- **逐一核对的 HuggingFace 快照（2026-12-18）**：

| 模型 | HuggingFace 仓库 | HF safetensors 逻辑总参数 | HF 默认权重格式 | 实测张量字节（`metadata.total_size`） | checkpoint 文件大小（含 header/索引） | 计算器文本激活 |
|---|---|---:|---|---:|---:|---:|
| Qwen3.8-2.4T-A95B | [Qwen/Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/tree/4f885e51d6bbfee5866446d56d3f96f336c39723) | 2,446,182,725,504 | 全量 BF16 | 4,892,365,451,008 B | 4,892,365,787,113 B | 95.287866752B |
| GLM-5.3 | [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3/tree/ba32f8c19c8738e2c57c71798c601d477a7bf844) | 753,329,940,480 | FP8 E4M3（block 128×128）+ BF16 非量化 | 755,617,140,416 B | 755,643,409,571 B | 41.081816832B |
| GLM-5.3-Flash | [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/46a050bec13002ad29ee795c16e61cf4fa3c4a9c) | 321,323,031,390 | FP8 E4M3（block 128×128）+ BF16 非量化 | 328,326,771,576 B | 328,345,862,285 B | 17.426254846B |
| DeepSeek-V4.1-Flash-1017 | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e749518) | 763,205,315,794 | FP8 + FP4 打包专家（`expert_dtype=fp4`） | 510,286,023,000 B | 510,304,178,606 B | 16B（prefill 8B，技术报告） |
| Qwen3.8-27B | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) | 27,781,427,952 | 全量 BF16 | 55,562,855,904 B | 55,563,118,992 B | 26.895998464B |
| Kimi-K3.1-Pro | [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/c51ef0766d2cef8b78c972f97710245f9866c939) | 2,780,110,363,392 | MXFP4 打包路由专家（group 32）+ BF16/F32 非专家 | 1,561,217,377,280 B | 1,561,352,937,446 B | 97.555813696B |

文本激活由 HF 模型类在 meta device 上的模块参数求和（GLM-5.3-Flash 用 `Glm5NextModel`，Kimi 用 safetensors 头验证 latent-MoE 形状）；`attnParams` 同样按模块求和，避免旧版只数 16 层 GQA / 11 层 MLA 而漏掉 GDN、KDA 与 indexer。
- 总/激活参数：逐一读取 HuggingFace 的 `config.json`、`model.safetensors.index.json`/safetensors 头与权重总量（2026-12-18）。总参数为 HF checkpoint 全部逻辑参数；激活参数按文本主干每 token 实际参与的权重求和，含 embedding + lm_head，再扣除它们得到 prefill 激活参数。视觉塔、MTP/草稿权重不计入文本激活；DSV4.1 的 `active=16B`（prefill 8B）仍采用技术报告口径，HF 总参数含 Engram 与 Draft/MTP。
- 模型表内 `attnParams` 是该模型全部注意力模块权重（含线性注意力 GDN/KDA、DSA indexer），`expertParams` 只含可被 EP 切分的 routed experts；shared experts 留在其他权重中，避免 EP 复制时误把它们当切分项。
- 已核实的关键值：Qwen3.8-2.4T-A95B 总 2.446T / 激活 95.29B；GLM-5.3 总 753.33B（含 MTP，主干 743.38B）/ 激活 41.08B；GLM-5.3-Flash 总 321.32B / 文本激活 17.43B；DeepSeek-V4.1-Flash-1017 总 763.21B / 原生权重 510.30GB / 激活 16B；Qwen3.8-27B 总 27.78B / 文本激活 26.90B；Kimi-K3.1-Pro 总 2.780T / 文本激活 97.56B（模型卡 104B 为含多模态口径）。
- **默认权重精度来自 HuggingFace checkpoint，不再一律按 BF16**：`MODELS` 每个模型有 `defaultWq`/`weightBytes`/`nativeLabel`，切换模型时 UI 自动选默认精度；用户仍可手动改成其他精度。默认值来自各仓库 `config.json` 的 `quantization_config` 与 safetensors 头，`config.dtype=bfloat16` 只是计算 dtype，不能把这个字段当成实际权重存储类型。
  - Qwen3.8-2.4T / Qwen3.8-27B：safetensors 全是 BF16，默认 `bf16`；张量字节分别为 4,892,365,451,008 B / 55,562,855,904 B，与参数 × 2 一致。
  - GLM-5.3：`quant_method=fp8`、`fmt=e4m3`、`activation_scheme=dynamic`、`weight_block_size=[128,128]`；实际张量约 751.226B 个 FP8 元素 + 2.104B 个 BF16 元素 + F32 scale，默认 `fp8`，`metadata.total_size=755,617,140,416 B`。GLM-5.3-Flash 同为默认 FP8（314.397B F8 + 6.926B BF16 + F32 scale），张量 328,326,771,576 B。两者在激活权重中分别按 `activeBytes=43,108,245,504 B`、`23,729,718,782 B` 计（按 safetensors 头中文本主干的 BF16/F8 权重折算，不计 GLM-5.3 的 layer 78 MTP 草稿层与 Flash 的视觉塔/MTP）；attention 权重存储字节分别为 `attnBytes=13,076,073,024 B`、`11,008,841,728 B`。
  - DeepSeek-V4.1-Flash-1017：`quant_method=fp8`、`expert_dtype=fp4`、`weight_block_size=[32,32]`、`scale_fmt=ue8m0`；专家按 FP4 打包，默认 `fp8` 选项使用原生混合字节 510,286,023,000 B（不是 763B 参数 × 1B）。
  - Kimi-K3.1-Pro：text config 的 `compressed-tensors/mxfp4-pack-quantized`，group_size=32；U8 路由专家共 2.722T 逻辑参数，存储为 0.5 B/参数 + 1 B/32 参数 scale = 0.53125 B/参数，即 1,446,456,066,048 B；其余 BF16/F32 为 114,761,311,232 B，总计 1,561,217,377,280 B。默认 `fp4` 选项使用原生字节，激活权重 123,700,456,064 B、attention 权重 56,770,374,272 B。
- 非默认精度仍按 `total × B/参数` 的均匀量化近似（例如把 GLM FP8 仓库手动切到 BF16 是按均匀 BF16 估算，而非仓库实际文件）；`weightBytes` 取 safetensors index 的 `metadata.total_size`（张量数据字节），checkpoint 文件大小还含 header、scale/index 等文件开销。
- **KV/indexer 结构**（2026-12-18 对照 kvcache.ai/HF config 修正）：模型表有 `kvElem`/`idxElem`、`defaultKq`、`idxFixedBpe`/`idxScaleBytesPerToken`、`kvPackedBytesPerToken`、`nativeKvBytesPerToken` 等字段；`kvProfile()` 统一生成 KV 与 indexer 的每-token 字节，decode KV 读量也使用同一 profile（不再按 `(kvElem+idxElem)×同一 BPE`）。
  - Qwen：KV 元素×精度（BF16 94208 / 65536 B/token）；无 indexer。
  - GLM-5.3：KV 44928 + indexer（21 个 full indexer 层）2688 元素，indexer 随 `kq`；FP8→47616，BF16→95232 B/token；参考默认 BF16，本工具默认部署 FP8。
  - GLM-5.3-Flash：KV 5632 元素；indexer 11 层 ×128÷`index_kpool=4`=352 元素/token + FP8 scale 11B/token=363；KV FP8→5995，BF16→11627（参考默认 BF16）；HF checkpoint 的 indexer 权重只在 layers 3,7,...43 + MTP layer45，`indexer_types` 45 个 full 是歧义字段。
  - DeepSeek-V4.1：原生 global FP4 压缩 cache 720B/token + MXFP4 indexer 170B/token（含 90B scales）=890B/token；SWA(128) 固定项默认不计，`fixedReqBytes=0`，不再把 SWA 当线性状态乘 5 槽。
  - Kimi：KV 13824 元素，但默认 packaged FP8 MLA 656B/row×24=15744 B/token；indexer 24×128 FP8=3072 + 128D-group scale96B/token；合计18912；非 packed FP8 为13824+3168=16992。
- GPU 算力：厂商公开**稠密**值（稀疏值 ÷2）。
- 海光 S2000 为未发布参考值：FP4 2.66 PF / FP8 1.33 PF / BF16 0.665 PF / 144 GB / 3.4 TB/s。

## 与 kvcache.ai KV Cache Size Calculator 的对照

参考：[KV Cache Size Calculator](https://kvcache.ai/tools/kv-cache-size-calculator/)。其口径是**逻辑 KV payload**：TP=1，不含模型权重、allocator/page padding、transient runtime buffers，也不评估 prefill/decode 吞吐、排队、SLA 或 PD。它按 HF config/服务代码为 76 个模型手写结构公式，并提供 indexer precision、draft/SWA、linear-attention state、recurrent precision 等选项。

同精度、同模型结构对比（8192 tokens，1 sequence，参考 `calculate()`）：

| 模型 | 参考默认/所选 KV+indexer B/tok | 本工具部署默认 B/tok | 说明 |
|---|---:|---:|---|
| Qwen3.8-2.4T-A95B | 94208（BF16） | 94208（bf16） | 完全一致 |
| GLM-5.3 | 95232（BF16）/47616（FP8） | 47616（fp8） | BF16 参考基线=95232；本工具部署默认 FP8 |
| GLM-5.3-Flash | 11627（BF16 KV+FP8 idx）/5995（FP8 KV） | 5995（fp8） | BF16 KV=11264 + idx363=11627；默认 FP8 与参考 FP8 一致 |
| DeepSeek-V4.1-Flash-1017 | 890（固定原生 FP4+MXFP4） | 890（fp4） | SWA 默认不计；旧版 FP8 默认1600B/tok + SWA×mamba5 已修 |
| Qwen3.8-27B | 65536（BF16） | 65536（bf16） | 完全一致 |
| Kimi-K3.1-Pro | 18912（packed FP8+FP8-g128 idx） | 18912（fp8 packed） | 旧版缺 packed row/indexer scale 已修 |

线性 state（参考逻辑 = 1 个 prompt-end checkpoint；本工具运行时 = 每请求 5 个 mamba 槽）：

| 模型 | 参考 state/seq（默认精度） | 本工具每槽 state | 运行时 state/req |
|---|---:|---:|---:|
| Qwen3.8-2.4T | 297,885,696 B（BF16 recurrent）/ FP32 587,292,672 B | 587,292,672 B（conv BF16 + recurrent FP32） | 2,936,463,360 B |
| Qwen3.8-27B | 78,446,592 B（BF16）/ FP32 153,944,064 B | 153,944,064 B | 769,720,320 B |
| GLM-5.3-Flash | 147,619,840 B（KDA conv BF16+recurrent FP32） | 147,619,840 B | 738,099,200 B |
| Kimi-K3.1 | 449,372,160 B（KDA conv BF16+recurrent FP32） | 449,372,160 B | 2,246,860,800 B |

**结论**：
- 在重叠的 KV payload 结构上，**kvcache.ai 更准确、更来自模型结构**：它区分 indexer pool/shared 层、packed MLA row、FP4/MXFP4 scales、SWA 与线性状态；本次修正后本工具的 per-token KV/indexer 与参考同精度一致（Flash indexer 的 tail 不单独算，最多约0.05%–0.8%，不作为默认差异）。
- State 总量不同主要是**口径差**：参考只算逻辑 1 checkpoint（Qwen 默认 BF16 recurrent），本工具为了 HBM/吞吐按 SGLang runtime 每请求 5 槽并采用 conv BF16 + recurrent FP32（Qwen config `mamba_ssm_dtype=float32`）；两套数字都保留，不把5槽改成1槽。stateShard 修正后，Qwen2.4T TP8/Flash/Kimi 不再把 state 按 KV 的 MLA kvh=1 复制。
- 本工具的额外层（prefill/decode 曲线、FIFO/TTFT、SLA、PD、并发推荐、KV tier 展示）参考工具不覆盖；这些是模型近似而非参考可证伪的“KV payload 错误”。其中 `prefillConcurrencyFactor`（PP/DPA/TP≤2 的1/1.075/1.105/1.15）与 `decodeConcurrencyFactor`（GLM H200/vLLM 0.29）是实测锚点启发式；`mambaSlots=5` 是 SGLang runtime 假设（不同文档有1/3/4/5槽，本工具锚定56K/8192+max-mamba-cache-size=160实测）；这些不应与 KV 结构精度混为一谈。
- 本次确认并修正的 KV 错误：Flash `idxElem=5760`（45×128，按每token）→11层/pool4=352+FP8 scale11；Kimi 缺 packed row128B/row×24与indexer scale96（且conv按FP32多计）；DSV 把SWA(128)当mamba state×5且默认KV误用FP8；state 用 kvShard 而不是 stateHeads切分。GLM-5.3和Qwen full-attention KV原本与参考一致。


## 已知边界

- 一体化与 PD 的并发都受 HBM 槽位约束；PD 的 D 池排队等待时间未计入 TTFT。打开“完全重算”时前缀命中=0；默认按所启用缓存模型/四层容量覆盖、读写带宽与读回耗时求历史前缀命中，并迭代并发/形态；模型不模拟 LRU/逐条淘汰、复用间隔和请求共享去重；缓存固定点若不收敛会取保守最低命中率并提示。PD 的 P 池下层共享份额按最大可能 P 实例数保守估算，实际 P 实例更少时更宽裕；P 活跃 KV 作临时工作空间预留，不作为可复用前缀；混合 P 输出为按请求吞吐加权的缓存/TTFT，另报最坏 TTFT；D 输出不回写缓存。固定并发观察目前仅支持一体化形态；当前推荐/指定为 PD 时输入并发数会明确报错并提示切回不分离。
- decode 单流是逐层 roofline + 通信的估计，高度稀疏 MoE 的真实值波动较大。
- **并发与性能是模型近似**：prefill 按 chunk 算力+TP 通信并 FIFO 排队；聚合 prefill 的有限并发增益来自 Qwen3.8-27B/4×4090 的 PP/DP/PD 有效点，纯 TP≥4 卡不启用，B=8 后饱和于 1.15×。decode 的 MoE 争用曲线来自单一 GLM-5.3/H200/vLLM 基准族，聚合 decode = 单流 × B 随并发上升后饱和。换模型、换引擎、换 KV 精度、换并行策略或调度器会改变真实争用。模型未覆盖动态路由、专家负载不均、kernel launch、CPU 调度、网络抖动、长上下文 DSA/indexer 扫描（262K prefill 残差约 +24%）；H200 `decodeEff=0.80` 和 4090 `η_decode=0.75` 是实测反推的可达带宽效率，不能当作通用物理 MFU 上界。GDN/KDA 5 槽、容量边界在 64K/251K 的 1 槽级偏差见校准节；state 与 KV 分 shard 后，Qwen/Flash/Kimi 的槽位与显存腿会比旧版略高/更准确。固定并发输入的是**每实例** B，不是整个集群的总在途请求数。
- 打开“完全重算”时命中=0；默认 HBM 前缀缓存参与命中，按缓存模型/四层容量覆盖、读写带宽和读回耗时求历史前缀命中率（简化稳态模型，不含逐请求 LRU/LFU/共享去重）。HBM 前缀池是扣除活跃请求 KV 后的独立余量，活跃请求下一批不可复用；只缓存历史前缀，不写新提示词/输出，SSD 写入量只按未命中历史前缀回填计；读回时间不短于重算的层按重算。
- **参考 logical 口径 vs 本工具 runtime 口径**：kvcache.ai 的 KV 大小不含权重、allocator/page padding、transient buffers，且线性 state 只算1个 Prompt-End checkpoint；本工具默认在 HBM 容量/吞吐里乘 `mambaSlotsPerReq=5`，并计权重/运行时开销，用于部署容量求解，不能直接把两边的总 GB 视为同一个物理占用。DSV 的 SWA(128) 固定项默认不计（参考 `default_include_swa_cache=false`）；若实际部署强制保留 SWA，应另加约2,703,360B/seq 并按部署策略校验。
- **默认 KV precision**：Qwen BF16、GLM/Flash FP8、DSV 原生 FP4、Kimi packed FP8 是本工具部署默认；参考页对未量化模型默认 BF16（GLM BF16=95232、Flash BF16=11627）；切换 KV 精度后以页面所选精度为准，非原生组合仍是近似。
- SSD 寿命按 **DWPD × 5 年**额定写入量折算（DWPD 1 = 每天写满盘 1 次、额定 5 年）；实际日写入量只统计真正落到已启用持久化层的未命中历史写入，HBM/G2 承担写入时不计 SSD 磨损；持久层关闭/零带宽时不显示持久层寿命，也不生成不可用层对比列。TB 按十进制 1000 GB 换算，避免与显示 GB 混用造成约2.4%偏差。页面的“SSD 目标寿命”只作判定基准，不改变额定写入量。
- 输入长度超过模型 `ctx` 时不会强行截断，结果仅作外推参考。

## 测试

```bash
cd kvcalc-v2
node --test tests/kvcalc.test.js   # 单元测试：数据、形态约束、标定点、SLA、PD、KV、渲染
node tests/sweep.js                # 参数扫描，报告写入 tests/sweep-report.txt
```

## 发布

- GitHub Pages：<https://fred-chen.github.io/kvcalc-v2/>
- NAS：`/usr/share/nginx/html/kvcalc-v2.html`
