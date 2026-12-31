# kvcalc-v2

大模型推理容量计算器 **v2.01.53** · 计算节点 + HBM + 现实工作集缓存模型（默认2小时理想工作集，高级可选命中分布） + 分层叠加收益对比 + 并发吞吐模型 + D-only 理论天花板 + 可选推荐目标。

主计算器为单文件 `index.html`（另附可选的 storage-only KV 存储配比计算器 `storage.html`），零依赖、纯前端，双击即可用；同一批文件发布到 GitHub Pages 与 NAS。

**本计算器的范围：** 只计算最大并发请求数（已接收、排队/prefill/decode 的请求）。**不建模在线人数、订阅人数或可卖席位**；如何把请求并发转为在线/订阅人数属于商务策略选择，不在本工具范围内。缓存只保存历史前缀KV：先求理想全命中请求率R85→全量工作集参考时间（默认2小时，可在KV高级调整）理想池C_full=参考时间不重复理想请求数×histLen×kvTok；忙时窗口仅用于忙闲负荷加权/SSD日写入，不参与KV工作集；当前配置总池容量/C_full=容量比例r；按KV命中分布F(r)得到有效历史前缀覆盖，实际命中=有效历史前缀占比×F(r)；有效历史占比=(1-新会话比例)×续会话历史占比；层按容量份额/读回/带宽/慢层约束；不做逐请求LRU复用距离或年龄模型。

## 这一版算什么

给定 GPU、模型、精度、负载与 SLA，回答：

- 推荐哪种并行形态（TP / PP / DP attention / EP），每实例多少 GPU、多少实例；
- **SLA 达标下最多能支持多少并发请求**（在 HBM 槽位内求解，批内 FIFO 排队计入 TTFT）；
- 推荐目标固定为请求吞吐率最高；页面已取消并发/吞吐单选；切换参数后重算形态、实例数、并发/吞吐与全部派生指标；
- KV 开启后输出**分层叠加收益对比**：只按已启用层从 HBM 起累计（如重算 / 仅HBM / HBM+G2 / HBM+G2+持久化，未启用的 G2.5 自动跳过），每列按当前模式重新求解（auto 会重新比较不分离/PD）并对比推荐形态、并发、吞吐、历史前缀覆盖率、总输入命中与 TTFT；
- 每请求 TTFT / decode 延迟、集群 prefill / decode 吞吐，以及并发上升时的聚合吞吐增益；输出区另给 **D-only 理论天花板**（全节点纯D、无P、无前缀、请求KV已就绪的诊断上界）：同时显示最大 decode 活跃并发与理论最高 decode tok/s（吞吐独立做 GPU 槽位背包优化，最优组合可能与并发最优组合不同，分别列出组合）；
- 权重与 KV 在 HBM 中占多少、还能缓存多少前缀；G1默认勾选HBM缓存并按现实1小时工作集容量模型计算命中；不勾选G1=完全重算，命中=0、全部输入重算；
- KV缓存池（G1 HBM / G2主机内存 / G2.5 RDMA / G3.5持久化）的容量、有效读写带宽、历史前缀命中覆盖、可缓存请求条数、读回耗时、写入量与SSD寿命；命中结果反馈进TTFT、SLA并发和形态推荐。

输出区默认折叠明细，只展开结论与关键数字；顶部「展开全部明细」可一次展开。

## 输入

默认工况：海光 S2000 × 4 GPU/节点 × 128 计算节点（512 GPU）。

1. **计算节点**：GPU 型号（选择后自动填入该型号 NVLink/SCALE-UP 默认带宽，可手动覆盖；同时决定算力与显存）、单节点 GPU 数、节点总数、超节点域内节点数、RDMA 每节点带宽、SCALE-UP互联带宽、PCIe 带宽（每 GPU）、DDR 内存带宽（每节点）、显存利用率。
2. **模型**：模型、权重精度、KV 精度、部署形态（自动 / 不分离 / PD 分离）、TP/PP 覆盖（0 = 自动；TP 仅支持 2 的幂，PP 必须整除层数）。
3. **负载**：场景、历史前缀 / 每轮新增 / 输出长度、TTFT 目标、decode 目标、忙闲时段。**非自定义场景只锁定历史前缀/每轮新增/输出长度；TTFT目标与decode目标始终可编辑**，场景切换时重填默认值（TTFT按1M前缀60s≈0.06ms/token；decode按模型：≥2T超大模型50tok/s，其余含Flash 80tok/s）。切到“自定义”会保留上一场景的当前数值。自定义下修改历史前缀/每轮新增长度时，TTFT目标默认按60s/1M口径估算；用户直接输入TTFT后以手工值为准，不再自动覆盖。
4. **KV 存储**：新增 **G1 HBM缓存** 复选框：默认勾选=启用HBM前缀命中；**不勾选=完全重算**（命中=0、全部输入重算）。G1未勾选时，G2主机内存、G2.5 RDMA、持久化存储的开关及参数全部灰掉冻结，不能编辑；G1勾选后才可按需叠加下层。**未勾选下层时，该层容量/带宽等参数冻结；勾选后才解锁。**各层容量输入：G2 每节点 GB、G2.5 每节点 GB、持久化单设备容量/带宽/台数、每节点存储带宽、DWPD/寿命。勾选G1后自动展开「KV 分层缓存」，输出各层容量/命中覆盖/有效带宽/读回耗时、可存历史前缀请求条数、历史前缀覆盖率、总输入命中、SSD 寿命，以及**分层叠加收益对比**。

## 输出

- SLA 口径（P95 / P99 / P75 / P50 / 平均）与判定；
- 推荐配置卡片：自动模式默认PD优先，仅PD装不下时回退一体化；PD 时 P/D 两卡（节点数、实例 × 节点、形态、prefill/decode 供给、吞吐），一体化时一张卡；「吞」=输入（含命中缓存），「吐」=输出；
- 推荐部署指标：实例数、GPU 占用、最大并发请求数（含排队/预填充/解码）、总吞吐量、prefill（新算）、decode、单 token KV；
- 理论能力三视角三列卡片：全部重算理论地板 / 当前场景全命中理论天花板 / D-only理论天花板；
- 每请求时间：TTFT / TPOT / 总时长，当前口径与 SLA 目标；
- 折叠明细：KV 分层（位于理论能力三视角上方；分层表增加集群总容量列并位于收益对比上方；勾选G1时自动展开）；理论能力三视角（默认折叠）、容量与产能、忙闲时段、已部署实例 HBM 布局、口径与实测校准。

## 推荐算法

推荐目标固定为请求吞吐率最高（对应总服务token吞吐，场景inLen/outLen固定时等价）；不再提供页面目标切换，只在SLA达标候选里选择。吞吐目标比较结果卡片的“总吞吐量”= prefill新算 + decode（不含缓存命中）；并发目标比较 `Little law 并发 = 请求率 × (TTFT + decode单流时长)`。若所有形态都无法达标，仍按 B=1 单流计算 SLA 裕度选「最不坏」的形态并标红；TTFT 与 decode 任一不达标都走同一退回口径。两种目标可能选出不同形态：并发目标会包含排队/单流较慢带来的停留时间，吞吐目标只看集群计算 token 速率；Qwen 样例中并发优先选 TP2×PP1、吞吐优先选 TP4×PP1。

TTFT / 每流 decode 是每实例口径；所有候选 B（普通枚举、SLA 二分、PD 的 P/D 两侧）用同一套 chunk/FIFO/TTFT 分位与 decode 并发成本口径。

- **部署形态默认PD优先**：默认只考虑PD分离；只有GPU不足以同时组成一个P实例和一个D实例时才回退一体化（混合单实例）。PD可部署但TTFT/decode不达标时仍保留PD并告警，不偷偷改选split；也可手动固定形态。
- 枚举 `(TP, PP)`；PP 必须整除层数；TP attention 要求 `qheads % TP == 0`；DPA 不做 attention TP 切分，但要满足 MoE / MLA 条件；EP 取不超过 `min(TP,64)` 且整除专家数的最大 2 的幂。
- 权重占用按真实复制关系计：DPA attention 在 TP 个 rank 上复制；EP < TP 时专家权重在 TP/EP 个组间复制。
- TP 组限制在一个超节点域内；PP 可跨域；PP 候选按模型层数的约数生成（如 78 层的 13/26/39）。
- **HBM 在途 KV 是硬上限**：批大小 `b` 不超过 HBM 槽位（扣除权重与运行时开销后的槽位），在槽位内二分求解满足 SLA 的最大批；不假设「溢出后读回还能维持并发」。剩余槽位只用于 HBM 前缀布局统计。
- TTFT 按 FIFO 排队：勾选G1后HBM前缀缓存参与命中，服务间隔按命中后的剩余 tokens 计；按现实1小时工作集容量模型的容量比例命中折减重算，并把命中层读回耗时计入 TTFT。未勾选G1时完全重算，命中=0，服务间隔按全部输入 tokens 计。B 条时第 j 条的完成时间 = j×间隔。均值用 (B+1)/2 个间隔，P50/P75/P95/P99 取实际完成序位（默认 SLA=95 不再等于均值）；再加 PP 首 token 流水填充与交接。
- PD 分离：P/D 各自持有完整权重；P 池按 TTFT 约束求最大批，D 池按 HBM 槽位与 decode 单流约束求最大批；再用 Little's law `并发 = 到达率 × (TTFT + outLen / decodePerStream)` 枚举 `nP/nD`，取并发最大的组合。
- **混合形态补满 GPU**：选定 P/D 主形态后，只有在剩余GPU无法再组成任一主形态实例时，才允许用剩余GPU补入更小的P或D实例；**不主动拆除主实例来制造补位**，也不在剩余GPU仍能组成同形主实例时改成不同形态。补入实例必须自身满足SLA，最终并发放进P/D供给侧重新计算；优先保持同形/满配主形态。一体化形态按整实例复制，剩余卡不足以再放一个实例时保持空闲并说明原因。
- **PD 模式下 KV 分层只服务 P 池**：P 池使用自己的 HBM/G2 及共享 G2.5/持久化层；D 池 HBM 不作前缀缓存，D 输出不回写缓存；关闭 KV 时命中=0。P 池活跃 KV 作为**临时工作空间**预留（新一批同规模请求仍需同等空间，不当作下一批前缀缓存；完成请求的 KV 不保留在 P 池）。参考 SGLang：prefill 完成 transfer 后会 `release_kv_cache(..., checkpoint=True)` 将可缓存前缀交给 radix tree，因此本工具把“活跃工作 KV”和“独立前缀缓存池”分开，不把前一批活跃 KV 当缓存。混合 P 实例按请求吞吐权重加权缓存/TTFT 指标，并另外报告最坏实例 TTFT；全部 P 实例达标才判 P 池达标。**PD 混合 P 命中率采用保守保证态**：每个 P 条目在固定 conc 和实际份额下做自上而下迭代 e←min(e,T(e))，每个假设都重新计算 HBM 带宽，收敛时保证 e≤T(e)；最终 cache/perf/pReq/SLA/stateStats 都由同一个 e 重建，不再按固定轮数迭代，也不会输出乐观不稳定上限。共享 G2.5/持久化池保持按实例数平均分；P conc 仍来自外层预估（本轮不重优化）。

## 现实1小时工作集容量模型

G1未勾选时命中=0、完全重算。勾选G1后：

```text
理想全命中：假设所有历史前缀都由当前请求命中，仅新增提示词重算 → 求R85（页面显示 reqs/min；内部计算按 req/s）
全量工作集参考时间：默认2小时、可在KV高级调整、与忙时窗口解耦
参考时间理想请求数 N_ws = R85(reqs/min) × 参考时间分钟数（内部等价于 R85(req/s) × 参考时间秒数）
全量工作集理想池 C_full = N_ws × histLen × 每token KV
当前配置总池 C_pool = 持久化开启时取G3.5主副本容量，未开启时取最大单层副本容量（去重后，按缓存实例数换算）
r = min(1, C_pool/C_full)     # 容量比例；按KV命中分布F(r)得到有效历史前缀覆盖
实际历史前缀覆盖率 ≈ F(r)（再受层读回/带宽/慢层重算约束）
实际总输入命中 = 有效历史前缀占比 × 覆盖率；有效历史=(1-p)×续会话历史；平均新增=N+pH
```

- 场景命中率（历史前缀占比）是最终上限；写入不反馈降低命中率。
- 缓存只保存完整历史前缀KV；每请求占 histLen×每token KV。
- 各层按容量份额承担命中；读回耗时计入TTFT；读回不短于重算的层按重算；读写带宽约束。
- 写入量包含新增提示词、decode输出和未命中的历史前缀重算KV；写入消耗写带宽并影响TTFT/并发与SSD寿命，但不改变场景最终命中率。
- HBM/G2.5/G3.5容量增加 → C_pool增加 → r/实际命中增加 → 重新求P/D形状与SLA并发；P/D默认PD优先，仅PD装不下时回退一体化。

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
- **KV/state 的模型结构口径**：GLM-5.3 的 KV 与 indexer 元素/精度与参考一致；Flash 的 indexer 按 11 个 DSA 层 `index_kpool=4` 折算为 352 元素/token + FP8 scale 11B/token；Kimi 的 FP8 默认使用 SGLang packed MLA 656B/row×24 + indexer 3072+96B scale/token；DSV 默认使用原生 FP4 global（720B/tok，含 80B E4M3 scale）+ MXFP4 indexer（170B/tok，含 10B E8M0 scale），其 SWA(128) 固定项按参考默认 `bounded replay` 不计；Qwen 的 full-attention KV 与参考元素一致。线性状态拆成 conv（BF16）/recurrent（FP32）分别计字节，并保留运行时 5 个 mamba 槽；state 按 linear value heads 独立切分（`stateShard`），不再借用 KV 的 `kvShard`。
- **prefill 注意力按因果平均上下文计**：h 为当前有效命中（勾选G1时=历史前缀占比×容量比例r；未勾选时=0），平均看 `inLen × (1+h)/2`；冷启动参考仍看 `inLen/2`；DSA 按 top-k。
- **decode 平均速度计入其他请求的 prefill 插空**：停顿比例按 `rho × (B−1)/B` 计，rho 中的 prefill 时间使用当前并发下的有效 prefill 吞吐（含有限并发增益）；平均 decode 与 P95/P99 峰值都扣；B=1 时不把自身 prefill 当停顿；PD 的 D 池隔离，不扣此项。P99 峰值另留 `stall × (1+1/B)` 的有限批次余量，封顶 0.90。
- **PP**：PP 必须整除层数，层数不均按最重 stage 扣效率；chunked prefill 用稳态流水 + 首 token 填充；稠密 decode 保留 PP 并发成本，MoE 走统一争用曲线。
- **历史前缀命中由 G1 HBM 缓存开关控制**：输入框「历史前缀占比」= `histLen / (histLen + newLen)`；勾选G1后HBM前缀缓存参与命中；不勾选G1=完全重算，有效命中=0，所有输入 tokens 重新 prefill（TTFT 与 decode 的 prefill 插空均按全部输入计）。
  - HBM 前缀池 = HBM 总预算 − 权重 − 运行时开销 − 当前并发活跃请求 KV；活跃请求 KV 完整占用，下一批不复用，只有剩余前缀池可供复用；
  - 需求 = 当前并发数 × 历史前缀 token 数 × 每 token KV；只缓存历史前缀，不缓存新提示词/输出；
  - 缓存只存历史前缀：C_full=R85×参考时间分钟数×histLen×kvTok（R85 按 reqs/min 显示，内部等价按 req/s×秒数计算；默认2小时，可在KV高级调整）；忙时窗口仅计负荷/日写入；当前总池C_pool/C_full=容量分数r；按KV命中分布F(r)得到有效覆盖率（默认统一分布F(r)=r；可选正态/对数正态/Qwen trace校准分布）；各层按容量份额承担命中，受有效读写带宽/慢层重算约束；共享层（G2.5/持久化）按参与实例均分集群容量份额；
  - 总输入 token 命中率 = 历史前缀覆盖率 × 历史前缀占比；prefill 重算 tokens = 历史前缀×(1−覆盖率)+新提示词；
  - 读回耗时计入TTFT；写入包含新增提示词、decode输出和未命中历史重算KV；持久化开启时按write-through主副本写入，消耗写带宽并影响TTFT/并发；不模拟LRU/逐条淘汰；读回时间不短于重算的层按重算；
  - 每个候选形态/并发迭代计算容量→命中→TTFT/SLA，并扫描候选并发以应对命中率与 HBM 余量的非单调耦合。
- **有效带宽**：HBM 读/写带宽 = GPU HBM 带宽扣除活跃请求占用；G2 = min（节点 DDR 内存带宽, 单 GPU PCIe × 可用 GPU），本节点私有；G2.5 受每节点 RDMA 带宽限制，集群共享；持久化存储受设备总带宽与每节点存储网络带宽共同限制，集群共享。共享层按 P/实例公平份额分配容量与带宽，读与写共享层带宽；唯一容量去重后，层读路径按容量份额近似分配（保守近似，不跨层接管慢层命中）；输入为 0 的带宽在缓存、NV/RDMA 计算与 PD 交接路径都保持 0（不静默变可用）。持久化开启时按write-through主副本承接全部生成写入，SSD寿命按持久化写入量计算；未开启或0带宽时不生成持久层写入。
- **容量守恒与求解回写**：PD 混合 P 池按实际 P 实例的 GPU/节点占用计算本地 G2 容量；G2 按“每实例至少占一个节点”取 ceil(实例GPU/节点GPU) 个节点的 G2 容量/带宽，若实例总节点超过集群则按集群总量等比例缩放。共享 G2.5/持久化池按实际 P 实例数公平分份额，并按形态 readers 限制路径带宽（G2: readers×PCIe；G2.5: readers×RDMA；持久化: readers×节点存储网络）。最终实际 cache/eff 会回写重算每条 P 的 perf/pReq/SLA，再重算 stateStats/rate/conc/tput；不是输出后处理。`kv.tiers` 与缓存 layers 由同一最终实例份额生成。混合 P 的缓存/TTFT/P95/P99/Q 按请求吞吐加权，另报最坏实例 TTFT；所有 P 实例都达标才判 P 池达标。
- **固定点与并发**：缓存命中率迭代收敛时使用同一轮 perf/cache/TTFT；震荡时按保守最低命中率继续重评（最多80轮），直到 perf 的命中率假设与封顶后的 cache 命中率一致（层覆盖/readMs/写入量与命中率一致）；若仍未一致，回落到 e=0 的完整一致保守态并提示，不会拼接不同轮次；PD 混合 P 改为主推自上而下保守保证态，不展示乐观不稳定上限。红色达标判定与总时长检查按 SLA 判定值。`perGPUMem` 按 per-GPU KV 分片与独立 stateShard 计算。稀疏并发扫描只在新 B 大于当前 Bsla 时更新 bestVal，并在扫描结束用 evalAt(Bsla) 对齐。
- **KV 分层输出**：每层显示缓存容量（每实例）、集群总容量、命中覆盖、每实例有效读写带宽（不再显示每节点带宽；reader按KV分片数DPA=TP×PP计，同节点多reader共享NIC/DDR带宽）、读回耗时、每请求读写量；表格为原始干净9列样式；现实工作集下各层按容量份额承担命中。SSD写入量包含新增提示词、decode输出和未命中历史重算KV，持久化开启时按write-through计算。
- **分层开关与叠加对比**：G1默认勾选（启用HBM命中）；不勾选G1=完全重算；G1勾选后G2/G2.5/持久化各自由开关控制，默认关闭；G1未勾选时下层全部冻结。输出按 G1→G2→G2.5→持久化只对已启用且有容量的层做累计对比；每个累计配置用同一 SLA/推荐目标重新求解（auto默认PD优先，仅PD装不下时回退一体化），因此能分别看到每层带来的覆盖率、TTFT、并发/吞吐与形态变化。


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
- **DPA 推荐**：页面同口径 hist0 下，纯 TP8 / TP8PP1 的 B8 达 SLA，`tpsQ≈82.6`；设 TTFT SLA=1s、decode SLA=80 自动推荐纯 TP8 B1。勾选G1后按现实工作集容量模型命中；默认 coding 场景 HBM 足够覆盖历史前缀时 DPA 不再因 HBM 缓存槽位优势被优先选中，H200 单机通常推荐纯 TP8。G1不勾选（完全重算）时命中=0，推荐可能回到 DPA/纯 TP 按无缓存竞争，且 SLA 更易不达标。DPA 仍作为候选，按 decode 吞吐与权重内存竞争胜出；需要核对纯 TP 实测形态时可用 hist=0 或固定 TP/PP。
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

Qwen3.8-27B-INT4、TP=2（2×RTX4090 48GB 魔改版，每卡 48GB、BF16 165 TF、1008 GB/s）：冷启动 TTFT（56,000 tok）模型 **14.22 s** 对实测 **13.08 s**（+8.7%）；prefill 单流约 **3938 tok/s**；decode 单流 B1 模型 **81.8 tok/s** 对实测 **86.5 tok/s**（−5.4%）。稠密 decode 不叠乘 MoE 争用曲线，`η_decode=0.75`、`η_prefill=0.85`；GDN state 每步读写、conv/recurrent 字节和按 linear value heads 的 TP/PP 切分已计入。

## 数据来源

- **逐一核对的 HuggingFace 快照（2026-12-18）**：

| 模型 | HuggingFace 仓库 | HF safetensors 逻辑总参数 | HF 默认权重格式 | 实测张量字节（`metadata.total_size`） | checkpoint 文件大小（含 header/索引） | 计算器文本激活 |
|---|---|---:|---|---:|---:|---:|
| Qwen3.8-2.4T-A95B | [Qwen/Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/tree/4f885e51d6bbfee5866446d56d3f96f336c39723) | 2,446,182,725,504 | 全量 BF16 | 4,892,365,451,008 B | 4,892,365,787,113 B | 95.287866752B |
| Qwen4-35B-A3B | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 56,823,261,843 | 全量 BF16（1463 个 BF16 + 3 个 I64 索引缓冲） | 113,646,523,896 B | 113,646,872,640 B | 3.831985315B（prefill 2.814866595B） |
| GLM-5.3 | [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3/tree/ba32f8c19c8738e2c57c71798c601d477a7bf844) | 753,329,940,480 | FP8 E4M3（block 128×128）+ BF16 非量化 | 755,617,140,416 B | 755,643,409,571 B | 41.081816832B |
| GLM-5.3-Flash | [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/46a050bec13002ad29ee795c16e61cf4fa3c4a9c) | 321,323,031,390 | FP8 E4M3（block 128×128）+ BF16 非量化 | 328,326,771,576 B | 328,345,862,285 B | 17.426254846B |
| DeepSeek-V4.1-Flash-1017 | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e749518) | 763,205,315,794 | FP8 + FP4 打包专家（`expert_dtype=fp4`） | 510,286,023,000 B | 510,304,178,606 B | 16B（prefill 8B，技术报告） |
| Qwen3.8-27B | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) | 27,781,427,952 | 全量 BF16 | 55,562,855,904 B | 55,563,118,992 B | 26.895998464B |
| Kimi-K3.1-Pro | [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/c51ef0766d2cef8b78c972f97710245f9866c939) | 2,780,110,363,392 | MXFP4 打包路由专家（group 32）+ BF16/F32 非专家 | 1,561,217,377,280 B | 1,561,352,937,446 B | 97.555813696B |

文本激活由 HF 模型类在 meta device 上的模块参数求和（GLM-5.3-Flash 用 `Glm5NextModel`，Kimi 用 safetensors 头验证 latent-MoE 形状）；`attnParams` 同样按模块求和，避免旧版只数 16 层 GQA / 11 层 MLA 而漏掉 GDN、KDA 与 indexer。
- 总/激活参数：逐一读取 HuggingFace 的 `config.json`、`model.safetensors.index.json`/safetensors 头与权重总量（2026-12-18）。总参数为 HF checkpoint 全部逻辑参数；激活参数按文本主干每 token 实际参与的权重求和，含 embedding + lm_head，再扣除它们得到 prefill 激活参数。视觉塔、MTP/草稿权重不计入文本激活；DSV4.1 的 `active=16B`（prefill 8B）仍采用技术报告口径，HF 总参数含 Engram 与 Draft/MTP。
- 模型表内 `attnParams` 是该模型全部注意力模块权重（含线性注意力 GDN/KDA、DSA indexer），`expertParams` 只含可被 EP 切分的 routed experts；shared experts 留在其他权重中，避免 EP 复制时误把它们当切分项。
- 已核实的关键值：Qwen3.8-2.4T-A95B 总 2.446T / 激活 95.29B；Qwen4-35B-A3B 总 56.82B（含 20.48B n-gram 表、0.859B MTP、0.447B 视觉塔）/ GPU 常驻权重 36.34B（72.69GB BF16）/ 逐 token 激活 3.83B（prefill 2.81B，模型卡口径 3B activated；不含 ngram 表）；GLM-5.3 总 753.33B（含 MTP，主干 743.38B）/ 激活 41.08B；GLM-5.3-Flash 总 321.32B / 文本激活 17.43B；DeepSeek-V4.1-Flash-1017 总 763.21B / 原生权重 510.30GB / 激活 16B；Qwen3.8-27B 总 27.78B / 文本激活 26.90B；Kimi-K3.1-Pro 总 2.780T / 文本激活 97.56B（模型卡 104B 为含多模态口径）。
- **默认权重精度来自 HuggingFace checkpoint，不再一律按 BF16**：`MODELS` 每个模型有 `defaultWq`/`weightBytes`/`nativeLabel`，切换模型时 UI 自动选默认精度；用户仍可手动改成其他精度。默认值来自各仓库 `config.json` 的 `quantization_config` 与 safetensors 头，`config.dtype=bfloat16` 只是计算 dtype，不能把这个字段当成实际权重存储类型。
  - Qwen3.8-2.4T / Qwen3.8-27B：safetensors 全是 BF16，默认 `bf16`；张量字节分别为 4,892,365,451,008 B / 55,562,855,904 B，与参数 × 2 一致。
  - GLM-5.3：`quant_method=fp8`、`fmt=e4m3`、`activation_scheme=dynamic`、`weight_block_size=[128,128]`；实际张量约 751.226B 个 FP8 元素 + 2.104B 个 BF16 元素 + F32 scale，默认 `fp8`，`metadata.total_size=755,617,140,416 B`。GLM-5.3-Flash 同为默认 FP8（314.397B F8 + 6.926B BF16 + F32 scale），张量 328,326,771,576 B。两者在激活权重中分别按 `activeBytes=43,108,245,504 B`、`23,729,718,782 B` 计（按 safetensors 头中文本主干的 BF16/F8 权重折算，不计 GLM-5.3 的 layer 78 MTP 草稿层与 Flash 的视觉塔/MTP）；attention 权重存储字节分别为 `attnBytes=13,076,073,024 B`、`11,008,841,728 B`。
  - DeepSeek-V4.1-Flash-1017：`quant_method=fp8`、`expert_dtype=fp4`、`weight_block_size=[32,32]`、`scale_fmt=ue8m0`；专家按 FP4 打包，默认 `fp8` 选项使用原生混合字节 510,286,023,000 B（不是 763B 参数 × 1B）。
  - Kimi-K3.1-Pro：text config 的 `compressed-tensors/mxfp4-pack-quantized`，group_size=32；U8 路由专家共 2.722T 逻辑参数，存储为 0.5 B/参数 + 1 B/32 参数 scale = 0.53125 B/参数，即 1,446,456,066,048 B；其余 BF16/F32 为 114,761,311,232 B，总计 1,561,217,377,280 B。默认 `fp4` 选项使用原生字节，激活权重 123,700,456,064 B、attention 权重 56,770,374,272 B。
- 非默认精度仍按 `total × B/参数` 的均匀量化近似（例如把 GLM FP8 仓库手动切到 BF16 是按均匀 BF16 估算，而非仓库实际文件）；`weightBytes` 取 safetensors index 的 `metadata.total_size`（张量数据字节），checkpoint 文件大小还含 header、scale/index 等文件开销。
- **KV/indexer 结构**（2026-12-18 对照 kvcache.ai/HF config 修正）：模型表有 `kvElem`/`idxElem`、`defaultKq`、`idxFixedBpe`/`idxScaleBytesPerToken`、`kvPackedBytesPerToken`、`nativeKvBytesPerToken` 等字段；`kvProfile()` 统一生成 KV 与 indexer 的每-token 字节，decode KV 读量也使用同一 profile（不再按 `(kvElem+idxElem)×同一 BPE`）。
  - Qwen：KV 元素×精度（BF16 94208 / 65536 B/token）；无 indexer。
  - Qwen4-35B-A3B：10 层 QSA 全注意力 × 2 KV heads × 256 dim × K/V → `kvElem=10240`（BF16 20480、FP8 10240 B/token）；QSA indexer 每 4 token 压缩 1 个 key（10 层 × 1 shared key head × 128 dim）→ `idxElem=320`，用 `idxFixedBpe=2` 固定为 BF16（640 B/token，即使 KV 选 FP8 也不随 KV 精度变化）；默认 BF16 合计 21120 B/token，FP8 KV 合计 10880 B/token，与 kvcache.ai Qwen4 输出一致。
  - GLM-5.3：KV 44928 + indexer（21 个 full indexer 层）2688 元素，indexer 随 `kq`；FP8→47616，BF16→95232 B/token；参考默认 BF16，本工具默认部署 FP8。
  - GLM-5.3-Flash：KV 5632 元素；indexer 11 层 ×128÷`index_kpool=4`=352 元素/token + FP8 scale 11B/token=363；KV FP8→5995，BF16→11627（参考默认 BF16）；HF checkpoint 的 indexer 权重只在 layers 3,7,...43 + MTP layer45，`indexer_types` 45 个 full 是歧义字段。
  - DeepSeek-V4.1：原生 global FP4 压缩 cache 720B/token（256B FP4 数据 + 32B E4M3 scale per 288B entry × 2.5 entries/token，其中数据 640B/scale 80B）+ MXFP4 indexer 170B/token（64B FP4 数据 + 4B E8M0 scale per 68B entry × 2.5，其中数据 160B/scale 10B）=890B/token；SWA(128) 固定项默认不计，`fixedReqBytes=0`，不再把 SWA 当线性状态乘 5 槽。
  - Kimi：KV 13824 元素，但默认 packaged FP8 MLA 656B/row×24=15744 B/token；indexer 24×128 FP8=3072 + 128D-group scale96B/token；合计18912；非 packed FP8 为13824+3168=16992。
- GPU 算力：厂商公开**稠密**值（稀疏值 ÷2）。
- **NVIDIA A100 SXM 40GB**（2026-12-29 重新核对 NVIDIA 官方 A100 数据表）：BF16/FP16 Tensor Core 稠密 312 TFLOPS（稀疏 624）、GPU 显存 40GB HBM2、显存带宽 1,555 GB/s、NVLink 600 GB/s、TDP 400W；Ampere 无 FP8/FP4 原生张量核心，本工具 `fp8/fp4=null`，选 FP8/FP4 权重时回退按 BF16 算力估算。来源：<https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf>（NVIDIA A100 Tensor Core GPU Datasheet 规格表，A100 40GB SXM 列）。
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
| Qwen4-35B-A3B | 64,546,928 B（GDN conv BF16 1,474,560 + recurrent FP32 62,914,560 + QSA pending 10,336 + PLE continuation 147,472） | 64,546,928 B | 322,734,640 B |
| GLM-5.3-Flash | 147,619,840 B（KDA conv BF16+recurrent FP32） | 147,619,840 B | 738,099,200 B |
| Kimi-K3.1 | 449,372,160 B（KDA conv BF16+recurrent FP32） | 449,372,160 B | 2,246,860,800 B |

**结论**：
- 在重叠的 KV payload 结构上，**kvcache.ai 更准确、更来自模型结构**：它区分 indexer pool/shared 层、packed MLA row、FP4/MXFP4 scales、SWA 与线性状态；本次修正后本工具的 per-token KV/indexer 与参考同精度一致（Flash indexer 的 tail 不单独算，最多约0.05%–0.8%，不作为默认差异）。
- State 总量不同主要是**口径差**：参考只算逻辑 1 checkpoint（Qwen 默认 BF16 recurrent），本工具为了 HBM/吞吐按 SGLang runtime 每请求 5 槽并采用 conv BF16 + recurrent FP32（Qwen config `mamba_ssm_dtype=float32`）；两套数字都保留，不把5槽改成1槽。stateShard 修正后，Qwen2.4T TP8/Flash/Kimi 不再把 state 按 KV 的 MLA kvh=1 复制。
- 本工具的额外层（prefill/decode 曲线、FIFO/TTFT、SLA、PD、并发推荐、KV tier 展示）参考工具不覆盖；这些是模型近似而非参考可证伪的“KV payload 错误”。其中 `prefillConcurrencyFactor`（PP/DPA/TP≤2 的1/1.075/1.105/1.15）与 `decodeConcurrencyFactor`（GLM H200/vLLM 0.29）是实测锚点启发式；`mambaSlots=5` 是 SGLang runtime 假设（不同文档有1/3/4/5槽，本工具锚定56K/8192+max-mamba-cache-size=160实测）；这些不应与 KV 结构精度混为一谈。
- 本次确认并修正的 KV 错误：Flash `idxElem=5760`（45×128，按每token）→11层/pool4=352+FP8 scale11；Kimi 缺 packed row128B/row×24与indexer scale96（且conv按FP32多计）；DSV 把SWA(128)当mamba state×5且默认KV误用FP8；state 用 kvShard 而不是 stateHeads切分。GLM-5.3和Qwen full-attention KV原本与参考一致。


## 工作集参考时间与命中分布的trace依据

本计算器参考 [Qwen-Bailian Anonymous Dataset](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon) 的观测结论：**大部分KV在1小时内能被复用**，因此全量工作集参考时间默认取2小时，可在KV高级调整。trace还提供Qwen coder block级复用距离分布，作为可选的“Qwen trace校准分布”；只使用分布形状，不导入trace绝对请求量/QPS，不做逐请求trace校准。工作集容量由当前硬件R85×参考时间分钟数×histLen×每token KV计算（R85 按 reqs/min 显示，内部按 req/s×秒数等价换算）。忙时窗口（默认7h）只用于忙闲负荷加权与SSD日写入。

## 已知边界

- 一体化与 PD 的并发都受 HBM 槽位约束；PD 的 D 池排队等待时间未计入 TTFT。G1不勾选时前缀命中=0；勾选G1后按现实工作集容量模型（全量工作集参考时间理想池C_full→当前总池容量比例r→按KV命中分布F(r)得到有效覆盖）求历史前缀命中，并迭代并发/形态；模型不模拟 LRU/逐条淘汰、复用间隔和请求共享去重；缓存固定点若不收敛会取保守最低命中率并提示。PD 的 P 池下层共享份额按最大可能 P 实例数保守估算，实际 P 实例更少时更宽裕；P 活跃 KV 作临时工作空间预留，不作为可复用前缀；混合 P 输出为按请求吞吐加权的缓存/TTFT，另报最坏 TTFT；D 输出不回写缓存。
- decode 单流是逐层 roofline + 通信的估计，高度稀疏 MoE 的真实值波动较大。
- **并发与性能是模型近似**：prefill 按 chunk 算力+TP 通信并 FIFO 排队；聚合 prefill 的有限并发增益来自 Qwen3.8-27B/4×4090 的 PP/DP/PD 有效点，纯 TP≥4 卡不启用，B=8 后饱和于 1.15×。decode 的 MoE 争用曲线来自单一 GLM-5.3/H200/vLLM 基准族，聚合 decode = 单流 × B 随并发上升后饱和。换模型、换引擎、换 KV 精度、换并行策略或调度器会改变真实争用。模型未覆盖动态路由、专家负载不均、kernel launch、CPU 调度、网络抖动、长上下文 DSA/indexer 扫描（262K prefill 残差约 +24%）；H200 `decodeEff=0.80` 和 4090 `η_decode=0.75` 是实测反推的可达带宽效率，不能当作通用物理 MFU 上界。GDN/KDA 5 槽、容量边界在 64K/251K 的 1 槽级偏差见校准节；state 与 KV 分 shard 后，Qwen/Flash/Kimi 的槽位与显存腿会比旧版略高/更准确。
- 默认勾选G1时HBM及已启用下层参与现实工作集命中；不勾选G1时命中=0（简化稳态模型，不含逐请求LRU/LFU/共享去重）。HBM前缀池是扣除活跃请求KV后的独立余量，活跃请求下一批不可复用；只缓存历史前缀；写入包含新增提示词/decode输出/未命中历史重算；读回时间不短于重算的层按重算。
- **参考 logical 口径 vs 本工具 runtime 口径**：kvcache.ai 的 KV 大小不含权重、allocator/page padding、transient buffers，且线性 state 只算1个 Prompt-End checkpoint；本工具默认在 HBM 容量/吞吐里乘 `mambaSlotsPerReq=5`，并计权重/运行时开销，用于部署容量求解，不能直接把两边的总 GB 视为同一个物理占用。DSV 的 SWA(128) 固定项默认不计（参考 `default_include_swa_cache=false`）；若实际部署强制保留 SWA，应另加约2,703,360B/seq 并按部署策略校验。
- **默认 KV precision**：Qwen BF16、GLM/Flash FP8、DSV 原生 FP4、Kimi packed FP8 是本工具部署默认；参考页对未量化模型默认 BF16（GLM BF16=95232、Flash BF16=11627）；切换 KV 精度后以页面所选精度为准，非原生组合仍是近似。
- SSD 寿命按 DWPD ×5年额定写入量折算；实际寿命超过5年时页面显示上限5年（DWPD 1 = 每天写满盘 1 次、额定 5 年）；实际日写入量按持久化write-through的生成KV总量（新增提示词+decode+未命中历史重算）乘忙闲加权负荷折算；持久层关闭/零带宽时不显示持久层寿命，也不生成不可用层对比列。TB 按十进制 1000 GB 换算，避免与显示 GB 混用造成约2.4%偏差。页面的“SSD 目标寿命”只作判定基准，不改变额定写入量。
- 输入长度超过模型 `ctx` 时不会强行截断，结果仅作外推参考。

## 测试

```bash
cd kvcalc-v2
node tests/kvcalc.test.js                 # 140 项单元测试；自动多进程并发（默认 ≤6 进程，近期实测约 56s）
KV_TEST_JOBS=1 node tests/kvcalc.test.js  # 串行单进程（原行为，用于对照/调试）
KV_TEST_JOBS=8 node tests/kvcalc.test.js  # 覆盖并发进程数（默认取 CPU 核数与 6 的较小值）
node --test tests/kvcalc.test.js          # node:test 标准入口（单文件内串行，不自动分派）
node --test tests/storage.test.js         # storage-only KV 存储配比计算器测试
node tests/sweep.js                       # 参数扫描，报告写入 tests/sweep-report.txt
```

### 测试并发化（tests-only，不改变页面版本）

- Node 的 `node:test` 对单文件内顶层测试默认串行，且单进程 async 并发对 CPU 密集测试无效。`tests/run-parallel.js` 按最近一次耗时（`tests/kvcalc-timings.json` 基线 + 系统临时目录缓存）用 LPT 把顶层测试均衡分成 N 批，每批在一个独立 Node 子进程中串行执行，N 批并发；既吃满多核，又保留批次内 JIT/模块预热。
- 直接 `node tests/kvcalc.test.js` 自动委托该 runner；存在 `NODE_TEST_CONTEXT`（`node --test` 内）、传入 `--test-*` 过滤参数或 `KV_TEST_JOBS=1` 时走原来的单进程串行路径。子进程用 `KV_TEST_ONLY=<逗号分隔测试序号>` 只注册所属批次（序号=源码顶层 `test(` 声明顺序，0 基）。
- 为改善批次均衡，把 3 个最重的测试拆成按 GPU/场景分组的独立顶层测试，断言与覆盖不变：参数扫描按 GPU 2 个/组拆 4 个；缓存单调性看护按 GPU 拆 3 个；新会话比例服务率/命中单调性按 GPU 拆 3 个。测试总数 133 → 140。
- 实测（10 核 6P+4E，Node 25.9）：串行约 266s → 默认 6 并发约 56–62s（约 4.7×）；8 并发约 65s（争用增多），4 并发约 74s。并发数可用 `KV_TEST_JOBS` 调整。
- `tests/kvcalc-timings.json` 的耗时仅用于决定调度批次，不参与任何断言；新增/修改的重测试会以默认权重先分配，运行后系统临时目录缓存会记录实测时长。基线文件可在串行全量运行后手动刷新。

## 发布

- GitHub Pages：<https://fred-chen.github.io/kvcalc-v2/>
- NAS：`/usr/share/nginx/html/kvcalc-v2.html`


## 参数化/Pairwise 单元测试覆盖（v2.65）

`tests/pairwise_cases.json` 使用 pairwise 覆盖阵列，264 行覆盖 31 个参数因子、6492 个两两水平组合，而不是穷举全组合。因子包括：6 个模型、9 个 GPU、权重精度×KV精度、7 个场景、3 种部署模式、5 种缓存栈、4 种命中分布、新会话比例、工作集参考时间、拓扑、显存利用率、推荐目标、SLA、NV/RDMA/PCIe/DDR 带宽、忙闲窗口/负荷、G2/G2.5/G3.5 容量/带宽/设备数/节点存储带宽、DWPD/寿命、TP/PP 覆盖、目标 TPS、TTFT 缩放、域内节点数。

测试同时校验：
- 每个模型/每个参数水平均出现，且在成功计算行中实际覆盖；每个模型、每种缓存栈至少有一个成功用例；
- 全部 6492 个两两水平组合均被阵列覆盖；
- 264 行中 257 行成功、7 行因 TP/PP/显存/大模型不可行返回快照固定的干净“装不下”，无崩溃、无 NaN/Infinity/undefined 泄漏（无寿命的 lifeYr=Infinity、无 PD 候选的 auto.pdMargin=-Infinity 明确允许）；
- 成功结果的命中/覆盖率边界、层覆盖之和≈总覆盖、缓存有正覆盖时条数>0、PD rate=min(P供给,D供给)、Q=rate×(P均值+D均值)、G3.5 write-through 层写入/日写入/寿命语义；
- 边界：histShare=0/50/85/~100%且newLen=1、wsHours=0.1/72、四种分布 F(0)=0/F(1)=1/单调、零带宽/零容量不静默恢复、每模型缓存栈服务率单调、同一输入重复计算确定性。

说明：缓存缩短P池停留时间可降低在途Q，且形态重优化可使覆盖率略变；测试看护的是服务率不回退，不强制覆盖率/在途Q逐级单调。G1开启且缓存容量有效时绝不回退到零缓存；高层缓存差时只回退到仍启用缓存的较低层栈；若缓存候选的真实服务率低于完全重算，则采用完全重算的保守性能口径但仍保留正缓存统计。


## 场景预设与新会话比例（v2.69）

场景列表依据 2026 生产 trace 调整 coding/agent；新会话比例不再按场景区分，统一放在负载输入区的默认收起“高级”选型中，默认5%，可调0–100%：

| 场景 | inLen | 续会话 histShare | outLen |
|---|---:|---:|---:|
| coding | 129000 | 96% | 200 |
| agent | 110000 | 94% | 300 |
| chat | 3000 | 50% | 350 |
| math/doc/sci/custom | 保持原值 | 保持原值 | 保持原值 |

- 新会话比例是**请求级**比例（不是在线人数/会话数）：新会话请求没有历史前缀可复用、全部输入重算。
- 新会话比例为0%时，`applyFreshSession`直接返回原cfg，不做等效变换：`histLen/newLen/inLen`、C_full、命中、写入、并发/服务率应与加入该参数之前完全等价（已有单元测试）。
- 设续会话历史前缀 H、续会话新增 N、总输入 I=H+N、fresh比例 p：
  - H_eff=(1-p)H（平均可复用历史）
  - N_eff=N+pH=(1-p)N+pI（平均新增/全量重算）
  - C_full=R85_raw×参考时间分钟数×H×kvTok（R85_raw 按 reqs/min 显示；原始续会话基准，不随p缩放）
  - effHit=(1-p)×(H/I)×F(r)
  - F(r)的容量分母不因p缩小；因此p↑时有效历史↓、平均新增↑、命中/服务率不应上升
- 为避免双重折扣：`histShare` 保持续会话条件占比，不能先按全量平均再乘 `(1-p)`。
- 可存历史前缀请求条数、HBM prefixSlots、kvPoolInfo 仍按续会话完整历史 `rawHistLen=H` 计算；fresh 请求不占用可复用历史前缀池（近似假设）；fresh 的生成KV仍计入 write-through 写入、日写入和 SSD 寿命。
- G1关闭时完全重算路径不受 fresh 参数影响；UI仍显示参数但不起作用。
- 新会话写入连锁：每请求写入=平均新增 `N_eff`+decode输出 + `H_eff×(1-coverage)` 未命中历史重算；每日写入=`实际请求率×86400×writeBytesPerReq×忙闲加权`；SSD寿命=`G4额定TBW/(日写入×365)`。fresh请求的完整prompt写入已包含在`N_eff`中，不另开漏算通道。
- 注意每日写入不是“每请求写入的线性放大”：新会话比例上升会抬高每请求写入，但同时压低可服务的实际请求率（P prefill变慢/形态重优化）；日写入=实际请求率×每请求写入。默认S2000 coding+G4：fresh5%日写入≈651TB/天、fresh90%≈838TB/天；每请求写入则约从11.6k增至116.8k tok；不是漏算fresh全量写入。
- P/prefill、avgNewTokens、TTFT 平均、P/D供给、缓存命中、读回与写入均按混合平均口径计算；TTFT尾部不建模 fresh/续会话双峰分布，属于一阶平均近似。
- trace命中分布曲线使用“非首次访问/可复用block条件复用距离”归一化曲线；fresh在曲线外乘 `(1-p)`，不重复折扣。


## KV存储性能受限提示（v2.72）

KV摘要胶囊：历史前缀覆盖率低于100%或总输入命中低于(1-p)×原始历史占比时，对应胶囊标红；输出区另显示红色“KV存储性能受限”提示（理论综合命中/实际命中/缺口、全命中理论并发与实际并发缺口，以及容量/读写带宽/读回延迟的具体限制层和提升限制点）：
- 容量受限：容量比例 r<100%，KV缓存池容量小于全量工作集理想池，历史前缀不能全部驻留；
- 读带宽受限：某层读回带宽不足/读回慢于重算，命中覆盖被折减；
- 写带宽受限：当前请求率×每请求写入超过有效写带宽。


## 持久化默认台数与总吞吐量口径（v2.75）

- G3.5 持久化存储“设备台数”默认由10台改为 **6台**（单设备容量384TB默认，合计2.304PB）。
- “总吞吐量”显示 `prefill（新算+命中复用）+decode` 的全部服务tokens，命中复用计入吞吐；不是仅新算计算量。缓存容量不足导致重算更多时，总吞吐量不会因多算而虚高，并发/服务率也更低。
- 增加缓存容量应使请求率/有效输出/总服务token吞吐不下降；总吞吐量因重算减少可能下降，这是正确的连锁效应。


## UI指标卡片统一（v2.77）

- 上方部署KPI与KV缓存指标卡片统一为同一套白底细边框/圆角/内边距/字号规范；
- KV指标网格由自适应大卡片改为与上方一致的5列（1250以下3列、900以下2列）；
- KV数值字号从28px降为20px、标题/说明统一为11.5px/11px，去掉蓝色渐变大卡与品牌色描边，干净清爽且等高一致。


## G3.5 设备台数推荐按钮（v2.80）

KV持久化存储“设备台数”输入旁新增“推荐”按钮：
- 根据当前其他参数求解，找到使容量覆盖100%且实际服务率达到当前场景全命中理论服务率所需的最少台数；不追逐在途并发Q的整数批次跳变（Q含P批次/队列，吞吐已达上限时增加台数没有实际服务收益）；
- 需满足SLA；默认台数6时点击推荐仍为6；容量/带宽更小的配置会自动上调到所需最小台数；
- G4未启用时按钮禁用。


## 交互性能优化（v2.81）

- 数值输入改为140ms防抖：连续输入不逐键全量重算，停顿后只算一次；change/勾选/下拉立即重算；
- KV分层叠加收益对比改为异步分阶段计算：先渲染主结果，分层对比按状态逐项计算并更新占位区，输入变化会取消旧任务；
- 分层对比末态复用主推荐结果，减少一次全量computeAuto；
- 单元测试可通过 flushLayerCompare() 同步补齐分层对比表。


## 27B持久化回退显示 / 推荐可达性 / 输入框（v2.85）

- 配置了G4但候选退化回退更快基线时，仍按已配置G3.5容量与当前生成写入量给出SSD寿命估算（KPI/摘要/全闪表），并标注“SSD配置估算/回退配置估算”；
- 写带宽告警按每缓存实例请求率×每实例写入量比较，不再用集群总请求率误判；覆盖/命中红字阈值与1位小数显示精度对齐（0.05个百分点），避免99.997%舍入为100%却标红；
- 推荐按钮限到节点存储带宽/容量饱和点，扫描非单调回退区间：可达时推荐达到全命中理论服务率的最小台数；物理不可达时推荐最小容量台数并在输入框下明确提示“无法仅靠增加台数达到”，不再盲推向1000台；
- 设备台数输入框加宽（台数列1.45fr/最小78px），1000及3位以上数字可完整显示。


## 容量比例与有效覆盖区分（v2.86）

- KV“历史前缀覆盖”KPI副标题现在同时显示“容量比例 r%”，并说明有效覆盖受各层份额/读回约束；
- KV口径帮助明确：HBM前缀命中直接供attention使用，不设独立读回带宽/读回耗时；只有G2/G2.5/G3.5等需读回的层才受读带宽/读回耗时约束；这些层读带宽不足会使有效覆盖低于容量比例。


## HBM前缀直用（v2.87）

- 纠正HBM前缀缓存带宽语义：命中时直接供attention使用，不存在从HBM“读回”到另一介质的步骤；HBM前缀层只受容量约束，不设独立读回带宽/读回耗时约束（列表显示“直接使用/—”）；
- G2/G2.5/G3.5仍需读回，继续受读带宽/读回耗时与慢于重算约束；
- 修复此前P池按decode单步roofline预留HBM带宽、误把qwen27b HBM缓存读带宽归零的问题；
- qwen27b修复后：24台容量比例96.48%、有效覆盖96.48%；25台容量比例100%、有效覆盖100%，实际服务率123.356 req/s=全命中理论服务率；推荐最小25台且真正达到理论上限；不再需要57台来凑显示100%。


## 并行形态真实可部署性审计（v2.88）

- 固化7个模型config.json关键维度到MODELS.config（同时保存 model_configs/*.json），modelConfigIssues()计算前自查；
- 增加 shapeDeployErrors()：按SGLang server_args/模型源码校验 attention heads、KV heads、hidden/intermediate/moe_intermediate、GDN/线性attention头、EP/EP|TP|experts、PP支持、full/partial attn_dp_size；
- 显式建模 attn-dp-size（dpDeg）：TP/DP/EP/PP形态统一包含partial DP；attention DP复制attention权重但其他权重跨TP守恒；EP<TP不复制专家；KV/state/读者按attention TP分片；
- SGLang PP允许不等层分布（1<=PP<=layers），放宽旧“PP必须整除层数”；DeepSeek-V4.1 禁止PP、仅full DP；
- PD配对校验：decode PP须等于prefill PP或1；attention TP需一侧整除另一侧；主推荐与剩余GPU补位均仅接受兼容组合；
- 单元测试采用等价类：config固化核查、非DP/fullDP/partialDP、不等层PP、PP不支持、EP/linear heads/qheads非法边界、PD PP兼容类，并抽查每个模型 auto/split/pd × prefill/decode负载代表推荐的每个实际shape；
- 运行时形状枚举采用PP/DP等价类代表+层数因子，避免组合爆炸；全量规则由等价类测试覆盖。

## 参考源（v2.88审计）

- SGLang 本地源码：`/Volumes/share/agent_space/sglang_mooncake/sglang`（HEAD `8e3e2980db`）；
  核对关键文件：`python/sglang/srt/arg_groups/parallel_hook.py`、`fields/parallel.py`、`attention_hook.py`、`model_hook.py`、`model_overrides/deepseek_v4.py`（V4.1不支持PP/DPA仅full）、`models/qwen3_5.py`、`models/glm4_moe.py`、`models/glm5_next.py`、`models/kimi_k3.py`、`disaggregation/common/conn.py`（PD decode PP=prefill PP或1、attention TP一侧整除）。
- 模型 `config.json` 已固化到 `model_configs/{qwen38,qwen4,glm53,glm53flash,dsv41,qwen27b,kimi31}.json`，并嵌入 `MODELS.config`；`modelConfigIssues()` 自查关键维度。


## Reviewer findings 处理（v2.89）

- Reviewer硬漏洞：SGLang HEAD 8e3e2980db 未注册 Kimi-K3.1 config 的 `KimiK31ForConditionalGeneration/KimiLinearForCausalLM` 架构；计算器现在标记Kimia31.sglangArchSupported=false，shapeDeployErrors拒绝、compute返回unsupportedModel错误页，不再给出Kimi推荐形状；
- PD `pdParallelCompatible(p,d,m)`：除 decode PP=prefill PP或1、attention TP一侧整除外，按common/conn.py增加SWA混合模型(hasSwa，如dsv41)在PP>1时禁止P/D不同attention TP；dsv41本身PP已被禁止；
- DeepSeek-V4.1 full DPA附加条件备注：需CUDA、attn_cp_size=1、moe_a2a_backend∈{none,megamoe}（HIP仅none）；计算器未建模CP/backend，部署时须满足；
- config自检补MoE topk与shared expert intermediate核对；测试核对config固化与scheduled raw config一致性。


## KV告警分级（v2.90）

- 按与理论天花板相对差距分级：并发/命中差距 >20% → 强烈红色告警(strong)；10–20% → 琥珀色中等告警(warn)；<10% → 浅灰轻微提示(mild，可忽略)。差距比例取并发缺口/全命中理论并发 与 命中缺口/理论命中 的较大值；
- 轻微提示不显示详细“提升限制点”，一行说明差距很小可忽略；中等告警使用琥珀色并降低字重；只有>20%差距保留强烈红框；
- 截图126.4 vs148.4=14.8% → 中等琥珀色告警。

## KV容量换算与按容量/带宽台数（v2.93）

- 全闪持久化层“每请求写入量”数值改为容量（如 MB/GB），旁注对应 tok/请求；
- 现实工作集模型新增：
  - 每token KV容量、每请求历史前缀KV容量（原始续会话 histLen×每token KV）；
  - 按容量需要G3.5台数 = ceil(C_full ÷ 单设备容量)；
  - 按带宽需要G3.5台数：按当前P形态、全命中理论服务率下P实例并发所需的G3.5单实例读带宽×P实例数÷单设备带宽（受节点总带宽约束）；
- 默认配置下容量需5台、带宽需8台，与推荐8台的分解一致。


## 带宽台数拆解口径修正及fresh形状跳变（v2.94）

- “按带宽需要台数”使用有效历史 H_eff（fresh已折减）计算每请求G3.5读取容量，不再误用原始rawH（rawH仅用于C_full/缓存条数）；
- 目标请求供给采用与推荐一致的0.1%容差，避免51599 vs 51600的浮点边界误触发更高并发/更多设备；
- 默认配置freshSessionPct=5/15/25时：容量需求恒5台；按带宽需求分别8/3/9台，推荐=max(capacity,bw)=8/5/9台；
- 15→25台数回升不是“重算更快”导致，而是推荐P形态改变：p15为TP4×PP2×DP4、52个P实例、单实例并发1；p25为TP16×DP1×DP16、27个P实例、单实例并发2；P实例数减少使每实例分到的G4带宽要求升高（12.8→78.7GB/s），带宽设备需求3→9。


## TTFT/decode目标始终可编辑（v2.95）

- 场景预设只锁定历史前缀/新增前缀/输出长度；TTFT目标与decode目标输入框始终启用；
- 选择场景时 `syncScenario()` 仍会填入该场景默认 TTFT（总前缀×0.06ms，60s/1M）和按模型默认 decode（≥2T超大模型50tok/s，其余含Flash 80tok/s）；
- 用户随后修改目标立即生效（readCfg读取），切换场景时才重新填默认；
- 测试更新为预设场景下目标可编辑、手改生效、切场景重置默认。


## 自动模式SLA达标优先（v2.96）

- computeAuto(): PD可部署但SLA不达标、split可部署且SLA达标时，自动选择split；PD与split都达标时仍优先PD；两者都不达标时保留PD告警；
- 修复数学推理(math)短提示+长输出场景：默认PD的TTFT不达，过去被保留为推荐；现在自动回退到SLA达标的不分离形态；
- UI自动选项和autoNote说明同步更新；手动pdMode='pd'仍保留PD并告警。


## KV持久化设置布局整理（v2.97）

- 原三列一行拥挤、第二行只剩每节点带宽且大量留白；改为两行两列均衡布局：
  - 第一行：单设备容量 TB | 持久化存储单设备带宽 GB/s；
  - 第二行：设备台数（含推荐按钮） | 每计算节点存储带宽 GB/s；
- g4n输入行采用等宽两列，输入/推荐按钮使用flex防挤压、按钮不换行，说明文字紧接第二行。


## KV存储输入区统一排版（v2.98）

- 弃用并列设备参数与节点带宽的拼配行；统一为分组字段行（左标签固定列、右输入拉伸）：
  - G2/G2.5 每计算节点缓存容量；
  - G3.5 持久化存储设备（单设备容量、单设备带宽、设备台数+推荐）；
  - 计算节点侧存储链路（每计算节点存储带宽）单独一组；
  - SSD写入寿命（DWPD、目标寿命）单独一组；
- 层开关集中在上方，每组有明确小标题，设备参数与节点参数不再混放；无空半行。


## 容量/带宽台数移至全闪持久化层（v2.99）

- 从“现实工作集模型”表移除“按容量需要G3.5台数/按带宽需要G3.5台数”两行；
- 两行移入下方“全闪持久化层”表的末尾，紧接SSD额定写入量，仍使用同一数值与解释；
- 测试调整断言两行位于全闪持久化层段落内、不在现实工作集表格中。


## 增加请求吞吐率指标卡（RPM）（v2.01.00）

- 在“最大并发请求数”KPI卡之前新增 请求吞吐率（RPM）卡；
- 请求吞吐率 = 实际服务率(req/s) × 60；PD用best.rate，一体化用 tInst×nInst÷(inLen+outLen)；
- 上方KPI网格由5列改为6列；KV指标区仍为5列（5个KV指标）；
- 覆盖PD与不分离两种渲染分支与测试。


## 版本编号调整（v2.01.x）

保持v2前缀，不再使用v3.x：
- v3.00 → v2.01.00（请求吞吐率指标卡/RPM）
- v3.01 → v2.01.01（最大并发请求数命名）
- v3.02 → v2.01.02（RPM→请求数/分钟过渡）
- v3.03 → v2.01.03（最终指标名：请求吞吐率）


## 理论三视角在SLA不可达时显示最高可达值（v2.01.04）

- computeAllDBound保留未达decode SLA的纯D形态用于诊断；返回 bestDecodePerStream/bestDecodeShape/bestDecodeGpus；
- renderAllD在无SLA可达纯D形态时仍渲染三个卡片：全部重算地板、当前场景全命中天花板、D-only最高单流decode；
- qwen38默认BF16/512 S2000：SLA下纯D最高单流 decode≈74.4 tok/s（TP16×PP4×EP16，64卡/实例，batch1），目标80 tok/s，缺口5.6；不再显示“暂无可用值”；
- 默认PD的decode≈65.5 tok/s、TTFT≈5777ms>5160，均未达；测试覆盖卡片与最高值。


## 默认目标调整（v2.01.05）

- 冷 prefill效率基准：1M token前缀 TTFT 目标40s→60s；TARGET_PREFILL_TPS_RATIO=0.06ms/token（约16.67K tok/s）；场景默认TTFT=前缀长度×0.06ms（coding129K→7740ms）；自定义前缀自动估算同步使用60s/1M口径；
- decode默认目标按模型：总参数≥2T的超大模型（qwen38 2.446T、kimi31 2.78T）默认50 tok/s；其余模型（含GLM-5.3-Flash、DeepSeek-V4.1-Flash）默认80 tok/s；
- 切换模型时调用syncDecodeTarget()重填该模型decode默认；切换场景时同步按当前模型取defaultDecodeTarget；用户仍可手动改目标值，场景/模型切换才重置默认。

## 最接近理论推荐、30%告警阈值、理论四视角（v2.01.06）

- G3.5推荐按钮不再要求必须先达到全命中理论服务率：在容量100%且G3.5生效的候选中（优先SLA达标池），遍历到带宽/容量饱和点satN，按实际服务率与fullHitRate的缺口最小选台数，同缺口取更小台数；SLA仍优先但若全范围无SLA达标候选则取最接近服务率并提示SLA未达；
- KV性能告警改为仅相对理论天花板差距>30%才显示强告警，≤30%不输出告警（旧10/20%分级失效）；
- 理论能力视角从3个增加到4个：全部重算地板、当前场景全命中天花板、D-only最高单流decode/理论天花板、请求吞吐率（当前配置实际服务率，单位req/s），标题改“理论能力四视角”；
- 默认TTFT口径60s/1M与模型decode默认50/80变更一并发布。


## TTFT单位澄清与5秒场景（v2.01.07）

- TTFT目标输入框单位是**毫秒/流**；想设5秒应填 **5000**，填5表示5ms（极小目标，任何形态都不可能达标）；
- 默认coding/60s1M口径下TTFT目标7740ms；若手动改为5000ms，GLM-5.3/S2000默认配置仍能SLA达标：TTFT约3571ms≤5000ms、decode约82.5≥80tok/s，推荐PD（TP8×DP2/EP8 P形态）并发约126；
- UI标签/帮助增加“ms/流（5秒填5000）”，并用title/placeholder提示；
- 不强制重置用户手改目标，保留“始终可编辑、场景切换才重填默认”的行为。


## TTFT输入提示精简（v2.01.08）

- 去掉TTFT目标标签、tooltip、placeholder里的“5秒填5000/5秒请输入5000”提示；只保留单位 `ms / 流`；帮助文字也仅说明单位是ms/流；功能与换算不变（5秒仍输入5000）。


## 请求吞吐率统一为每分钟 reqs/m（v2.01.09）

- 理论四视角的“请求吞吐率”改为每分钟展示：值=当前实际服务率(req/s)×60，单位 `reqs/m`；理论上限对照（floorRate/idealRate）同步×60为reqs/m；摘要pill/help同步；
- 上方KPI同名卡单位也统一为 `reqs/m`（值仍为req/s×60）；服务率仍以req/s作为中间计算口径。


## 未达理论最大吞吐率提示（v2.01.10）

- 输出区新增告警（琥珀色warn）：实际请求吞吐率 < 全命中理论最大吞吐率时显示标题“未达理论最大吞吐率”；
- 显示当前/理论 req/s、每分钟reqs/m、缺口req/s与百分比，以及受限因素：P池供给受限（P实例数/每实例整数并发/P TTFT目标/prefill形态）、D池decode受限、KV读回耗时/带宽、容量比例/覆盖不足、一体化实例并发/SLA/HBM等；
- 在PD与一体化输出分支均插入，位于SLA告警之后、KV性能告警之前；
- 当前截图配置（TTFT6000/g4N7）会显示实际27.17 vs 理论27.23，缺口0.07 req/s(0.24%)，并指出P池供给受限与G3.5读回。


## 理论地板/全命中卡补充每分钟吞吐对照（v2.01.11）

- 全部重算理论地板卡：请求吞吐率 X req/s（X×60 reqs/m）· decode tok/s；
- 当前场景全命中理论天花板卡：同样补 reqs/m；
- 明确区分“并发条数”（在途库存）与“每分钟完成请求数”（吞吐流量）；请求吞吐率卡理论对照的187.53/1.63k reqs/m即 floorRate×60 / idealRate×60。


## 并发指标改为平均并发（v2.01.12）

- KPI“最大并发请求数”→“平均并发请求数”，显示1位小数、单位条；口径=请求吞吐率×平均停留时间（Little's Law）；PD P按FIFO均值(B+1)/2，D按完整decode；非在线人数；
- 理论四视角：全部重算理论地板/当前场景全命中的数值统一按平均并发显示（1位小数）；副说明由“最大SLA并发”改“平均并发（吞吐×平均停留）”；D-only天花板也标注饱和纯D平均在途≈活跃批并显示1位小数；摘要pill同步；
- 单个P/D实例的整数 batch 仍保留作为调度容量/SLA检查的物理上限，但对外主并发指标为平均并发（可为小数）；SLA失败的形态 fallback 也使用 average concInst 而非整数B；
- 帮助与自动模式说明同步改用平均并发。


## 指标展示精简（v2.01.13）

- 推荐配置KPI：去掉独立“请求吞吐率”卡；主卡改为“并发请求”并放在首位，显示1位小数平均并发，说明文字简化为“吞吐 X reqs/s · P/D实例卡数”；请求吞吐率统一用 reqs/s，不再显示reqs/m；
- KPI网格恢复5列（并发请求、总吞吐量、P prefill/D decode或prefill/decode、单token KV）；
- 理论能力从四视角恢复三视角：全部重算地板/当前场景全命中/D-only天花板；取消独立请求吞吐率卡和摘要pill；三个天花板卡继续显示请求吞吐率，单位reqs/s；
- 未达理论最大吞吐率告警改用reqs/s并去掉每分钟换算；帮助/测试同步。


## 全局P95混合批次连续B（v2.01.14）

- 按“全部请求的TTFT的P95”口径，将B从固定整数升级为时间混合的连续批容量：B=b+frac按(1-frac)时间运行b批、frac时间运行b+1批；请求TTFT按混合分布权重计算P95（ttftQueueMs支持小数B），超过目标的比例≤1-q即满足SLA；
- P侧/一体化求解在整数最大可行批之上继续解析计算最大小数B（P95: ceil(q*b)/q，上限slots/下个整数），再用缓存/读回/性能反馈检查；缓存/内存按峰值ceil(B)预留；
- 当前TTFT6000/g4N7默认：P每实例B≈7.368，PTTFT≈5913ms≤6000，P池21实例供给≈27.23reqs/s=D池上限，实际吞吐达全命中理论27.2339（7台即可），平均并发≈153.83条（浮点）；不再显示“未达理论最大吞吐率”告警；
- SLA分位P50/P75/P95/P99及mean均支持小数B；D侧decode仍按原目标检查；tests/tests all updated.


## Reviewer 复核修订（v2.01.15）

- 分位阈值恰为整数时（q*B为整数）：继续尝试下一个分位阈值 `(ceil(qB)+1)/q`（cap到下一整数批），不再停在同一整数B，避免低估可行小数B；
- 混合P实例的P95/P99/SLA分位展示改为各实例分位的最坏值（保守上界），不再用请求加权平均压低尾部；
- 告警中P每实例并发改为显示平均小数批/混合实例，并说明实际峰值按ceil预留；
- 说明：小数B的perf/吞吐/缓存按连续曲线求值（mean-field近似），TTFT按相邻整数批混合分布；不是严格的相邻整数批perf状态插值；缓存不足/低B/高命中时会有小幅模型偏差；最终PD实际缓存变差时fallback按floor到整数（保守）。
- 未改D侧decode整数批口径；未做真实调度器验证，时间混合相邻整数批仍是模型假设。


## 推荐按钮加速+进度条（v2.01.16）

- 推荐算法从0..satN逐一全量求解改为二分查找：先定位容量覆盖/G3.5生效门槛，再二分最小达到全命中理论服务率的台数；不可达时按平台缺口二分最小最接近台数；复用参考全命中模型，跳过每次n重算理想/全命中/D-only诊断；27B推荐约30s→约4s，默认约4s；
- 推荐改为async分步执行，每评估一个候选间让出UI事件循环；推荐按钮旁新增 `g4Progress` 进度条与文字（已评估候选数、搜索范围、百分比），开始时显示、完成后隐藏；按钮计算期间disabled；所有入口点击仍触发同一函数；
- 测试中的recommendG4N调用改为await；新增进度条显隐测试；测试118。


## 平均并发低于全命中理论均值的中性说明（v2.01.17）

- 当请求吞吐率已达全命中理论最大值（容差0.1%）但平均并发低于 fullHitConc（>0.1%）时，输出区显示中性“平均并发口径说明”：当前/理论平均并发、条数缺口/百分比、平均停留时间对比；明确平均并发=吞吐×平均停留，吞吐相同而并发更低代表在途/排队更少，不是吞吐未达标，因此不触发“未达理论最大吞吐率”告警；
- 不改变告警阈值/推荐选择：推荐和吞吐告警仍以请求吞吐率为准；KV性能告警仍只对>30%差距显示；平均并发天花板不是吞吐SLA目标。


## 对齐吞吐口径：天花板/实际主值统一reqs/s（v2.01.18）

- 推荐配置首卡及理论三视角主值统一为请求吞吐率reqs/s（floor/ideal/D-only/actual同一单位可直接对齐）；平均并发降为卡片说明中的副指标（保留平均吞吐×平均停留解释）；
- 顶栏理论pills同步reqs/s；help口径更新；消除“160.2条 vs 153.8条”被误读为吞吐缺口的问题（实际吞吐27.23=理论27.23；并发差异来自平均停留/理想P批次不同）；
- 中性平均并发说明继续保留。


## 现实工作集表数值列右对齐（v2.01.18）

- “KV命中分布”的文本值单元格补上数值列class（统一分布/正态/对数正态/Qwen trace校准分布）与其余数值一起右对齐；表头数值列本就右对齐。


## 修正G3.5带宽需求读入量（v2.01.19）

- 旧实现用TTFT预算反推单请求读回时长再得带宽，不含持续并发请求的读入量，且在小数B下可能直接判为“无需读回预算”，低估G3.5读流量；
- 新口径：目标全命中请求率 × 每请求实际从G3.5读取字节数。每请求G3.5读回字节取实际g4.readBytes（受层覆盖/有效历史折减，不是原始历史前缀总容量；默认约5.19GB，原始每请求历史5.9GB）；目标27.23reqs/s→聚合141.38GB/s≈0.14TB/s（旧显示≈0.09TB/s），每P实例27.23/21×5.19≈6.73GB/s；
- 单设备240GB/s×1=240GB/s>141.38GB/s，节点存储80GB/s×128=10.24TB/s也足够，所以“按带宽需要1台”仍成立，但读入量/余量显示已修正；当前6台主要受容量5台+TTFT/SLA读回延迟约束；
- 页面带宽行明确显示每请求G3.5读回字节 × 目标请求率、每P实例/聚合GB/s与所需台数。


## KV全闪设备带宽按80%有效折算（v2.01.20）

- 输入g4Bw保持物理带宽；模型在分层缓存G3.5聚合/每实例带宽、PD混合P实际缓存、G3.5带宽台数、推荐搜索饱和带宽等处统一乘CAL.g4BwEff=0.8（有效带宽）；
- 带宽台数按有效单设备带宽计算（如物理240GB/s→有效192GB/s）；带宽行说明显示输入×80%；节点存储链路nodeStoreBw与其它层不折减；
- 当前截图目标读带宽约141GB/s，仍只需1台有效192GB/s；容量需5台、推荐6台主要受TTFT/SLA约束；
- 输入框title提示物理带宽按80%折算有效带宽。


## 移除平均并发口径说明（v2.01.21）

- 用户反馈该中性说明没有必要；删除renderConcurrencyNote函数及两处输出调用；保留吞吐未达告警/推荐/KV告警和平均并发副指标；移除相关测试。


## 分层叠加收益表改请求吞吐率主行（v2.01.22）

- “最大在途请求数”行改为“请求吞吐率 reqs/s”；“并发相对重算”改为“请求吞吐率相对重算”；
- 解释：平均并发=吞吐×平均停留；加缓存后命中降低停留时间，平均并发可下降（旧表出现负收益），但请求吞吐率不应下降；以吞吐/SLA判断缓存收益；
- 表内仍保留总吞吐量tok/s及相对重算行；不再把平均并发负增长当性能退化。


## 推荐说明区分容量/聚合带宽/读回延迟（v2.01.23）

- 推荐成功说明补充：容量需X台、按聚合带宽需Y台；推荐台数还需满足TTFT/SLA下的G3.5读回延迟，使P批次足以达到全命中目标吞吐；
- 解释三约束不同：容量=能装下C_full；带宽=目标请求率×每请求G3.5字节的持续聚合吞吐；读回延迟=单请求在TTFT服务间隔内读回所需字节，需更多设备分摊并行带宽；推荐取三者共同可行最小台数。


## 请求吞吐率卡显示平均停留时间（v2.01.24）

- 推荐配置首卡“请求吞吐率”说明中补充“平均停留 X.XX s”：平均停留时间=平均并发÷请求吞吐率，同时保留平均并发/P/D实例卡数；
- PD与一体化两种输出分支均加；


## 页面刷新后自动按默认参数推荐（v2.01.25）

- init末尾加入：若G4已启用，页面DOMContentLoaded并首次渲染后setTimeout执行一次recommendG4N；不再把输入框初始固定6台当最终推荐；
- 默认参数（S2000/4卡节点/128节点/GLM-5.3/coding/TTFT7740/G4 240GB/s×80%）下自动推荐最小8台（容量需8台、按聚合带宽需2台，读回延迟约束使最小可行台数为8）；进度条在刷新时也会显示；


## 取消推荐目标选择按钮，固定请求吞吐率目标（v2.01.26）

- 删除SLA口径区“按并发数最高/按吞吐Token数最高”两个radio选择控件及其监听；改为静态pill“目标：请求吞吐率最大”；
- 默认且固定objective=throughput；推荐头/分层对比说明改为请求吞吐率最高；内部setObjective API保留供测试，但页面不再暴露切换；
- 由于场景固定inLen/outLen，总服务token吞吐=请求吞吐率×(inLen+outLen)，与请求吞吐率最大化等价；主指标已为reqs/s，不再让用户在平均并发/Token吞吐间选择。


## 取消推荐说明单独解释，综合台数移到输出表（v2.01.27）

- 推荐说明恢复简短“已达到...推荐最小 X 台。”，不再附加容量/带宽/延迟解释；
- 输出区G3.5表新增“推荐最小G3.5台数（综合）”行：显示与推荐按钮一致的最终台数，说明其为容量台数、聚合带宽台数与TTFT/SLA读回延迟共同可行最小台数；容量/带宽分项行保留；
- 推荐结果记录 lastG4Rec（按当前参数除g4N外key），renderKV据此显示综合行；无推荐结果时显示—/提示点击推荐。


## Reviewer增量复核修订（v2.01.28）

- recommendG4N入口显式读取当前slaPct并纳入g4RecKey：修复P99下推荐成功但输出综合行因key默认95不匹配显示—；
- 推荐异步结束前比较当前参数key与startRecKey；推荐中途改参数则丢弃旧答案并提示，不把旧结果写回g4N；
- 混合P形态（pMix>1）输出G3.5综合行隐藏，避免g4SizingInfo只支持单P形态却显示“共同可行”台数；
- README清理已取消的目标切换旧描述；
- 残余风险：异步二分假设fullPred/plateauPred单调，auto模式下模式/形状切换未严格证明；目前未发现实际漏最优反例，保留为残余风险。


## User-agent 试用反馈修复（v2.01.29）

- 跨午夜忙时窗口：20→5识别为9小时（busyWindowHours；0→24为24小时），不再静默清零；
- PP覆盖标签改为“1≤PP≤层数，允许不等层”（SGLang get_pp_indices支持不等层，PP5合法）；对TP非2的幂/超域、PP超层数/模型不支持PP给出明确错误，避免误报显存不足；
- 底部“平均在途”改为“每实例平均在途”；SLA说明补充“切换SLA后重算；数值不变表示当前瓶颈/形态不受分位约束”；
- 输入clamp提示：节点/GPU数/显存利用率/忙闲窗口/DWPD/wsHours/G4容量带宽台数/新会话比例等越界时在输出头显示“输入校正：...按X计算”；
- “SSD额定写入量”改为容量×DWPD×5年（不再显示容量GB）；P/D供给rate显示两位小数；术语统一；
- 用户反馈的配置持久化/分享链接属于产品功能建议，本轮未实现（页面保持无状态单文件；刷新默认参数自动推荐）；PP5非非法（旧标签误导）；P99/P95并发相同可因瓶颈不在该分位约束；
- 新增跨午夜/PP/TP/clamp/SSD测试，总数124。

## 推荐目标改为SLA达标且请求吞吐率最大（v2.01.30）

- 推荐说明不再出现容量/聚合带宽/延迟分项解释；推荐目标固定为：在SLA达标候选中选择请求吞吐率最大者，并列取最小台数；
- 推荐搜索不再要求容量覆盖100%/G3.5生效作为硬门槛（二者只影响实际吞吐/SLA）；先找SLA达标且达到全命中理论的最小台数，否则找SLA达标且达到搜索范围最大吞吐平台的台数，显示实际最大请求吞吐率与理论缺口；
- 输出综合行说明同步为“SLA达标且请求吞吐率最大的最小台数；与推荐按钮一致”；


## 拓扑输入标签改名（v2.01.31）

- 计算节点输入区“超节点域内节点数（域内高速互联）”改为“SCALE-UP域内互联节点数”，去掉括号说明；字段id nodesPerDomain与计算不变。


## SCALE-UP互联带宽标签（v2.01.32）

- 计算节点输入区“域内互联带宽 GB/s / GPU”改为“SCALE-UP互联带宽 GB/s / GPU”，字段id nvBW与计算逻辑不变。


## SCALE-UP互联带宽标签（v2.01.33）

- 将“SCALE-UP域内互联带宽”进一步简化为“SCALE-UP互联带宽”；单位GB/s / GPU与字段id nvBW不变。


## 默认G2/G2.5容量调整（v2.01.34）

- G2主机内存缓存默认每节点384GB（原512GB）；G2.5 RDMA池默认每节点640GB（原1024GB）；
- HTML默认value、readCfg fallback、测试harness DEFAULT_INPUTS同步；算法逻辑不变。

## 未达理论吞吐告警细化P限制因素（v2.01.35）

- P侧告警给出下一整数批次B估算P95 TTFT，若超目标则写明“P批次被TTFT封顶”，并指出需增加G4设备/降低读回延迟或提升prefill供给；
- 修复告警单位：TTFT/读回用msf（不再出现kms），读带宽用fmtBw（如3.58TB/s而非3.58kGB/s）；

## 推荐算法经济化（v2.01.36）

- 默认经济推荐：SLA达标且容量覆盖100%、请求吞吐率达到可实现最大值99%的最小G3.5台数；
- 同时计算并输出“理论满配G3.5台数（参考）”：达到全命中理论最大吞吐的最小台数，仅作峰值参考；
- 推荐说明给出实际吞吐/可实现最大值百分比/理论最大值；若存在理论满配台数，说明继续加台提升多少reqs/s；
- 输出G3.5表分两行：经济推荐台数与理论满配参考台数；
- 例：BW1100/1024卡/G4N10场景，n4已SLA达标+容量100%+14.79/14.90=99.25%，经济推荐4台；理论满配19台（仅+0.11 reqs/s）。

## 未达理论最大吞吐告警阈值与理论口径说明（v2.01.37）

- 理论天花板按理想HBM无限容量、所有历史前缀KV读回耗时0计算，是理论上界；实际存在G2/G2.5/G3.5读回延迟与有限容量，略低于天花板是常态；
- “未达理论最大吞吐率”告警阈值改为相对全命中理论最大差距>10%才显示（CAL.rateAlertGap=0.10）；≤10%不告警；SLA未达仍单独提示；
- 理论视角帮助文字补充口径说明；
- 原0.75%差距的BW1100场景不再提示该告警。

## 经济推荐改为每台G4吞吐最优（v2.01.38）

- 修复固定99%阈值在离散台阶处造成64节点9台、128节点5台倒挂：改为SLA达标+容量覆盖100%下，选择 rate/n（每台G4带来的请求吞吐）最大的最小台数；
- 理论满配台数仍单独显示作参考；说明给出经济台数、吞吐/可实现最大百分比、理论满配台数及继续加台提升；
- 实例：默认S2000/GLM53/coding（nvBW900/fresh5）64节点→4台（100%容量/SLA，13.43 vs full13.62≈98.6%），128节点→5台（27.23 full），单调；BW1100→4台 vs full19。

## 推荐卡cold prefill口径澄清（v2.01.39）

- P/一体化推荐卡“prefill X ms/请求”改为“冷单流prefill X ms/请求（完整输入·B=1基准）”，改用msf输出不再kms；
- 卡片补充实际P95 TTFT，避免把完整输入单流冷prefill基准误当SLA TTFT；
- 实际TTFT口径：有效未命中token prefill服务时间+KV读回 + P FIFO批次排队 + 交接，SLA以P95判定。

## 显示满足SLA的最大在途请求数（v2.01.40）

- 输出区请求吞吐率KPI说明新增“最大在途 X 条”，与“平均并发 Y 条”并列区分；
- HBM布局表新增“满足SLA的最大在途请求”行：PD为 P ceil(B)×实例 + D B×实例；一体化为实例×ceil(B)；并修正原“HBM在途KV(P+D)条”使用KV副本字节换算的问题，改为真实请求条数；
- 示例默认场景平均并发166条，最大在途P189+D66=255条。

## 用户视角去除B术语（v2.01.41）

- 推荐卡冷单流prefill说明去掉“（完整输入·B=1基准）”，只显示“冷单流prefill X ms/请求”；
- P受限告警“下一档B=8”改为“下一档每实例并发8条”，“小数B为时间混合/ceil”改为“相邻整数批次按时间混合/瞬时峰值向上取整”；
- 同步包含v2.01.40的最大在途展示。

## SLA达标徽标补充最大在途（v2.01.42）

- SLA达标成功横幅追加“满足SLA最大在途 X 条”；
- KPI说明的“最大在途”标签改为“满足SLA最大在途”，与平均并发区分。

## 平均并发口径标注满载稳态（v2.01.43）

- KPI说明改为“平均并发（满载稳态）”，明确不按忙闲负荷加权；
- 忙闲时段产能区补充说明：日均加权只作用于token产能与SSD写入，平均并发/最大在途不随忙闲负荷百分比缩放；
- 平均并发=满载稳态吞吐×平均停留；最大在途=峰值槽位上限；忙时100%时平均并发仍为稳态值，不等于峰值255。


## 自定义 GPU 可编辑算力/显存 + A100 SXM 规格（v2.01.44）

- GPU 型号选择 `自定义型号` 时，算力卡片变为可编辑输入：FP4 稠密 / FP8 稠密 / BF16 稠密（TFLOPS）、显存容量（GB）、显存带宽（GB/s）；SCALE-UP互联带宽仍用下方独立输入。
- `readCfg` 返回 `gpuFp4/gpuFp8/gpuBf16/gpuMem/gpuBw`，`computeCore` 经 `gpuSpecOf(cfg)` 覆盖 `GPUS.custom`，所以算力、显存容量、显存带宽真实参与全部容量/性能计算和推荐。
- FP8/FP4 填 0 表示该精度不支持，`computeTier` 自动回退按 BF16 算力估算；BF16 算力/显存/带宽任一为 0 时输出区提示“自定义 GPU 参数无效”，不再用默认 S2000 冒充。
- 预设 NVIDIA A100 SXM 80GB：BF16 312 TFLOPS、80GB HBM2e、2,039 GB/s、NVLink 600 GB/s（规格与来源见上）。


## A100 型号改为 40GB SXM（v2.01.45）

- 按 NVIDIA 官方 A100 数据表，将 `a100` 条目改为 **NVIDIA A100 SXM 40GB**：BF16 稠密 312 TFLOPS、HBM2 40GB、显存带宽 1,555 GB/s、NVLink 600 GB/s、TDP 400W；无 FP8/FP4（选 FP8/FP4 权重回退 BF16 算力）。来源：NVIDIA A100 Tensor Core GPU Datasheet。


## KV 容量校验与 reviewer 确认的修正（v2.01.46）

### 与 kvcache.ai 逐项核对（2026-12-29）

- 每 token KV+indexer 与 kvcache.ai 同模型、同精度完全一致：GLM-5.3 95232/47616/23808 B；GLM-5.3-Flash 11627/5995/3179 B；Qwen3.8-2.4T-A95B 94208/47104/23552 B；Qwen3.8-27B 65536/32768/16384 B；DeepSeek-V4.1-Flash-1017 FP4+MXFP4 890 B；Kimi-K3.1-Pro packed FP8 18912 B。
- 每请求 KV：纯注意力模型（GLM-5.3、DSV41）与 kvcache.ai 逐字节一致；混合线性注意力模型差值 = 4×单个 recurrent state checkpoint，原因是我们按 SGLang 运行态预留 5 个 state slot/请求（默认 extra_buffer + overlap），kvcache.ai 的逻辑 payload 只算 0 或 1 个 checkpoint。
- Qwen3.8 的 recurrent state 精度按 SGLang 默认 `mamba_ssm_dtype=float32`（checkpoint 声明精度）；kvcache.ai 的 Qwen 默认 BF16 是显式 `--mamba-ssm-dtype bfloat16` 低精度选项。把 kvcache.ai 切到 FP32 后单 checkpoint 状态字节与我们逐位相等。

### 修正 1：缓存前缀容量计入 1 个 recurrent checkpoint

- 混合线性模型（GLM-5.3-Flash、Qwen3.8-2.4T、Qwen3.8-27B、Kimi-K3.1-Pro）前缀复用需要 KV 前缀同时保留 matching recurrent checkpoint（SGLang 文档）。
- `evalCacheCoverage` / C_full / 容量比例 / 可存条数 / HBM prefixSlots / 集群 KV 池可存条数 现在每条缓存前缀按 `histLen×kvTok + fixedStateBytesOf(m)` 计算；纯注意力模型 checkpoint=0，数值不变。
- 影响示例：Qwen3.8-27B coding hist=123840 时每条缓存前缀从 8.116GB 变为 8.270GB（+1.9%）；推荐台数 25→26（C_full 25.47 台→26 台）。

### 修正 2：PP>1 时 state 槽数按 4 个（overlap 关闭）

- SGLang 默认 extra_buffer + overlap scheduler：5 slots/running request；`--pp-size > 1` 或关闭 overlap 时 overlap 关闭 → 4 slots（SGLang hybrid cache tuning 文档）。
- `mambaSlotsForShape(shape)` 按形态 PP 返回 5/4；用于 HBM 槽位、每步 state 读写、perGPUMem、单请求 KV 显示（PD 取 P/D 较保守最大值）。PP=1 仍 5 槽。

### 已知边界（未改公式）

- `--mamba-radix-cache-strategy` 的其他策略（extra_buffer_lazy=4、no_buffer=3 等）、speculative draft states 未建模；本工具按默认 extra_buffer 口径。
- checkpoint 计入容量/可存条数/G3.5 容量；其读回/写入带宽与 SSD 写入尚未单独计时间。
- Kimi 的“FP8”是本工具默认 SGLang packed MLA（对应 kvcache.ai `fp8_sglang_packed` 18912B/token），kvcache.ai 另有普通 fp8_int8=16992B/token；DSV41 只有原生 FP4 固定配置，选 BF16/FP8 是外推值。


## GPU型号自动联动SCALE-UP带宽 + INT8/INT4算力（v2.01.47）

- 选择 GPU 型号时 `syncGpuNvBw()` 把该 GPU 的 `nv`（NVLink/SCALE-UP 带宽 GB/s per GPU）写入 `nvBW` 输入框；页面初始化也按默认 S2000 填入 1600 GB/s。A100 SXM 40GB → 600，H200 → 900，B200 → 1800。RTX 4090 无 NVLink，按 PCIe 4.0 x16 口径取 32 GB/s（详见 v2.01.49 节）；之后用户仍可手动覆盖。
- GPU 表新增 `int8`/`int4` 稠密算力（TOPS），GPU 规格卡片显示 INT8/INT4 行；自定义型号的规格编辑区新增 INT8/INT4 输入框。
- 官方可查值（稠密）：H200 1979 TOPS、H100 SXM 1979、B200 4500、B300 153.5（Blackwell Ultra 官方数据表；该卡强化 FP4，INT8 规格显著低于 B200）、A100 SXM 40GB 624、RTX 4090 660.6；海光 S2000/BW1100 未公开官方值，显示—。NVIDIA 数据表未单列 INT4 TOPS（INT4 权重通常按 W4A16 走 BF16/FP16 算力），预设卡 int4 为空；自定义型号可手填。
  来源：NVIDIA H200/A100 官方数据表、NVIDIA Blackwell/Blackwell Ultra 数据表、NVIDIA GeForce RTX 4090 规格（CDAQ 汇总 NVIDIA Ada whitepaper）。
- 权重精度下拉新增 **INT8** 选项（1 B/参数）；`computeTier` 支持 int8/int4：对应 GPU 有该算力时使用，否则回退 BF16。INT4 保持 W4A16 标定口径：预设 4090 的 `int4=null`，仍按 BF16 算力（4×4090 INT4 标定点不变）；仅当自定义 GPU 明确填入 INT4 TOPS 时才用 INT4 算力。


## PP覆盖标签精简（v2.01.48）

- 去掉“允许不等层”后缀，标签改为“PP 覆盖 0=自动；1≤PP≤层数”，避免文字贴右边缘；SGLang不等层支持的行为不变。


## RTX 4090 48GB 与 PCIe 联动（v2.01.49）

- 预设 `rt4090` 改为 **RTX 4090 48GB（魔改版·标定用）**：`mem=48` GB，其余规格同公版 RTX 4090（BF16 165 TF、INT8 660.6 TOPS、显存带宽 1008 GB/s、无 FP8/FP4 算力）。显存容量提升会影响 4090 上的可装卡数与显存可行性判断，标定锚点（2×4090、27B INT4、56K prompt）计算值不变。
- **PCIe 规格确认**：NVIDIA 官方产品页规格表写明 `PCI Express Gen 4`、`NVIDIA NVLink (SLI-Ready): No`；公版 RTX 4090 的接口为 **PCIe 4.0 x16**（16 GT/s × 16 lane，单向理论约 31.5 GB/s；本工具沿用标定口径取 32 GB/s）。魔改 48GB 只改显存容量，不增加 NVLink。来源：[NVIDIA GeForce RTX 4090 官方规格](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/)、[NVIDIA Ada GPU 架构白皮书](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf)。
- GPU 表 `rt4090` 不再使用虚拟的 `nv`（NVLink）字段：改为 `nvLink:false`、`pcie:32`。
- 选择 RTX 4090 时：`syncGpuPcieBw` 先把 `pcieBW`（PCIe 带宽输入框）填为该型号的 32 GB/s，并保存进入前的 PCIe 值；`syncGpuNvBw` 再把 `nvBW`（SCALE-UP 互联带宽）设为同一值。之后用户修改 `pcieBW` 时，4090 的 `nvBW` 自动跟随（`syncPcieToNvBw`）；切回有 NVLink 的 GPU 时恢复之前保存的 `pcieBW`，不会把 4090 的 PCIe 值残留给其他 GPU，其他有 NVLink 的 GPU 的 `nvBW` 仍取各自的 NVLink 规格。
- 这表示 4090 的 TP/PP 实例内通信按 PCIe 带宽（而不是 NVLink）计；默认填入后用户仍可手动覆盖。


## 新增 Qwen4-35B-A3B（v2.01.50）

- 模型 `Qwen/Qwen4-35B-A3B`（HF config commit `c93e56b88723044caa5fb44d752795e41f7a0cc8`，模型卡与 config.json 2026-12 拉取）：
  - 总参数 **56.823261843B**（1466 个张量：1463 BF16 + 3 I64；safetensors `metadata.total_size=113,646,523,896 B`）；主语言模型 35.04B；模型卡口径 35B+3B activated + 20B n-gram embedding + 2B MTP。
  - 逐 token 激活 **3.831985315B**：8/256 路由专家 + 1 共享专家 + 全部注意力/GDN 投影、PLE 投影与超连接，含 token embedding 与 lm_head；`activePrefill=2.814866595B`（扣除 embedding 与 lm_head），与现有 Qwen 模型口径一致；视觉塔、MTP、n-gram 表不计入文本激活。
  - 结构：40 层（10 ×（3×(Gated DeltaNet→MoE) → 1×(Qwen Sparse Attention→MoE)））；hidden 2048；token embedding 248320（padded）；MoE 256 experts / top-8 routed + 1 shared、expert intermediate 512；GDN 32 value heads / 16 QK heads / dim 128；QSA 16 Q heads / 2 KV heads / dim 256、RoPE 64；indexer MQA 4 Q heads + 1 shared K head、dim 128、预算 512 blocks/2048 tokens、压缩比 4；Gated Residual 4 branches/bottleneck 256；MTP 1 层（KV 不算）；PLE n-gram embedding 在 layer 2。
  - 默认权重 BF16（`defaultWq:"bf16"`）；`attnParams=1,297,298,560`（30 层 GDN 1.0116B + 10 层 QSA/indexer 0.2857B）；`expertParams=32.21225472B`（只含 routed experts，shared experts 留在其他权重）。
  - **n-gram/PLE 表与普通参数分开**（v2.01.52 修正）：HF 张量 113,646,523,896 B 中含 ngram 表 40,960,917,504 B（20.48B 参数，BF16）；按 SGLang CUDA BF16 默认 `--ple-offload-embedding` 卸载到主机内存，GPU 常驻权重 36.34B / 72,685,606,392 B；`active` 3.832B 不含该表（每 token 只稀疏查 16 个 head × 128 维）。
  - 每 token KV/indexer：BF16 20480+640=**21120 B/token**；FP8 KV 10240+640=**10880 B/token**（indexer 固定 BF16）。
  - 固定状态（单 checkpoint，同 kvcache.ai 逻辑口径）：GDN conv 1,474,560×2B + recurrent 15,728,640×4B = 64,389,120 B；另含 **QSA pending 10,336 B**（10 层 × 4 槽 × 1 key head × 128 dim × 2B + 4×3×8B MRoPE 位置）与 **PLE continuation 147,472 B**（PLE conv state 73,728×2B + (ngram−1)=2×8B），合计 **64,546,928 B/checkpoint**；运行时按 5/4 个 mamba 槽计容量与读写带宽（5 槽 = 322,734,640 B/请求）。
  - 与 kvcache.ai Qwen4 模型交叉验证（tokens=1024、sequences=1）：默认 21,120 B/token / 21,626,880 B；FP8 KV 10,880 B/token / 11,141,120 B；state on 86,173,808 B = 21,626,880 + 64,546,928。
  - 并行：`MODEL_PARALLEL.qwen4 = {ppSupported:true, attnDp:"any"}`；attention/linear heads=16/32，TP 上限 16（32 不可整除 16 被拒绝），PP 允许不等层。
  - 已知边界：QSA pending 与 PLE continuation 是每 checkpoint 的固定尾状态，本工具按 kvcache.ai 的 checkpoint 口径计入 `fixedStateBytesOf`，并随 mamba 槽数乘到运行态；这两项的逐字节读写带宽仍按同一状态读写路径合并计费，未单独拆项。


## 请求吞吐率单位统一为 reqs/min（RPM）（v2.01.51）

- 计算器所有请求速率指标显示单位由 `req/s` / `reqs/s` 统一改为 **`reqs/min`（RPM）**，显示数值 = 内部每秒服务率 × 60；内部计算（排队/TTFT、Little's law 并发、按秒带宽、SSD 日写入等）仍保持 req/s，不改变任何计算结果与推荐形态。
- 覆盖范围：请求吞吐率 KPI 主卡（PD 与不分离）、理论能力三视角卡片与顶部 pills（全部重算地板 / 全命中天花板 / D-only）、未达吞吐上限告警（当前/理论/缺口）、P/D 推荐卡供给与可服务速率、告警限制因素说明、HBM“按到达速率可覆盖”的到达率、分层叠加收益表“请求吞吐率”主行、现实工作集模型“R85”行、G3.5 按带宽台数说明中的目标请求率、G3.5 经济推荐说明中的吞吐值与提升量。
- 新增 `rpm(v, d)` 显示 helper（`fmt(v×60, d)`），测试 harness 同步导出；`R85×参考时间` 的页面说明同步改为 `R85(reqs/min) × 参考时间分钟数`，与显示单位一致。
- 评估/推荐逻辑未变：`r.pd.best.rate`、`clusterReqRate()`、`R85`、`reqPerSec` 等内部值仍是 req/s；同一配置换算前后的显示值严格相差 60 倍。


## Qwen4 n-gram/PLE 表与普通权重的 GPU 显存区分（v2.01.52）

问题核验：Qwen4 的 20.48B PLE n-gram 表是稀疏查表层，与普通稠密权重不同；v2.01.50 只把它从 `active` 激活参数中排除，`weightBytes` 仍把整张表算进 GPU 权重，导致 BF16 下 GPU 权重被高估 40.96GB。

- HF safetensors 实测：1466 个张量 / 56,823,261,843 参数 / 113,646,523,896 B；其中 128 个 `ngram_embedding.shard_*.weight` 合计 20,480,458,752 参数（BF16 40,960,917,504 B = 38.15 GiB）。GPU 常驻（HF 张量 − ngram 表）= 36,342,803,091 参数 / 72,685,606,392 B（67.69 GiB）。
- 依据：SGLang `arg_groups/model_overrides/qwen4_exp.py`：`ple_offload_embedding` 未显式指定时，CUDA + `model_config.dtype == bfloat16` 自动为 true；`fields/exec_.py` 帮助文本写明 “Enabled by default for BF16 Qwen4-Exp on CUDA; use --no-ple-offload-embedding to disable.”，主机表由 `Qwen4ExpPinnedHostEmbedding` 从 CPU pinned memory（或 file 后端）稀疏 gather。SGLang 官方 Qwen4-35B-A3B cookbook 也标注 BF16 checkpoint 约 106 GiB 含约 38 GiB PLE 表、VRAM 占用取决于 PLE 放置位置，GPU 主干（不含 PLE）= 72.69GB。模型卡 “without extra compute or accelerator memory overhead” 与 active 不含该表一致。
- 修正后的口径：
  - `MODELS.qwen4` 新增 `ngramParams=20.480458752`、`ngramBytes=40960917504`、`ngramHost=true`；`total` 与 `weightBytes` 保持 HF checkpoint 口径不变。
  - `computeCore` 的 `wBytes` 改为 GPU 常驻权重：BF16 默认 = `weightBytes − ngramBytes` = 72,685,606,392 B；非默认权重精度按 `(total − ngramParams) × B/参数` 均匀近似；同时输出 `ngramHostBytes`（BF16 40,960,917,504 B；非默认精度按 `ngramParams × B/参数` 近似）。
  - `shapeCandidates` 反推每参数字节的 `wb` 改为按 GPU 参数口径（`gpuWeightParamsOf(m)`）计算，避免把 ngram 表摊薄后低估 DPA 的 attention 权重复制；新增回归：TP8 full-DP（dpDeg=8）在 8×12GB·memUtil91% 的预算下被正确排除，非 DPA TP8 保留。
  - `active` 仍为 3.831985315B（不含 ngram 表），`activePrefill=2.814866595B`，每 token 激活权重与 decode roofline 不因 ngram 表变化；每 token 的 ngram 查表（16 head × 128 维 × BF16 ≈ 4 KB/token 主机读）未单独计入带宽/延迟模型（相对 7.66GB/token 的激活权重读取可忽略，SGLang 异步预取掩盖 PCIe 延迟）。
  - UI：“模型权重总量（GPU 驻留）”显示扣除后的 GPU 权重，并新增“n-gram / PLE 表（主机内存）”行显示 40.96GB；每 token 激活权重标注不含 ngram 表；模型提示显示 GPU 常驻权重 36.34B / 主机 ngram 表 20.48B。
- 使用前提：本工具按 SGLang CUDA BF16 默认（`--ple-offload-embedding`）假设 ngram 表在主机内存、不计 GPU 显存；若加 `--no-ple-offload-embedding`（或 NPU 等平台行为不同），需把该表加回 GPU 权重。工具未建模主机 RAM 容量约束；SGLang 文档提示 BF16 约需 38GiB 以上主机内存。


## 新增 storage-only KV 存储配比计算器（v1.14，主页面 v2.01.53）

- 新页面：`storage.html`（发布副本 `kvcalc-storage.html`），独立于计算容量主页面；主页面页头加入“存储配比 ↗”入口。它**只计算 KV 存储容量与读写带宽，不包含 GPU、GPU 互联、RDMA 网络、TP/PP/PD、TTFT/decode SLA**；原由计算模型推导的请求速率（RPM）改为用户输入。
- 输入：
  - 模型：模型选择、KV 量化精度（只提供模型实际支持的格式：Qwen4-35B-A3B 为 BF16/FP8；DeepSeek-V4.1-Flash-1017 固定 FP4；Kimi-K3.1-Pro 为 FP8/INT8 与 FP8 SGLang packed；其余模型为 BF16/FP8/FP4）；单 token KV 由 `kvProfile` 给出（KV + indexer）；indexer 精度为模型固定值（Qwen4 QSA indexer 固定 BF16、Kimi indexer 固定 FP8 等），不从 KV 精度下拉单独选择。权重量化精度不影响本页计算，已移除该输入项。
  - 负载：负载场景（默认“自定义（手动填长度）”；预设场景会自动填入长度并显示红字提示“场景参数为业界数据搜集，仅供参考。”及来源链接）、历史前缀 tok（默认空、必填、标红色 *）、每请求新增前缀 tok（默认空、必填、标红色 *）、输出长度 tok（默认空、必填、标红色 *）、历史前缀占比（只读）、新会话比例 %（默认 5%、必填、标红色 *）；请求速率（RPM）（默认空、必填、标红色 *；单位可选每分钟/每小时，默认每分钟；选择每小时时标签显示为请求速率（RPH）；数字输入框已加宽以容纳 5 位数，单位下拉框收窄）。
  - KV 存储：期望保留时长（默认空、必填、标红色 *；单位可选分钟/小时/天，默认小时）；总带宽需求不再手填，由本页读、写带宽自动汇总（读 + 写）；“包含 G2.5 CXL 设备”开关（默认不勾选；未勾选时持久化KV存储承担全部需求）、G2.5 热数据容量占比 %（默认 20%，持久化KV存储承担剩余比例）、单台 CXL 设备容量 TB（默认 6）、单台 CXL 设备带宽 GB/s（默认 1,536）；持久化KV存储单设备容量 TB / 单设备带宽 GB/s（直接使用输入值，不再打 8 折）/ DWPD / 目标写入寿命年。已移除 HBM（G1）前缀缓存、G2 主机内存层、计算节点台数、总带宽需求输入、忙时/闲时时段输入、设备台数手填和节点存储链路输入。
  - 输入变化后右侧结果自动实时重算并刷新（无需按钮；保留输出区滚动位置）；输出栏标题仍为“推荐配比”。
- 计算口径（页面“口径与假设”同文）：
  - 新会话比例 p：有效历史 tokens = histLen×(1−p)；新增前缀 tokens = newLen + histLen×p；新增 KV =（新增前缀 + 输出长度）× 单 token KV；历史 KV = 有效历史 × 单 token KV。
  - 每小时/每日/每周 KV 容量与读写量 = 请求速率（换算为每小时）× 每请求对应 KV × 时间换算（1h/24h/168h）；写带宽 = 每小时写入量÷3600，读带宽 = 每小时读入量÷3600，总带宽需求 = 读 + 写。
  - 所需历史 KV 容量 = 请求速率（换算为每小时）× 期望保留时长 × 每请求有效历史 KV；容量与带宽需求按 G2.5 热数据容量占比同比例分摊到 G2.5/持久化KV存储（组合配比）。
  - 推荐配比：G2.5 改为独立 CXL 设备，不再依赖计算节点台数：G2.5 CXL 台数 = max(⌈G2.5 容量需求/单台 CXL 容量⌉, ⌈G2.5 带宽需求/单台 CXL 带宽⌉)。持久化KV存储设备独立于计算节点：持久化KV存储台数 = max(⌈持久化KV存储容量需求/单设备容量⌉, ⌈持久化KV存储带宽需求/单设备带宽⌉, 写入寿命约束台数)。写入寿命约束按 DWPD × 5 年额定 TBW 与目标寿命折算；预计寿命 = 推荐台数×单台容量×DWPD×5 / 持久化KV存储日写入量。
  - G2.5 CXL 默认单台容量 6 TB；默认单台带宽 1,536 GB/s = 12 × PCIe 6.0 x16 单向 128 GB/s（PCIe 6.0 x16 为 64 GT/s、双向 256 GB/s；协议理论值，未扣 Flit/FEC 开销，可在输入中修改）。关闭“包含 G2.5 CXL 设备”后，G2.5 容量占比按 0% 计，G2.5 台数为 0，全部容量与带宽需求由持久化KV存储承担；输出中隐藏 G2.5 推荐卡与明细。
  - 历史 KV 按 100% 命中计（容量按期望保留时长配置）；未建模副本/冗余、安全余量、功耗和成本；不包含 GPU 计算能力与 SLA 推荐。
- 输出：单 token KV、每请求历史/新增 KV、每小时/每日/每周历史/新增 KV、读写量、读/写带宽、所需历史 KV 容量、G2.5 CXL 设备推荐台数、持久化KV存储推荐台数、容量/带宽/寿命约束分解、预计写入寿命和口径说明。
- 视觉（v1.02 起）：storage-only 输出区使用独立于主计算器 v2 的视觉系统——顶部汇总为深梅紫仪表盘（“业务产出”4 格 + “存储相关指标”5 格，两段用细线分隔，不用白底小卡）；推荐配比为 G2.5 青绿 / 持久化KV存储琥珀双色卡片（顶部色条 + 徽标 + 事实格 + 主值）；明细与口径使用浅青账本面板（`01 · SIZING`、`02 · KV LEDGER`、`03 · BANDWIDTH`、`04 · NOTES` 编号章），表格改为虚线分隔 + 隔行浅底 + 关键行高亮；页面主色为青绿。窄屏下页头自动换行，输入标签允许换行不再截断。v1.03 增加“包含 G2.5 CXL 设备”开关状态，关闭时 持久化KV存储推荐卡占满整行。
- 交互（v1.04）：移除底部“推荐配比”按钮和“参数已修改需重新点击”提示；任何输入变化（模型、精度、场景、文本/数字输入、下拉、G2.5 开关）都会即时重新计算并更新右侧输出，且保留输出区滚动位置。
- 显示（v1.05）：输入标签缩短为“历史 KV 命中时间间隔”；单台设备容量等容量显示按 GB/TB/PB 自动切换（<1 TB 用 GB，≥1 TB 用 TB，≥1000 TB 用 PB），不再出现 `k GB` 等前缀与单位混用。
- 主题与默认（v1.06）：汇总区改用取自 Lenovo NetApp logo 中间紫色方块 `#762d58` 的深梅紫渐变，配浅梅紫标签/单位和高对比度文字；KPI 数值与单位允许换行，避免截断。负载场景默认“自定义”，三个关联长度项默认空、必填并标红色 *；选择预设场景时显示红字提示“场景参数为业界数据搜集，仅供参考。”及来源（arXiv:2612.11778v1、arXiv:2608.00101v1、Qwen-Bailian 匿名 KVCache trace）。
- 顶部汇总与输入精简（v1.07）：移除权重量化精度输入；移除 “STORAGE ONLY” 字样；顶部深色卡片拆成“业务产出”（单 token KV 大小、每请求 KV 大小、每小时 KV 容量、每小时新增 KV 容量）和“存储相关指标”（读带宽、写带宽、每小时读写量、每日读写量、SSD 预期寿命）两段；场景红字提示不再包含“其余场景为初始估计”。
- 必填与带宽自动计算（v1.08）：“完成请求条数”替代“请求完成速率 平均”，默认空、必填、红色 *；输入数字框加宽可填 5 位数，单位下拉框由 112px 收窄到 88px（完成请求条数所在列加宽）。“历史 KV 命中时间间隔”改为“期望保留时长”，默认空、必填、红色 *。移除“总带宽需求”输入，改为自动计算读带宽 + 写带宽，并据此分摊到 G2.5/持久化KV存储。“包含 G2.5 CXL 设备”默认不勾选，G2.5 字段初始禁用；勾选后才参与分摊和推荐。
- 新会话比例必填（v1.09）：新会话比例 % 增加红色 *、required 标记与空值校验；默认值保留 5%。
- 存储指标与带宽口径（v1.10）：顶部“存储相关指标”改为 读带宽、写带宽、每小时写入、每小时读出、SSD预测寿命；“每小时 KV 容量”改为“每小时 KV 总容量”（历史读入 + 新增写入）。SSD 寿命超过 5 年时只显示 5 年（底层 `projectedLifeYr` 仍按公式计算）。持久化KV存储单设备带宽不再 ×80%，直接使用输入值参与带宽约束和台数推荐；如需打折由用户填写折后带宽。未勾选 G2.5 时不再弹出黄色提示条。
- 命名（v1.10）：原“G3.5 持久化存储”在输入区、推荐卡、明细表、提示与口径中统一改称“持久化KV存储”，界面不再特别提 G3.5。
- 与 kvcache.ai 核对（v1.11，2026-12-31）：在关闭线性注意力状态、draft、SWA、SConv、allocator/page padding 后，7 个模型 × 16 个受支持 KV 精度组合的逐 token KV+indexer 与 kvcache.ai 完全一致；128/1024/8192 tokens × 1/8 sequences 的数值也按线性缩放一致（96 个比对点中的 16 个独立字节值）。原不一致来自本页多开放了模型不支持的 KV 精度（Qwen4 FP4、DeepSeek BF16/FP8、Kimi BF16/FP4），以及 Kimi 的 packed FP8 与普通 FP8 同名；v1.11 已按模型收敛 KV 精度选项、为 Kimi 区分 SGLang packed 与普通 FP8，并在计算入口拒绝不支持的组合。GLM-5.3 / GLM-5.3-Flash 保留 FP8 默认（原生 checkpoint / 部署默认；kvcache.ai 页面默认 BF16，同精度下数值一致）。
- 口径边界：本页不计线性注意力状态 checkpoint（含 QSA pending / PLE continuation）、draft/MTP、SWA、SConv、allocator/page padding；kvcache.ai 对混合模型默认包含线性状态，因此对比时须关闭相应状态选项。线性状态是否计入容量，待确认 serving 是否将状态与 KV 一起持久化后再评估；本版不增加状态计算。
- 卡片布局（v1.12）：持久化KV存储推荐卡的事实格顺序调整为“容量需求、带宽需求、单设备配置、容量约束、带宽约束、写入寿命约束”；单卡全宽（未启用 G2.5）时，单设备配置位于上排，三项约束集中在下一排，且容量约束在带宽约束之前。
- 输入名称与单位（v1.13）：“完成请求条数”改为“请求速率（RPM）”，单位默认改为“每分钟”；切换为“每小时”时标签相应显示“请求速率（RPH）”。
- 缺参提示（v1.14）：初始输出区的错误标题由“参数需要调整”改为“请填入必要参数”。
- 测试：`node --test tests/storage.test.js`（16 项：默认数值、容量单位、单位换算、新会话、期望保留时长、容量/带宽分摊、CXL 容量/带宽约束与持久化KV存储寿命约束、包含/不包含 G2.5 开关、输入校验、输出渲染、动态更新、负载默认/必填/场景提示、输入项清理/无按钮/标签、KV 精度按模型限制与 Kimi packed/plain 区分、与主页面 `kvProfile` 一致性）。
- 部署：`kvcalc-storage.html` 发布到 GitHub Pages 根、NAS `/usr/share/nginx/html/`、chenp/big.chenp `/var/www/kvcalc-v2/`、www `/var/www/html/`；主页面新增入口并重新发布。
- URL：<https://fred-chen.github.io/kvcalc-v2/kvcalc-storage.html> · <http://nas.chenp.net/kvcalc-storage.html> · <https://chenp.net/kv-calc-v2/kvcalc-storage.html> · <https://big.chenp.net/kv-calc-v2/kvcalc-storage.html> · <https://www.chenp.net/kvcalc-storage.html>
