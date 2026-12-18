# kvcalc-v2

大模型推理容量计算器 **v2.2** · 计算节点 + HBM + 可选 KV 分层存储 + 并发效率曲线。

单文件 `index.html`，零依赖、纯前端，双击即可用；同一份文件发布到 GitHub Pages 与 NAS。

## 这一版算什么

给定 GPU、模型、精度、负载与 SLA，回答：

- 推荐哪种并行形态（TP / PP / DP attention / EP），每实例多少 GPU、多少实例；
- **SLA 达标下最多能支持多少并发请求**（在 HBM 槽位内求解，批内排队与下层读回计入 TTFT）；
- 每请求 TTFT / decode 延迟、集群 prefill / decode 吞吐；
- 权重与 KV 在 HBM 中占多少、还能缓存多少前缀；
- 可选 KV 分层（G2 host / G2.5 RDMA 内存池 / G3.5|G4 全闪）的容量、读回延迟与寿命；PD 模式下 P 使用 HBM 前缀与下层读回，D 输出写入共享层。

输出区默认折叠明细，只展开结论与关键数字；顶部「展开全部明细」可一次展开。

## 输入

1. **计算节点**：GPU 型号（只影响算力与显存，不推断互联带宽）、单节点 GPU 数、节点总数、超节点域内节点数、RDMA 每节点带宽、域内互联带宽、显存利用率。
2. **模型**：模型、权重精度、KV 精度、部署形态（自动 / 不分离 / PD 分离）、TP/PP 覆盖（0 = 自动）。
3. **负载**：场景、历史前缀 / 每轮新增 / 输出长度、TTFT 目标、decode 目标、忙闲时段。另有 **固定并发观察** 数值框，默认留空关闭；填入后表示「每实例并发 B」，用于查看当前推荐形态在该 B 下的 TTFT / decode。
4. **KV 存储（可选）**：G2 host（每节点 GB，总量 = 每节点 × 节点数）、G2.5 RDMA（每节点 GB，总量 = 每节点 × 节点数）、全闪单设备容量/带宽/台数、每计算节点存储带宽、DWPD、期待寿命。打开开关后自动展开「KV 分层缓存」，折叠标题直接显示有效命中与 SSD 寿命。

## 输出

- SLA 口径（P95 / P99 / P75 / P50 / 平均）与判定；
- 推荐配置卡片：自动模式会先显示「不分离 / PD」的并发比较与选择理由；PD 时 P/D 两卡（节点数、实例 × 节点、形态、prefill/decode 供给、吞吐），一体化时一张卡；「吞」=输入（含命中缓存），「吐」=输出；
- 推荐部署指标：实例数、GPU 占用、并发用户数、计算吞吐、prefill（新算）、decode、单 token KV；
- 每请求时间：TTFT / TPOT / 总时长，当前口径与 SLA 目标；
- 折叠明细：容量与产能、忙闲时段、已部署实例 HBM 布局、模式对比、KV 分层（PD 下含纯 HBM 与含下层命中收益对比）、口径与实测校准。

## 推荐算法

**SLA 达标下，并发请求数最大**。若 TTFT 单流下界已高于目标、任何形态都不可能达标，仍按 HBM 可容纳的最大并发推荐容量形态，并如实标红 SLA；若只是 decode 目标达不到，则按 SLA 裕度选「最不坏」的形态。

**固定并发观察**（输入框留空=关闭）分两阶段：

1. 先完全按未填写并发数的同一份输入求解默认推荐（形态、实例数、GPU 占用、KV/SLA 口径都不变）；
2. 再锁定该推荐形态（TP / PP / DPA / EP）与实例数，只把观察点改为输入的每实例并发 B，输出该 B 的 TTFT、单流 decode、聚合 decode 与吞吐，并按 B 做 HBM 槽位校验。B 超过槽位、或当前推荐为 PD 分离时明确报错，不会悄悄夹到别的形态或换配置。

集群同时在途并发显示为 `B × 实例数`；TTFT / 每流 decode 是每实例口径。默认求解释放的所有候选 B（普通枚举、SLA 二分、PD 的 P/D 两侧）都使用同一套并发效率曲线。

- **部署形态自动比较**：同时求解「不分离」和「PD 分离」；先判断两种形态是否满足 TTFT / decode SLA，再在达标形态中取并发更大者；都不达标时按 SLA 裕度选择。也可以手动固定形态。
- 枚举 `(TP, PP)`；PP 必须整除层数；TP attention 要求 `qheads % TP == 0`；DPA 不做 attention TP 切分，但要满足 MoE / MLA 条件；EP 取不超过 `min(TP,64)` 且整除专家数的最大 2 的幂。
- 权重占用按真实复制关系计：DPA attention 在 TP 个 rank 上复制；EP < TP 时专家权重在 TP/EP 个组间复制。
- TP 组限制在一个超节点域内；PP 可跨域；PP 候选按模型层数的约数生成（如 78 层的 13/26/39）。
- **HBM 在途 KV 是硬上限**：批大小 `b` 不超过 HBM 槽位（扣除权重与运行时开销后的槽位），在槽位内二分求解满足 SLA 的最大批；不假设「溢出后逐 token 读回还能维持并发」。剩余槽位才做前缀缓存。
- TTFT 计入单流下界、批内排队与下层读回，按所选 SLA 口径（均值 / P50 / P75 / P95 / P99）给出平均与 P95 值。单条请求 TTFT `= max(自身未命中 token ÷ 单流吞吐, 整组未命中与新增 token ÷ aggregate 吞吐) + 交接 + 下层读回`，并发只能填充空闲算力，不能低于单流下界。
- PD 分离：P/D 各自持有完整权重；P 池按 TTFT 约束求最大批，D 池按 HBM 槽位与 decode 单流约束求最大批；再用 Little's law `并发 = 到达率 × (TTFT + outLen / decodePerStream)` 枚举 `nP/nD`，取并发最大的组合。
- **混合形态补满 GPU**：选定 P/D 主形态后，用剩余 GPU 补入更小的 P 或 D 实例，也允许替换一个主实例；补入实例必须自身满足 SLA，最终并发放进 P/D 供给侧重新计算。一体化形态按整实例复制，剩余卡不足以再放一个实例时保持空闲并说明原因。
- **PD 模式下也启用 KV 分层**：P 缓存只按 P 实例数创建 G2 私有容量与读者；D 输出在 KV 开启时写入 G2.5|G4 共享层，P 才能复用。混合补入的实例参与吞吐、并发与 HBM 布局；P 有效命中按主 P 形态估算，补入 P 实例各自的独立缓存收益未单独拆分。

## 计算口径

```
每 token KV     = (注意力元素数 + indexer 元素数) × KV 精度字节
单请求 KV       = 上下文 × 每 token KV + 线性注意力固定状态
每卡显存需求    = (实例权重占用 + 常驻 KV) ÷ 实例 GPU 数

prefill 每 token FLOPs = 2 × prefill 激活参数 + 2 × 注意力层 × qheads × attnDim × 有效 prefill 上下文
prefill 聚合吞吐 = min(η_prefill(B) × TP × PP × 单卡算力 ÷ 每 token FLOPs × PP 流水填充率/均衡 × PD 折损,
                      B × 单流吞吐)
prefill 单流下界 = η_prefill(1) × TP × PP × 单卡算力 ÷ 每 token FLOPs × (1/PP) × PP 均衡 × PD 折损

decode 每步    = max(显存腿, 算力腿) + 逐层通信 + MoE all-to-all
显存腿         = (激活权重 + 单 microbatch KV 读取) ÷ (TP × PP) ÷ 单卡带宽
算力腿         = 批大小 × 每 token decode FLOPs ÷ (TP × PP × 单卡算力)
decode 单流    = 1 ÷ (每级步长 × PP + 交接) × η_decode × PP 均衡 × PD 折损 × decodeConcurrencyFactor(B)（仅 MoE；稠密=1）
```

- **prefill 并发 MFU**：单流 MoE `η₁ = 0.0561`；多流平台 `η∞ = 0.45`。`η_prefill(B)` 从 η₁ 随 B 线性填充到 η∞，在 `B ≈ η∞/η₁ ≈ 8.02` 处触顶；B=2 恰为 2η₁、B=4 为 4η₁、B=8≈η∞，B≥16 不再上升。稠密模型单流已为 η₁=η∞=0.85，不随 B 上升。aggregate 吞吐另用 `min(填充后算力, B×单流吞吐)` 封顶，单条 TTFT 取下界与批量完成时间的 max，因此不会把 aggregate MFU 当成单请求加速。
- **decode 并发争用（MoE 模型）**：除逐层 roofline 中的 batch 权重/KV 读取、TP all-reduce 与 MoE all-to-all 项外，再乘一个相对 B=1 的附加争用因子：B=1/2/4/8/16 → `1 / 0.888 / 0.623 / 0.553 / 0.470`，中间在 log2(B) 上线性插值，>16 按每次翻倍 −0.20 外推。这条附加因子来自 LocalMaxxing 的 GLM-5.3 MoE 实测：该 benchmark 总吞吐随并发上升但次线性、每流 decode 随并发下降。稠密模型不套用这条 MoE 争用因子（因子=1），仍由原有逐层 roofline 的 batch/KV/通信项体现并发影响；Qwen3.8-27B 的稠密标定见下。该因子只改变 decode 每流速度与聚合能力，不改变 prefill 单流下界。
- **prefill 注意力按因果平均上下文计**：命中率为 h 时平均看 `inLen × (1+h)/2`；冷启动（完全未命中）看 `inLen/2`；DSA 仍按 top-k。批内 P99 请求按完全未命中单算。
- **P99 / P95 decode 干扰**：其他请求的 prefill 会插入当前请求 decode，停顿比例按 `rho × (1 − overlap) × (B−1)/B` 计；B=1 时不把自身 prefill 算作 decode 停顿。
- **PP 流水填充率** = `B/(B+PP−1)`；PP 必须整除层数，层数不均按最重 stage 扣效率。
- **KV 前缀命中**：输入框「历史前缀占比」= `histLen / (histLen + newLen)`，只表示请求里已有多少历史 token；有效命中 = 历史前缀占比 × 数据仍在比例。每层保留窗口 = 层容量 ÷ 写入速率，再按场景的 7 档复用间隔表（1/5/15/60/360/1440 分钟及 >24 小时）的 CDF 得到数据仍在比例；表是条件分布假设，不是行业标准，可在 `REUSE_BUCKETS` 中替换。
- **KV 分层**：G2 host 按每节点容量 × 节点数，实例私有；G2.5 RDMA 按每节点容量 × 节点数，集群共享；G4 按单设备容量 × 台数，集群共享。共享层容量不先除以实例数，读带宽按实例公平份额分。
- **KV 读回**：单请求带宽 = `min(并行读者数 × 每读者带宽, 实例可用读带宽份额)`；读者数按 DPA 的 PP 级数或 TP attention 的 `PP × min(TP, kvh)` 计。下层读回时延 ≤ 重算时延则全部读回，> 2 倍则全部重算，中间按比例读回；读回与写入共享同一层带宽。

## 实测校准（ai4090 · 2026-12）

标定机：Qwen3.8-27B-INT4、TP=2（2×RTX4090，每卡 24GB、BF16 165 TF、1008 GB/s）。

| 指标 | 当前模型 | 实测 |
|---|---|---|
| 每 token KV | 全模型 32 KiB（TP2 每 rank 约 16 KiB） | 17.2 KiB/token/rank |
| 冷启动 TTFT（56,000 tok） | 12.08 s | 12.1 s |
| decode 单流 c1 | 89.4 tok/s | 86.5 tok/s |
| decode 单流 c4 | 66.7 tok/s | 50.1 tok/s |
| decode 单流 c8 | 49.8 tok/s | 41.6 tok/s |
| decode 单流 c12 | 39.8 tok/s | 38.3 tok/s |

低并发（c4/c8）偏差较大：实测受同批到达、逐波 KV 命中率衰减影响；模型给的是稳态近似。`η_prefill = 0.85`、`η_decode = 0.75`；decode 并发项在 B>1 时按上节附加争用因子下调。

复现：GPU 选「RTX 4090 24GB（标定用）」、模型选「Qwen3.8-27B（标定用）」，单节点 2 卡、INT4、命中率 0，TP 覆盖填 2。

**prefill 单流锚点**：MoE `η₁ = 0.0561`，由 GLM-5.3 / 8×H200 / TP8 / FP8 权重 / 56K 全重算的实测 TTFT **5.6 s** 反推（计算器在该配置、固定 B=1 时给出 5.60 s）；稠密 `η₁ = 0.85`，decode 单流 `η_decode = 0.75`。多并发把 aggregate MFU 抬高，并不会使单条请求更快。

**并发曲线依据（LocalMaxxing，GLM-5.3 / 8×H200 SXM 141GB / vLLM 0.29.0 / FP8 权重与 KV BF16，2026-12 页面）**：单请求 prefill 约 10–12k tok/s（8K/16K/32K/64K/128K/251K 分别为 11.9k/11.8k/11.3k/10.7k/9.6k/7.9k），与 56K 实测锚点同量级；decode 总吞吐（tok/s，括号内为对应每流）在 16K 上下文：B1 155.1（155.1）、B2 283.0（141.5）、B4 392.7（98.2）、B8 661.6（82.7）；8K 下 B16 为 1056.5（66.0），B32 以后 KV 容量超限。该页面是固定 duration decode、warm TTFT 不含 prefill，且与计算器的 TP attention/DPA、KV 精度、调度器不完全相同；上表附加争用因子已把实测每流降幅与本工具 roofline 的 B 相关降幅分开，只保留物理项之外的争用，不把它当作所有模型与硬件的精确常数。来源：[LocalMaxxing inference benchmarks](https://www.localmaxxing.com/hi/inference-benchmarks/cmvq4jbo506l8ng01l6frbeav)。

## 数据来源

- **逐一核对的 HuggingFace 快照（2026-12-18）**：

| 模型 | HuggingFace 仓库 | HF safetensors 逻辑总参数 | checkpoint 文件大小 | 计算器文本激活 |
|---|---|---:|---:|---:|
| Qwen3.8-2.4T-A95B | [Qwen/Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/tree/4f885e51d6bbfee5866446d56d3f96f336c39723) | 2,446,182,725,504 | 4,892,365,787,113 B | 95.287866752B |
| GLM-5.3 | [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3/tree/ba32f8c19c8738e2c57c71798c601d477a7bf844) | 753,329,940,480 | 755,643,409,571 B | 41.081816832B |
| GLM-5.3-Flash | [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/46a050bec13002ad29ee795c16e61cf4fa3c4a9c) | 321,323,031,390 | 328,345,862,285 B | 17.426254846B |
| DeepSeek-V4.1-Flash-1017 | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e749518) | 763,205,315,794 | 510,304,178,606 B | 16B（prefill 8B，技术报告） |
| Qwen3.8-27B | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) | 27,781,427,952 | 55,563,118,992 B | 26.895998464B |
| Kimi-K3.1-Pro | [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/c51ef0766d2cef8b78c972f97710245f9866c939) | 2,780,110,363,392 | 1,561,352,937,446 B | 97.555813696B |

文本激活由 HF 模型类在 meta device 上的模块参数求和（GLM-5.3-Flash 用 `Glm5NextModel`，Kimi 用 safetensors 头验证 latent-MoE 形状）；`attnParams` 同样按模块求和，避免旧版只数 16 层 GQA / 11 层 MLA 而漏掉 GDN、KDA 与 indexer。
- 总/激活参数：逐一读取 HuggingFace 的 `config.json`、`model.safetensors.index.json`/safetensors 头与权重总量（2026-12-18）。总参数为 HF checkpoint 全部逻辑参数；激活参数按文本主干每 token 实际参与的权重求和，含 embedding + lm_head，再扣除它们得到 prefill 激活参数。视觉塔、MTP/草稿权重不计入文本激活；DSV4.1 的 `active=16B`（prefill 8B）仍采用技术报告口径，HF 总参数含 Engram 与 Draft/MTP。
- 模型表内 `attnParams` 是该模型全部注意力模块权重（含线性注意力 GDN/KDA、DSA indexer），`expertParams` 只含可被 EP 切分的 routed experts；shared experts 留在其他权重中，避免 EP 复制时误把它们当切分项。
- 已核实的关键值：Qwen3.8-2.4T-A95B 总 2.446T / 激活 95.29B；GLM-5.3 总 753.33B（含 MTP，主干 743.38B）/ 激活 41.08B；GLM-5.3-Flash 总 321.32B / 文本激活 17.43B；DeepSeek-V4.1-Flash-1017 总 763.21B / 原生权重 510.30GB / 激活 16B；Qwen3.8-27B 总 27.78B / 文本激活 26.90B；Kimi-K3.1-Pro 总 2.780T / 文本激活 97.56B（模型卡 104B 为含多模态口径）。
- DSV4.1 在 FP8 选项下按原生混合精度计权重字节：expert 为 FP4 打包、Engram 为 FP8，页面显示 510.30GB；其他精度仍按 `total × B/参数` 的均匀量化近似。
- KV 结构：各模型 `config.json`（MLA 取 `kv_lora_rank + qk_rope_head_dim`；GQA 取 `2 × kv_heads × head_dim`；线性注意力按每请求固定状态计入；DSA 按 `index_topk` 收窄注意力窗口）。
- GPU 算力：厂商公开**稠密**值（稀疏值 ÷2）。
- 海光 S2000 为未发布参考值：FP4 2.66 PF / FP8 1.33 PF / BF16 0.665 PF / 144 GB / 3.4 TB/s。

## 已知边界

- 一体化与 PD 的并发都受 HBM 槽位约束；PD 的 D 池排队等待时间未计入 TTFT。混合 P 池的有效命中按主 P 形态估算，未做池级拆分。固定并发观察目前仅支持一体化形态；当前推荐/指定为 PD 时输入并发数会明确报错并提示切回不分离。
- decode 单流是逐层 roofline + 通信的估计，高度稀疏 MoE 的真实值波动较大。
- **并发效率曲线是模型近似**：prefill 的 η₁/η∞ 是 MoE 与稠密两类锚点，decode 附加争用来自单一 GLM-5.3/H200/vLLM 基准族；换模型、换引擎、换 KV 精度、换并行策略或不同调度器会改变真实争用。模型没有建模每个模型的动态路由、专家负载不均、kernel launch、CPU 调度与网络抖动；η 与曲线因子是实测反推/拟合常数，不能当作物理 MFU 上界。它只适用于同量级对照，不可外推为通用性能保证。固定并发输入的是**每实例** B，不是整个集群的总并发用户数。
- KV 命中视为 HBM 直接命中或下层读回；替换策略按「容量 ÷ 写入速率」的保留窗口近似，KV 写入量按未命中历史 + 新增（+ D 输出）计，未做跨请求去重。
- SSD 寿命按 **DWPD × 5 年**额定写入量折算（DWPD 1 = 每天写满盘 1 次、额定 5 年）；实际日写入量超过额定值时按比例缩短。页面的“SSD 目标寿命”只作判定基准，不改变额定写入量。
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
