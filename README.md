# kvcalc-v2

大模型推理容量计算器 **v2** · 纯计算节点版（**只算 HBM**）。

单文件 `index.html`，零依赖、纯前端，双击即可用；同一份文件发布到 GitHub Pages 与 NAS。

## 这一版算什么

只回答一个问题：**给定这批 GPU 和这个模型，每张卡能装多少 KV、单实例能跑多快、集群总吞吐多少。**

- 权重与 KV 全部落在 **HBM**，显存预算 = 显存 × 利用率。
- KV 命中视为「就在 HBM 前缀缓存里复用」，**不产生搬运耗时**，所以不设「KV 恢复带宽」这条腿。
- 命中率能否兑现，取决于 HBM 里还剩多少空间做前缀缓存 —— 见「HBM 内的 KV 布局」卡片。

**不包含**（下一版接入）：L2 host 缓存、RDMA 内存池、offload 存储的容量/带宽/命中率与配比推荐。
本版刻意不做分层，是为了先把纯计算口径做扎实。

## 输入

1. **计算节点**：GPU 型号、单节点 GPU 数、节点总数、每 NV 域节点数（域内 ≈ NVLink）、RDMA 点到点带宽、域内互联带宽、显存利用率。
2. **模型**：模型、权重精度、KV 精度、单实例在途请求数、上下文平均长度、PD 分离开关、TP/PP 覆盖（0 = 自动推荐）。
3. **负载**：场景、输入/输出长度、TTFT 目标、decode 目标、KV 保留窗口、场景命中率、忙闲时段与负荷。

## 输出

- 推荐部署方案：TP / PP 组合、每实例 GPU 数、实例数（不分离）；P/D 各自选型与 P:D 配比（PD 分离）。
- 集群总吞吐（prefill / decode 分开）、单 token KV、单请求 KV。
- TTFT（命中 / 冷启动 / 批量最坏）、decode 单流与聚合。
- 忙时 / 闲时 / 日均加权产能。
- HBM 内 KV 布局：权重 / 在途 KV / 剩余可做前缀缓存的空间。
- SLA 判定：TTFT 或 decode 不达标时**红字告警**，但方案不筛除（软约束）。

## 推荐算法

唯一标准是**总吞吐最大**：

- 枚举所有可行 `(TP, PP)`，约束是 `TP ≤ 一个 NV 域内的 GPU 数` 且 `权重 + KV` 装得下；
- TP 只在同一 NV 域内跨节点（域内 ≈ NVLink），跨域一律 PP；
- 对每个组合算单实例吞吐，按「每 GPU 吞吐」择优；
- PD 分离时 P、D 各持有**完整权重**（显存双份，这是真实代价），再按两条腿等速求 P:D 配比。

## 计算口径

```
每 token KV     = (注意力元素数 + indexer 元素数) × KV 精度字节
单请求 KV       = 上下文 × 每 token KV + 线性注意力固定状态
每卡显存需求    = (权重 + KV) ÷ (TP × PP)

prefill 吞吐    = η_prefill × TP × PP × 单卡算力 ÷ 每 token FLOPs × TP 效率 × PP 流水填充率
每 token FLOPs  = 2 × 激活参数 + 2 × 注意力层 × heads × attnDim × 有效上下文

decode 每步     = max(显存腿, 算力腿) ÷ TP 效率 + 每级逐层 all-reduce 延迟
显存腿          = (激活权重 + 在途 × 有效上下文 × 每 token KV) ÷ (TP × PP) ÷ 单卡带宽
算力腿          = 在途 × 每 token FLOPs ÷ (TP × PP × 单卡算力)
decode 单流     = 1 ÷ 每步耗时 × η_decode × MoE 稀疏效率 × KV 压力衰减
```

- **DSA 稀疏注意力**（GLM / Kimi / DeepSeek）：只和最近 top-k（2048 / 512）个 token 做注意力，KV 读取与注意力 FLOPs 都按 top-k 收窄。
- **PP 流水填充率** = `min(1, 在途 / PP)`：微批数量不足 PP 级数时部分级空转。
- **PD 分离**：KV 从 P 经 RDMA 搬到 D 的耗时计入 TTFT，并带跨节点协同吞吐折损。

## 实测校准（ai4090 · 2026-12）

标定机：Qwen3.8-27B-INT4、TP=2（2×RTX4090，48GB，BF16 330 TFLOPS，2016 GB/s）。

| 指标 | 模型 | 实测 | 偏差 |
|---|---|---|---|
| 每 token KV | 32 KiB | 34.4 KiB | −7% |
| 冷启动 TTFT（56,000 tok） | 12.04 s | 12.11 s | −0.6% |
| decode 单流 c1 | 85.9 tok/s | 86.5 tok/s | −1% |
| decode 单流 c4 | 61.2 tok/s | 50.1 tok/s | +22% |
| decode 单流 c8 | 42.5 tok/s | 41.6 tok/s | +2% |
| decode 单流 c12 | 31.2 tok/s | 38.3 tok/s | −19% |

低并发（c2）实测偏低是波形效应（所有请求同时到达、KV 命中率逐波衰减），模型给的是稳态值，偏差可到 +47%。
c8 的吻合最能说明「KV 挤占 HBM → decode 效率衰减」这个机制是对的。

复现方式：GPU 选「RTX 4090 24GB（标定用）」、模型选「Qwen3.8-27B（标定用）」，单节点 2 卡、在途 1、INT4 权重、命中率 0，TP 覆盖填 2。

`η_decode` 与 MoE 稀疏效率的幂律指数（`sp^0.8`）是按上表反推的，同时复现了 DeepSeek-V3 级别的公开 decode 水位。

## 数据来源

- 总/激活参数：HuggingFace 权重实测（safetensors 字节数）与模型卡。
- KV 结构：各模型 `config.json`（MLA 取 `kv_lora_rank + qk_rope_head_dim`；GQA 取 `2 × kv_heads × head_dim`；线性注意力按每请求固定状态计入）。
- GPU 算力：厂商公开**稠密**值（稀疏值 ÷2）。
- 海光 S2000 为未发布参考值：FP4 2.66 PF / FP8 1.33 PF / BF16 0.665 PF / 144 GB / 3.4 TB/s。

## 已知边界

- KV 按「上下文平均长度 × 在途请求数」全量驻留，实际引擎用 `--max-total-tokens` 截断，所以真实可容纳的在途请求通常更多（页面给出建议值）。
- decode 单流是 roofline × 效率的估计，高度稀疏 MoE 的真实值波动较大（±2×）。
- 只算 HBM；不含 CPU/网络/存储侧的排队与背压。

## 发布

- GitHub Pages：<https://fred-chen.github.io/kvcalc-v2/>
- NAS：`/usr/share/nginx/html/kvcalc-v2.html`
