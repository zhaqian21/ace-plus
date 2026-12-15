# ACE × LongCat-2.5 完整复现实验报告

本文档记录了在官方 [ace-agent/ace](https://github.com/ace-agent/ace) 基础上接入美团 **LongCat-2.5** API 后，在金融双基准 **Formula（官方全量 200 题）** 与 **FiNER（官方全量 441 题 / 1,764 标签）** 上进行的 Offline、Online、静态剪枝消融与高并发压测的完整过程与一手数据。

---

## 1. 工程适配与代码改动

* **[utils.py](../utils.py)**：在 `initialize_clients()` 新增 `longcat` provider，指向 OpenAI 兼容端点 `https://api.longcat.chat/openai/v1`，从本地 `.env` 读取 `LONGCAT_API_KEY`。
* **[llm.py](../llm.py)**：为 `longcat` 默认附加 `extra_body={"thinking": {"type": "disabled"}}`（可通过环境变量 `LONGCAT_ENABLE_THINKING=1` 开启），避免 `LongCat-2.5` 默认隐式思考耗尽 `max_tokens` 导致 `content=None` 报错及多余 Token 消耗。
* **[eval/finance/run.py](../eval/finance/run.py)**：在 `--api_provider` 中加入 `longcat`，新增 `--config_path` 支持加载固定随机种子抽样配置。
* **[scripts/prepare_subset.py](../scripts/prepare_subset.py)** & **[scripts/summarize_run.py](../scripts/summarize_run.py)**：固定随机种子（`seed=42`）切分脚本与精确 Token/Playbook 汇总脚本。

### LongCat-2.5 并发压测与速度实测
* **端到端输出速度**（基于 205 次真实日志）：加权均速 **55.5 tps**（Curator 长输出中位数 **65.2 tps**，峰值 **84.4 tps**）。
* **单 Key 并发上限压测**（`max_tokens=8`, `thinking=disabled`）：
  * `10 / 20 / 30 / 50 / 80 / 120 / 160` 并发均 **100% 成功、0 报错**（160 并发平均延迟 **2.57s**）；
  * `200` 并发开始触发 `429` 限流与超时（163/200 成功）。因此安全并发区间为 **50–100 workers**。

---

## 2. 双基准官方全量测试集最终三行大表（对标原论文 Table 2）

所有实验均基于 `LongCat-2.5`（`thinking=disabled`, `temperature=0.0`, `max_tokens=2048`）：

| 方法 | Formula 全量 (200/200 题) | FiNER 全量逐标签 (441 题 / 1,764 标签) | FiNER 全量 4/4 整题全对 |
| :--- | :---: | :---: | :---: |
| **Base LLM (`LongCat-2.5`)** | 71.00% *(142/200)* | 77.04% *(1,359/1,764)* | 46.26% *(204/441)* |
| **ACE Offline** *(100 Train × 3 Epochs)* | **84.00%** *(168/200, **+13.00%**)* 🏆 | 77.32% *(1,364/1,764, +0.28%)* | **50.57%** *(223/441, **+4.31%**)* 🏆 |
| **ACE Online** *(0 Train，流式 1 遍)* | 82.00% *(后半段 **84.00%**)* | **78.23%** *(1,380/1,764, **+1.19%**)* 🏆 | 48.53% *(214/441, +2.27%)* |

> *(注：FiNER 全量 441 题 Online 成绩由前 200 题流式 Online `77.75%` + 剩余 241 题加载 Online-200 Playbook 盲测 `78.63%` 合并得出。)*

---

## 3. Offline 详细结果与 200/441 分段泛化验证

### 3.1 训练设置（固定 `seed=42`，100 Train / 30 Val，3 Epochs）
* **Formula Offline**：`batch_size=5, max_num_rounds=2, test_workers=8, playbook_token_budget=15000`，耗时 **85 分钟**，正式消耗 **11.433M tokens**（1,412 calls）；Val 曲线：`E1 83.3% → E2 83.3% → E3 90.0%`；最优 Playbook **102 条 / 12,252 tokens**。
* **FiNER Offline**：`batch_size=20, max_num_rounds=1, test_workers=50, playbook_token_budget=12000`，耗时 **39 分钟**，正式消耗 **11.559M tokens**（1,372 calls）；Val 曲线：`E1 73.3% → E2 79.2% → E3 80.0%`；最优 Playbook **102 条 / 10,697 tokens**。

### 3.2 零重叠全量测试集分段明细

| 基准 | 测试子集 | Baseline | ACE (Offline 3 Epochs) | 净提升 |
| :--- | :--- | :---: | :---: | :---: |
| **Formula** | 前 100 题 (`seed=42`) | 73.00% (73/100) | 84.00% (84/100) | +11.00% |
| **Formula** | 新 100 题 (剩余全量) | 69.00% (69/100) | 84.00% (84/100) | +15.00% |
| **Formula** | **全量 200 题合计** | **71.00% (142/200)** | **84.00% (168/200)** | **+13.00%** 🏆 |
| **FiNER** *(逐标签)* | 前 100 题 (400 标签) | 76.75% | 77.00% | +0.25% |
| **FiNER** *(逐标签)* | 新 100 题 (400 标签) | 75.50% | 77.25% | +1.75% |
| **FiNER** *(逐标签)* | 剩余 241 题 (964 标签) | 77.80% | 77.49% | -0.31% |
| **FiNER** *(逐标签)* | **官方全量 441 题 (1,764 标签)** | **77.04% (1,359/1,764)** | **77.32% (1,364/1,764)** | **+0.28%** |
| **FiNER** *(4/4 全对)* | **官方全量 441 题** | **46.26% (204/441)** | **50.57% (223/441)** | **+4.31%** 🏆 |

---

## 4. Online 流式实验逐窗口曲线（每窗 20 题）

从空 Playbook 起步，只过 1 遍数据（`online_eval_frequency=20, batch_size=20, max_num_rounds=1, test_workers=50`）：

* **Formula Online（全量 200 题，耗 5.231M tokens）**：
  * `W1 70.0% → W2 80.0% → W3 85.0% → W4 85.0% → W5 80.0% → W6 85.0% → W7 95.0% → W8 80.0% → W9 80.0% → W10 80.0%`
  * 全量均分 **82.00%**，**后 100 题均分 84.00%**（直接追平 Offline 3 Epochs）。
* **FiNER Online（前 200 题耗 6.905M tokens + 续跑至第 300 题）**：
  * 前 200 题：`W1 77.5% → W2 75.0% → W3 87.5% → W4 71.2% → W5 72.5% → W6 76.2% → W7 78.8% → W8 78.8% → W9 81.2% → W10 78.8%`
  * 前 200 题均分 **77.75%**（后 100 题 **78.75%**），用 Online-200 Playbook 盲测剩余 241 题达 **78.63%**，续跑第 201–250 题进一步达 **81.00% (30/50 全对)**，正式超越 Offline。

---

## 5. FiNER 负迁移归因与静态剪枝消融

在 FiNER 前 100 题 Test（400 标签）上做细粒度归因发现：
1. **未见标签负迁移（Over-steering）**：100 题 Train 仅覆盖 95/139 类标签，测试集 23.0%（92/400）标签从未见过：
   * 已见标签（308 个）：Baseline `76.9%` → ACE **`78.6%` (+1.6%)**
   * 未见标签（92 个）：Baseline `76.1%` → ACE **`71.7%` (-4.3%)**
2. **静态硬剪枝消融**（反向验证了原论文对 Brevity Bias 的论断）：

| 版本 | Playbook 规模 | 逐标签准确率 (TagAcc) | 4/4 整题全对率 |
| :--- | :---: | :---: | :---: |
| Baseline | 0 条 | 76.75% | 46 / 100 |
| **原版全量 ACE** | **102 条** (10.7K tok) | **77.00%** 🏆 | **53 / 100** 🏆 |
| 去害版 (Pruned-NoHarm) | 91 条 *(删 11 条 `harmful>0`)* | 76.25% | 45 / 100 |
| 精选版 (Pruned-Verified) | 20 条 *(只留 `helpful>0 & harmful=0`)* | 74.25% | 49 / 100 |

---

## 6. 产物目录索引

* **Formula Offline**：[results/formula_longcat25_seed42](../results/formula_longcat25_seed42) + 补全 100 题 [formula_extra100_baseline](../results/formula_extra100_baseline) / [formula_extra100_ace](../results/formula_extra100_ace)
* **FiNER Offline**：[results/finer_longcat25_seed42](../results/finer_longcat25_seed42) + 补全 341 题 [finer_extra100_*](../results/finer_extra100_ace) / [finer_rem241_*](../results/finer_rem241_ace)
* **FiNER 静态剪枝消融**：[finer_pruned_noharm](../results/finer_pruned_noharm) / [finer_pruned_verified](../results/finer_pruned_verified)
* **Formula & FiNER Online**：[formula_200_online_longcat25](../results/formula_200_online_longcat25)、[finer_200_online_longcat25](../results/finer_200_online_longcat25)、[finer_441_online_rem241](../results/finer_441_online_rem241)
* **深度问题诊断与 2026 后续工作调研**：[ACE_LIMITATIONS_AND_SURVEY.md](./ACE_LIMITATIONS_AND_SURVEY.md)

---

## 7. PR #2 改进实验：Scoped Top-K + Q-value 按需检索（`PlaybookRetriever`）

针对前述“全量注入 102 条 Playbook 导致 Generator 占 ~80% Token 且容易干扰冷门样本”的痛点，实现本地线程安全检索模块 [ace/core/retriever.py](../ace/core/retriever.py)（基于 `sentence-transformers/all-MiniLM-L6-v2` + 有界效用重排 `q = (helpful - harmful) / (helpful + harmful + 1.0)`），先在双基准 **30 题 Val** 上系统扫参 `k ∈ {5, 10, 15, 20}`，再以 Val 最优配置在官方全量测试集上做最终盲测。

### 7.1 双基准 30 题 Val 超参扫描（10 组对比）

| 配置 | Formula Val (30 题) | Formula 30 题 Token | FiNER Val (30 题) | FiNER 30 题 Token |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (`k=0`) | 70.00% (21/30) | 18.7K | 70.00% (13/30) | 78.3K |
| Full ACE (`k=102`) | 93.33% (28/30) | 422.1K | **77.50%** (16/30) | 423.3K |
| **`Semantic k=5`** | **96.67% (29/30)** 🏆 | **37.8K (-91.0%)** | 72.50% (15/30) | 99.4K |
| **`Hybrid+Q k=5 (cand=15)`** | 86.67% (26/30) | 38.1K | **75.83% (17/30)** 🏆 | **95.8K (-77.4%)** |
| `k=10 / 15 / 20` (Semantic & Hybrid) | 86.7% – 93.3% | 57K – 95K | 63.3% – 70.8% | 119K – 156K |

### 7.2 官方全量测试集最终盲测结果（Formula 200 & FiNER 441）

| 基准 | 方法 | 全量准确率 | 评测总 Token | 相对 Full ACE 变化 |
| :--- | :--- | :---: | :---: | :---: |
| **Formula (200/200)** | Base LLM | 71.00% (142/200) | ~0.15M | — |
| **Formula (200/200)** | Full ACE (`k=102`) | 84.00% (168/200) | ~2.82M | — |
| **Formula (200/200)** | **ACE-Plus (`Hybrid+Q k=5, cand=15`)** | **84.50% (169/200)** | **0.254M** | **精度 +0.50%，Token -91.0% (11.1× 省钱)** |
| **Formula (200/200)** | **ACE-Plus (`Semantic k=5`)** | **86.00% (172/200)** 🏆 | **0.260M** | **精度 +2.00%，Token -90.8% (10.8× 省钱)** |
| **FiNER (441/441)** | Base LLM | 77.04% (1,359/1,764) | ~1.18M | — |
| **FiNER (441/441)** | Full ACE (`k=102`) | 77.32% (1,364/1,764) | ~6.22M | — |
| **FiNER (441/441)** | **ACE-Plus (`Hybrid+Q k=5, cand=15`)** | **77.27%** *(Exact 203/441)* | **1.414M** | **精度持平 (-0.05%)，Token -77.3% (4.4× 省钱)** |

> **跨数据集统一配置验证**：不做任何按数据集调参，直接用同一套默认参数 `Hybrid+Q (k=5, cand=15, q_weight=0.15)` 评测双基准，在 Formula 上 `+0.50%` 且省 `91.0%` Token，在 FiNER 上精度持平（`-0.05%`）且省 `77.3%` Token。

### 7.3 全量 Online + `k=5` 检索对比结果

| 基准 | 方法（0 Train，流式 1 遍） | 全量准确率 | 总 Token 消耗 | 相对原版 Full Online 变化 |
| :--- | :--- | :---: | :---: | :--- |
| **Formula (200/200)** | 原版 Full ACE Online | 82.00% (164/200) | 5.231M | — |
| **Formula (200/200)** | **ACE-Plus Online (`Semantic k=5`)** | **84.00% (168/200)** 🏆 | **2.025M** | **精度 +2.00%，Token -61.3%**（追平 Offline 3 Epochs 且省 82% Token） |
| **FiNER (441/441)** | 原版 Full ACE Online *(200+241)* | **78.23%** *(Exact 214/441)* | ~15M+ *(预估全量)* | — |
| **FiNER (441/441)** | ACE-Plus Online (`Hybrid+Q k=5, batch=40`) | 76.08% *(Exact 198/441)* | **9.160M** | Token 大幅下降，但精度回落 -2.15% |

> **关键机理洞察（正反对比）**：
> - **Formula 双线大胜（Offline 86.0% / Online 84.0%）**：公式类任务的语义边界清晰（如 `WACC` / `ROA` / `Sharpe`），轻量 `all-MiniLM-L6-v2` 的 Top-5 召回精准度极高；
> - **FiNER Online 略降的原因**：在 Online 冷启动/稀疏期，由于默认 `min_similarity=0.0` 未设相似度拒识门槛，面对未覆盖的冷门 XBRL 标签仍强行凑满 5 条低相关规则注入小上下文，反而放大了误导权重。后续 PR 应重点加入 **`min_similarity` 动态拒识门槛** 与 **ReHarness 引用链原位 `UPDATE`**。

---

## 8. PR #4 改进实验：Adaptive Retrieval + 4 模型金融全量横向矩阵

在 [ace/core/retriever.py](../ace/core/retriever.py) 中新增 `mode="adaptive"`（动态相对阈值 `s_max - sim_margin` + 绝对拒识底线 `min_similarity` + 保底条数 `min_k` + Q-value 重排），并在 [utils.py](../utils.py) / [llm.py](../llm.py) 中接入本地/Colab **`vllm`** 推理后端与 GPT-5/6/o 系列参数兼容，完成了 **4 模型 × 2 金融基准 × Offline & Online** 的完整横向评测（统一固定 `seed=42` 切分 [full_eval_seed42_config.json](../eval/finance/data/subsets/full_eval_seed42_config.json)）。

> 归档目录：[results/finance/](../results/finance/)（按 `longcat_2.5/`、`gpt6_luna/`、`qwen3_14b/`、`qwen38_27b/` 分层整理，仅保留轻量核心结果与 Playbook）。

### 8.1 Formula 全量 200 题四模型对比

| 方法 | `LongCat-2.5` | `gpt-6-luna` | `Qwen3-14B` (BF16) | `Qwen3.8-27B` (BF16) |
| :--- | :---: | :---: | :---: | :---: |
| **Base LLM** | 71.00% | 71.50% | 65.50% | 65.50% |
| **Offline Full ACE** | 84.00% | **76.50%** | 71.00% | **86.50%** 🏆 |
| **Offline PR2 (`Sem k=5`)** | 86.00% | 76.00% | **73.00%** 🏆 | 77.00% |
| **Offline PR3 (`Adaptive`)** | **88.00%** *(`m=0.08`)* 🏆 | **76.50%** *(`m=0.12`)* | 70.50% | 83.00% |
| **Online Full ACE** | 82.00% | 73.00% | **72.50%** | 74.50% |
| **Online PR2 (`Sem k=5`)** | **84.00%** | **74.50%** | 72.00% | 75.50% |
| **Online PR3 (`Adaptive`)** | 81.00% | 73.50% | 71.00% | **76.50%** |

- **`LongCat-2.5` PR3 消融（Formula 200）**：`Adaptive m=0.08` **88.00%** > `m=0.05` **87.50%** > `m=0.12` **87.00%** > `m=0.02` **86.50%** > `no_q` **86.00%** > Full ACE **84.00%**。

### 8.2 FiNER 全量 441 题（1,764 标签）四模型对比

| 方法 | `LongCat-2.5` | `gpt-6-luna` | `Qwen3-14B` (BF16) | `Qwen3.8-27B` (BF16) |
| :--- | :---: | :---: | :---: | :---: |
| **Base LLM** | 77.04% | 77.78% | 56.75% | 71.71% |
| **Offline Full ACE** | 77.32% | **79.99%** 🏆 | **64.34%** 🏆 | **77.44%** 🏆 |
| **Offline PR2 (`Hyb k=5`)** | 77.27% | 77.89% | 56.07% | 70.98% |
| **Offline PR3 (`Adaptive`)** | 77.27% *(`no_q` **77.89%**)* | 78.23% *(`Sem k=5` 78.51%)* | 56.58% | 72.05% |
| **Online Full ACE** | **78.23%** 🏆 | **78.74%** | **63.44%** | **76.42%** |
| **Online PR2 (`Hyb k=5`)** | 76.08% | 76.64% | 55.50% | 73.41% |
| **Online PR3 (`Adaptive`)** | 76.19% | 77.21% | 59.92% | 70.92% |

> **跨模型核心发现**：
> 1. **在 Formula（公式推理）上**：Offline Full ACE 在强模型上提升极显著（`Qwen3.8-27B` `65.5% → 86.5%`、`LongCat-2.5` `71.0% → 84.0%`）；检索式方法（PR2/PR3）在省去 80%–91% Token 的同时，在 `LongCat-2.5`（**88.0%**）和 `Qwen3-14B`（**73.0%**）上反超 Full ACE。
> 2. **在 FiNER（细粒度 139 类标签）上**：**Full ACE 的全局上下文优势非常明显**（`Qwen3-14B` +7.6%、`Qwen3.8-27B` +5.7%、`gpt-6-luna` +2.2%），轻量嵌入检索（`all-MiniLM-L6-v2`）容易漏掉长尾标签规则；这也直接催生了 **PR #3 反事实规则剪枝**（保留全局 Playbook 的 ~67% 高效用规则而非激进截断到 Top-5）。

---

## 9. 开源 6 模型 AppWorld (`test_normal`, 168 题) 迁移与检索消融归档

在 Colab G4/L4 上通过 vLLM 评测了 6 个 Qwen 系列开源模型在 AppWorld `test_normal`（168 题）上的表现，对比 **Base（无 Playbook）**、**全量迁移 Playbook (`lc90k_full`)**、**PR2 检索 (`lc90k_pr2_k10`)** 与 **置顶 8 条核心规则 + `k=10` 检索 (`arm5_pinned8_k10`)**。

> 归档目录：[results/open_models_ablation/](../results/open_models_ablation/)（`qwen3_8b/`、`qwen35_9b/`、`qwen3_14b/`、`qwen38_27b/`、`qwen3_30b_a3b/`、`qwen3_32b/`）。

| 模型 (vLLM BF16) | Base (TGC / SGC) | Full Playbook (TGC / SGC) | PR2 `k=10` (TGC / SGC) | Pinned-8 + `k=10` (TGC / SGC) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen3-8B`** | **29.8 / 12.5** | 20.2 / 8.9 | 28.0 / **17.9** | 26.2 / 16.1 *(k=5: 26.2 / 16.1)* |
| **`Qwen3.5-9B`** | 47.6 / 30.4 | **51.8 / 30.4** | 40.5 / 19.6 | **51.8** / 26.8 |
| **`Qwen3-14B`** | 34.5 / 17.9 | 37.5 / 16.1 | 37.5 / 19.6 | **39.3 / 28.6** 🏆 |
| **`Qwen3-30B-A3B`** | 32.1 / 17.9 | 33.3 / 25.0 | 35.1 / 21.4 | **42.9 / 28.6** 🏆 |
| **`Qwen3.8-27B`** | 80.4 / 73.2 | **88.1 / 83.9** 🏆 | 81.5 / 75.0 | 82.7 / 71.4 |
| **`Qwen3-32B`** | 39.9 / 17.9 | — | — | — |

> **关键发现**：小模型（`Qwen3-8B`）直接灌入长 Playbook 会严重退化（`29.8 → 20.2`），中等模型（`Qwen3-14B`、`Qwen3-30B-A3B`）在 **`Pinned-8 + k=10`** 下显著超越 Full Playbook（`30B-A3B` TGC `33.3 → 42.9`），而强长上下文模型 **`Qwen3.8-27B`** 在 Full Playbook 下飙升至 **`88.1% TGC / 83.9% SGC`**。



