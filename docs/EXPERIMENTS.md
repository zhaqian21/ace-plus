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


