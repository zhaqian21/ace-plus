# ACE 实证瓶颈深度诊断与后续改进工作模块级调研报告

本报告分为两部分：
1. **一手实证诊断**：结合我们在本仓库完成的 **Formula（200 题全量）+ FiNER（441 题全量）+ Offline/Online 双模式 + 静态剪枝消融**（详见 [EXPERIMENTS.md](./EXPERIMENTS.md)）的真实日志数据，剖析原版 ACE（[arXiv:2510.04618](https://arxiv.org/abs/2510.04618), ICLR 2026）暴露出的 5 大核心问题；
2. **后续改进工作按模块对比调研**：系统梳理 2026 年针对上述局限提出演进方案的代表性论文与框架（**ComBEE**、**ReHarness**、**MemRL / ACE-GraphRAG**、**RSEA**、**MCE**、**Hermit**），按架构模块维度对比其**设计动机、核心机制与实验效果**，并给出本仓库后续 PR 改进路线。

---

## 全景映射：从我们的实证痛点到 2026 后续改进版图

```mermaid
flowchart LR
    subgraph ACE["原版 ACE 架构与我们实测暴露的 5 大痛点"]
        M1["1. Generator 注入层<br/>痛点：全量硬塞 10K+ Playbook<br/>未见标签负迁移 -4.3%，占 ~80% Token"]
        M2["2. Curator 写回层<br/>痛点：ADD-only 只增不改<br/>积累 11 条冲突规则，静态硬删反掉分"]
        M3["3. 提交验证层 (Commit Gate)<br/>痛点：Delta 无门控直接合入<br/>Online 窗口间准确率剧烈震荡"]
        M4["4. 并行调度层 (Orchestrator)<br/>痛点：单窗 5 道串行同步栅栏<br/>受慢请求拖累，大批量易噪声过载"]
        M5["5. 元架构层 (Harness Representation)<br/>痛点：固定三角色 + 扁平 Bullet 模板<br/>跨任务结构刚性，无法自适应演化"]
    end

    M1 -->|"按需检索 / 效用重排 / 图结构"| F1["MemRL (2026.01)<br/>ACE-GraphRAG (2608.01269)<br/>ACE PR #34"]
    M2 -->|"反向归因改写 / 原子生命周期"| F2["ReHarness (2610.12668)<br/>ACE PR #46 (UPDATE/MERGE/DELETE)"]
    M3 -->|"留出集单调安全门控 / 作用域隔离"| F3["RSEA (2606.28374)<br/>Continual Eval (2610.25858)"]
    M4 -->|"Map-Shuffle-Reduce 并行扫描"| F4["ComBEE (2604.04247)"]
    M5 -->|"双层技能协同演化 / 版本化 Adapter"| F5["MCE (2601.21557, ICML 2026)<br/>CMU Hermit"]
```

---

## 第一部分：基于本次复现实验的 ACE 五大实证问题分析

### 问题 1：Generator“全量硬塞”引发未见分布负迁移（Over-steering）与 Token 冗余
* **实测证据**：
  * 在 **FiNER**（139 类 US GAAP 标签）100 题离线训练中，训练集仅覆盖了 **95 类标签**，测试集有 **23.0%（92/400）** 的标签从未在训练中出现。
  * 全量注入 102 条规则（10,697 tokens）后，**已见标签准确率从 `76.9% → 78.6% (+1.6%)`**，但**未见标签从 `76.1% → 71.7% (-4.3%)`**（例如连续把未见过的 `...SharesAvailableForGrant` 强行误判为高频规则强调的 `...SharesAuthorized`）。
  * 这还直接导致了**“整题全对率大涨（+4.31%），但逐标签均分仅微涨（+0.28%）”**的两极分化现象，同时使 **Generator 独占了全流程 77%–81% 的 Token 消耗**（FiNER 离线 11.56M 中 Generator 占 9.34M），并偶发长输入下的格式漏抽（`no_answer=1` 单题白丢 3 个标签）。
* **根因**：原版 ACE 缺乏按 Query 动态作用域隔离（Scoped Retrieval）的机制，把针对局部高频类的强启发式广播到了全局所有样本。

### 问题 2：Curator“只增不改（ADD-only）”导致冲突堆积，且静态硬剪枝会重新触发 Brevity Bias
* **实测证据**：
  * 检查 FiNER 102 条 Playbook 发现：`helpful > 0` 仅 **24 条（23.5%）**，`0/0` 未验证长尾达 **71 条（69.6%）**，另有 **11 条 `harmful > 0`**（如 `[err-00014]` 与 `[err-00027]` 对同一债务利率标签给出了倾向相反的指导）。
  * 但当我们做**静态剪枝消融**时，删掉 11 条 `harmful > 0` 使 TagAcc 从 `77.00%` 跌至 `76.25%`（4/4 全对从 53 跌至 45）；只留 20 条 `helpful > 0 & harmful == 0` 更暴跌至 `74.25%`。
* **根因**：长尾细粒度规则在 100 题小样本内没有二次出场机会（显示 `0/0`），粗暴 `DELETE` 会丢失关键细节；而 `harmful > 0` 的规则往往“部分正确但边界过宽”，真正需要的是**精细化条件收窄（UPDATE / Backward Revision）**而非一刀切删除。

### 问题 3：更新提交层缺乏安全门控（Unguarded Commit），导致流式窗口剧烈震荡
* **实测证据**：
  * 在 **FiNER Online** 流式实验中，窗口准确率出现明显波动：`Window 3 (87.5%) → Window 4 (71.2%)`、续跑 `Rem-Window 1 (81.0%) → Rem-Window 2 (73.5%)`（仓库 Issue `#26` 用户同样报告了严重的验证集准确率震荡）。
* **根因**：Curator 每轮生成的 JSON Delta 补丁只要语法合法就**无条件合入主 Playbook**，没有任何“在留出集/历史锚点样本上校验不回退才提交”的门控或回滚机制。

### 问题 4：执行调度层存在“五道串行同步栅栏”，高并发利用率受限
* **实测证据**：
  * 压测证实 `LongCat-2.5` 单 Key 可承受 **160 并发零限流（平均延迟 ~2.5s）**；但即使合入了初版 `ACEBatch`，每个窗口内部仍须串行跨越 **5 道同步栅栏**（窗口盲测 → 初次生成 → 反思 → 反思后重答 → Curator 分组与单点 Reducer → 更新后重答）。
  * 每道栅栏都受木桶效应（最慢的 1 条长尾请求 25–40s）拖累，导致 `batch_size=5` 跑 100×3 耗时 **85 分钟**，`batch_size=20` 跑 13 个窗口仍需 **20+ 分钟**。

### 问题 5：固定三角色模板与单一扁平文本格式的结构刚性
* **实测证据**：
  * **Formula**（强逻辑公式 + 单位精度转换，ACE 离线大涨 **`+13.00%`**）与 **FiNER**（139 类超长标签近似词辨析，ACE 离线仅涨 **`+0.28%`**、在线涨 **`+1.19%`**）对上下文结构的需求截然不同：前者适合简洁公式条目，后者更需要“易混标签对（Confusion Pairs）索引表”或可调用校验代码，但原版 ACE 用同一套扁平 Section 列表硬套所有任务。

---

## 第二部分：ACE 后续改进工作汇总与按模块深度对比

### 1. 核心后续工作总览对比表

| 后续工作 (年份/出处) | 改动的核心模块 | 引入的新机制 | 解决的原 ACE 局限 | 代表性实验效果 |
| :--- | :--- | :--- | :--- | :--- |
| **ComBEE** <br> ([arXiv:2604.04247](https://arxiv.org/abs/2604.04247), Stanford & Berkeley) | **并行调度与聚合层** <br> (Orchestrator & Reducer) | Map-Shuffle-Reduce 并行提示学习 + Augmented Shuffling + 分层 Parallel Scan + 动态 Batch 控制器 | 串行更新极慢；简单放大并发会导致单次 Curator 轨迹过载与规则退化 | 在 AppWorld / Terminal-Bench / Formula / FiNER 上最高 **17× 加速**，准确率持平或超越串行 ACE |
| **ReHarness** <br> ([arXiv:2610.12668](https://arxiv.org/abs/2610.12668), MIT & Meta) | **记忆写回与修正层** <br> (Backward Revision) | 循环 Harness（Recurrent Harness）：前向读写 + **在线反向归因修正（Backward Revision）** | ADD-only 无法精准修正已入库的过度泛化/冲突规则；跨分布漂移时旧规则误导 | 在 3 个持续学习基准 × 3 大模型家族上显著超越前向反思记忆与 Prompt 优化方法 |
| **MemRL** (2026.01, SJTU) & <br> **ACE-GraphRAG** (`2608.01269`) | **上下文组织与检索层** <br> (Retrieval & Structuring) | MemRL：**运行时 RL Q-value 效用打分** + 两阶段检索；<br> ACE-GraphRAG：分层上下文管理（HCM）+ 多分辨率图剪枝 | 全量扁平塞入导致 Token 昂贵、上下文污染，以及相似但无关规则带偏冷门样本 | 大幅削减每次推理注入长度，消除静态语义检索的噪声碰撞，提升长程任务稳定性 |
| **RSEA** <br> ([arXiv:2606.28374](https://arxiv.org/abs/2606.28374)) | **更新提交与门控层** <br> (Selection Gate & State) | 三层紧凑状态（Strategy / Skills / Playbook）+ **Held-Out Selection Gate（留出集单调安全门控）** | 无门控更新方差极大、局部过拟合与负迁移回退（有时甚至跌破 Base 模型） | 在 ALFWorld / GAIA / $\tau$-bench / WebShop 上实现**单调安全演化**（去掉门控测试集暴跌 33pt） |
| **MCE (Meta Context Eng.)** <br> ([arXiv:2601.21557](https://arxiv.org/abs/2601.21557), ICML 2026) | **元架构与技能演化层** <br> (Meta-Harness & Representation) | **双层协同演化（Bi-level Optimization）**：外层 Agentic Crossover 演化“上下文工程技能”，内层动态组织文件/代码/条目 | 三角色流程与扁平 Bullet 结构由人工写死，跨领域缺乏灵活性且单样本迭代开销高 | 5 大领域相对 ACE **平均提升 16.9%**；**FiNER** (DeepSeek-V3.1) `71.0% → 75.0%`，训练**提速 13.6×**、Rollout **省 4.8×** |
| **CMU Hermit** (`Infini-AI-Lab/hermit`) & <br> **Continual Eval** (`2610.25858`) | **持久化载体与持续学习层** <br> (Harness Adapter) | 将纯文本 Playbook 升级为外部版本化 **Harness Adapter**（指令 + Skills + Roles + Tools 目录）与作用域隔离 | 单一文本手册难以沉淀可执行工具与子角色；多任务流持续演化易产生跨任务干扰 | 冻结基座模型与主框架即可在 Claude Code / Codex 等真实工程 Agent 上持续递归自改进 |

---

### 2. 按模块维度的深度技术对比分析

#### 维度一：上下文检索与结构组织模块（解决“全量硬塞 & 冷门标签负迁移”）
* **设计动机**：未加筛选的全局注入会引发跨类干扰（Over-steering）与高昂的重复 Input 成本。
* **技术手段**：
  1. **Embedding Top-$K$ 按需检索（ACE [PR #34](https://github.com/ace-agent/ace/pull/34)）**：仅召回与当前 Query 语义最相关的规则子集；
  2. **价值引导的两阶段检索（MemRL）**：在记忆条目上维护运行时 RL 更新的 **Q-value 效用估计**，先语义初筛再按 Q 值重排；
  3. **分层图结构（ACE-GraphRAG, `arXiv:2608.01269`）**：将扁平 Bullet 升级为多分辨率层次图与语义剪枝。

#### 维度二：记忆写回与生命周期模块（解决“ADD-only 冲突堆积 & 硬删掉分”）
* **设计动机**：粗暴 `DELETE` 会重新引入 Brevity Bias，真正需要的是对过宽边界的精准收窄。
* **技术手段**：
  1. **原子生命周期（ACE [PR #46](https://github.com/ace-agent/ace/pull/46)）**：扩展 Curator Schema 支持 `ADD / UPDATE / MERGE / DELETE`；
  2. **在线反向归因修正（ReHarness, [arXiv:2610.12668](https://arxiv.org/abs/2610.12668)）**：沿引用链（`cited_ids`）回溯引发误判的旧规则，传入正反例对比进行原位定向改写。

#### 维度三：更新门控与单调安全模块（解决“Online 窗口震荡 & 局部过拟合”）
* **技术手段（RSEA, [arXiv:2606.28374](https://arxiv.org/abs/2606.28374)）**：引入不相交验证集上的 **Held-Out Selection Gate（Keep-Better）**，仅当新状态在留出集上零回退时才提交更新。

#### 维度四：并行化与大规模轨迹聚合模块（解决“串行瓶颈”）
* **技术手段（ComBEE, [arXiv:2604.04247](https://arxiv.org/abs/2604.04247)）**：Map-Shuffle-Reduce + Augmented Shuffling + 分层 Parallel Scan + 动态 Batch 控制器，实现最高 **17× 加速**。

#### 维度五：元上下文工程与 Harness 演化模块（解决“固定模板刚性”）
* **技术手段（MCE, [arXiv:2601.21557](https://arxiv.org/abs/2601.21557) & CMU Hermit）**：外层 Agentic Crossover 协同演化“上下文工程技能”本身，内层按任务动态选择文件/代码/工具目录等载体；MCE 在 **FiNER** 上超越 ACE +4.0%（小模型 +8.0%）并提速 **13.6×**。

---

## 第三部分：本仓库（`ace-plus`）后续 PR 改进路线

1. **PR 计划 1（检索层）**：`Scoped Top-K + Q-value 混合检索`（基于本地 `sentence-transformers` + `faiss-cpu`，直击 FiNER 未见标签 -4.3% 负迁移并砍掉 ~80% Generator Input Token）；
2. **PR 计划 2（写回层）**：`引用链原位 UPDATE`（借鉴 ReHarness，在答错且引用旧规则时原位收窄边界，替代盲目 `ADD`）；
3. **PR 计划 3（门控层）**：`留出集单调安全门控`（借鉴 RSEA，用 30 题 Val 高并发 5 秒守门，消除 Online 窗口震荡）。
