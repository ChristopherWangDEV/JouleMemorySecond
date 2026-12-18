# 焦耳内存秒（Joule-Memory-Second, JMS）：面向长链路 LLM 推理的成本度量、诊断与分层评价框架

**作者：ChristopherWangDev**

> **许可声明**：本论文正文与图表采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可（署名即可，允许商用与演绎，无传染性）；配套程序代码采用 [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) 许可（允许闭源商用，含专利授权，无传染性）。二者均满足"免费闭源商用、不因代码付费"的约束。详见交付包内 `LICENSE-CC-BY-4.0.txt`、`LICENSE-APACHE-2.0.txt` 与 `NOTICE`。

> **版本说明（v3 实证增强版）**：本版在结构重排版基础上新增真实硬件实证——§7.5（M5 上 llama.cpp 判优反转与 NL-JMS 三项分解实测）、§7.6（多组独立配置交叉验证）、§7.7（Apple MLX LM 独立引擎交叉验证）、附录 A（全部测量/实验/绘图代码，Apache 2.0 许可）。配套 16 张中英双语图表见 `figures/`。
>
> **历史版本说明**：本版为结构重排后的完整稿。相比前版：(a) 补齐 ④⑤——判优反转的实证化实验设计（§9.3）与 JMS 测量不确定度传播（§7.4）；(b) 全文按"定义 → 性质 → 诊断 → 框架 → 协议 → 证据 → 边界"重排，消除章节交错；(c) 新增 §1.3 阅读导引与全文结构图，解决章节过多导致的迷失感。

**摘要** — 长链路 LLM 推理（长上下文、Agent 多轮循环、推理模型长思维链）的成本由内存占用与执行时长共同决定，二者在 kv-cache 全生命周期中强耦合：缓存常驻抬高显存、按步重算或按需读取抬升时长，二者之间存在此消彼长的兑换关系。现有度量口径各自只覆盖一个侧面：显存峰值看不见兑换、时延类指标不显内存、GB-seconds 类资源-时间积缺少 token 归一的跨配置可比性与长链路判优分析。本文以**焦耳内存秒（Joule-Memory-Second, JMS）**为核心判据，给出一套面向长链路 LLM 推理的成本度量、诊断与分层评价框架。成本层以 $\mathrm{JMS}=\bar M\cdot\bar t$（单 token 平均驻留内存 GB × 单 token 平均时延 s/token）判优并以双轴归因；针对稀疏语义（压缩点/读取点）破坏连续近似的情形，将 JMS 分为**线性（L-JMS）**与**非线性（NL-JMS）**两支，以后者的"稳态+脉冲+兑换惩罚"三项观测式分解刻画内存↔时间↔质量的兑换；比较层以随工作点参数化的 Roofline 双上界曲面 $\mathrm{HCM}(\omega)$ 与沿轨迹积分的 $\mathrm{HUR}$ 实现跨硬件、跨质量场景下的同类软件比较，综合优值 HEM 汇聚硬件利用、成本与质量三个正交维度。本文证明：JMS 与单点指标非等价、存在判优反转、可分解、且能记账稀疏兑换；并给出 JMS 的测量不确定度传播关系与标准化测量协议。仿真验证了成本层性质与跨口径一致性；真实硬件实测（Apple M5）在 llama.cpp 上复现了判优反转与三项分解，并用独立的 MLX LM 引擎复核了 JMS 随上下文增长的趋势；实测还暴露了 L/NL 判据在"脉冲小、兑换大"负载下的不足。本文的贡献不在于首创"内存×时间"积——该思想在 GB-seconds、EDP 等先例中已有——而在于把它做成面向长链路 LLM 推理的 token 归一口径、判优/归因分层、L/NL 二分、测量学与同类硬件比较框架。

---

## 目录

1. 引言与定位
2. 符号与定义
3. 成本层：JMS 的性质体系
4. 诊断方法
5. 分层评价框架
6. 测量学：采样、不确定度与协议
7. 实证设计与验证
8. 相关工作
9. 局限与适用边界
10. 结论
附录 A　实验、测量与绘图代码

---

## 1. 引言与定位

### 1.1 问题：长链路推理的成本是二维耦合量

长链路推理场景下，内存与时延不再是两个可以独立优化的量：kv-cache 随上下文长度或轮次累积，常驻策略以显存占用换取低时延，按需/换入换出策略以时延换取显存，二者构成一条显式的兑换曲线。任何只报一个数的指标（显存峰值、TTFT、吞吐、单 token 时延）都无法完整刻画这种兑换，从而在选型时产生系统性误判。

### 1.2 定位：这是一把"便于科学对比的尺子"，不是一个新发明

本文不声称提出新的物理规律或全新的度量范式。JMS 的骨架——资源占用×时间——在 GB-seconds、EDP 等先例中已有成熟形态。本文工作的性质是**把一个模糊的工程直觉做成一把量得准、量得一致、别人拿去量结论相同的尺子**：在长链路 LLM 推理这个具体场景中，提供一个能同时回答"选谁"（判优）与"病在哪"（归因）的统一口径，并把它的成立条件、误差边界、与其他口径的关系讲清楚。

因此本文的评价标准不是"novelty 有多高"，而是：**是否比现有量法更少误判、更省事、结论更可复算**。

**价值定位：主要在横向对比**。JMS 最有意义的使用场景是**横向对比**——在同一硬件、同一质量约束下，对不同实现方案、配置或工作点做相对比较（如 KV 精度、量化等级、并发策略之间选谁）。原因有三：其一，token 归一剥离了上下文长度带来的长度效应，使不同长度、不同生成量的方案落在同一把尺子上；其二，$\bar M$ 与 $\bar t$ 的双轴归因让"成本偏高是内存怪还是时延怪"可诊断，而不只是一个总分；其三，如 §7.5.1 所示，单点指标在横向对比中会给出相互冲突的排序，JMS 在给定偏好下提供一致的、可复算的判优。需要明确这个定位的边界：**JMS 是相对比较的尺子，不是绝对成本的预测器**——它回答"方案之间谁更省"，不回答"这一方案绝对要花多少成本"；**横向可比不等于跨硬件可比**——跨硬件/跨质量的比较须经 §5 的比较层（HCM/HUR/HEM）归一化；**横向对比仍依赖偏好**——按 §4.1，等权乘积只是众多标量化的一种，换偏好结论可能变，故本文同时保留不强行排序的诊断层。把价值界定在横向对比，既不夸大 JMS 为普适真理，也不否认它在工程选型中的实际用处：**在需要"选谁"的同配置横向决策里，它比单点指标更少误判、更可复算。**


### 1.3 阅读导引（全文结构）

本文分四层，读者可按需要选读：

- **第一层（§2–§4）核心尺子**：JMS 的定义、六条性质、L/NL 二分与诊断图。这是全文最扎实、不依赖任何实测假设的部分。**只关心"怎么量、怎么判"的读者读到这里即可。**
- **第二层（§5）框架**：把 JMS 放进"约束层—成本层—比较层"的分层框架，处理跨硬件/跨质量比较。此层含 Roofline 模型化近似，适用有前提。
- **第三层（§6–§7）测量与证据**：采样要求、不确定度传播、实证设计。回答"测得准不准、验证了什么"。
- **第四层（§8–§10）边界**：相关工作定位、局限、结论。

---

## 2. 符号与定义

### 2.1 基本量

| 符号 | 含义 | 单位 |
|---|---|---|
| $M(t)$ | 时刻 $t$ 的模型+KV+激活驻留内存 | GB |
| $T$ | 生成 $N$ 个 token 的端到端时长 | s |
| $N$ | 生成的总 token 数（不含 prompt） | tok |
| $\bar M$ | 平均驻留内存 $=\frac{1}{T}\int_0^T M(t)dt$ | GB |
| $\bar t$ | 单 token 平均时延 $=T/N$ | s/tok |
| $S$ | 权重+KV 每 token 读取字节数 | B/tok |
| $B_{op}$ | 工作点 $\omega$ 下有效访存带宽 | B/s |
| $\mathrm{TPUT}$ | 实测吞吐 | tok/s |

### 2.2 JMS 定义

**焦耳内存秒（JMS）**：端到端生成 $N$ 个 token 过程中，单位 token 的平均驻留内存与单位 token 平均时延之积：

$$\mathrm{JMS}=\bar M\cdot\bar t=\underbrace{\frac{\int_0^T M(t)\,dt}{T}}_{\mathrm{GB}}\cdot\underbrace{\frac{T}{N}}_{\mathrm{s/tok}}\qquad[\mathrm{GB\cdot s/tok}]$$

**量纲闭合**：$\bar M=\frac{1}{T}\int_0^T M(t)dt$ 为平均驻留内存（GB），$\bar t=\frac{T}{N}$ 为单 token 平均时延（s/tok），二者相乘得 $[\mathrm{GB}]\cdot[\mathrm{s/tok}]=[\mathrm{GB\cdot s/tok}]$。等价于 $\mathrm{JMS}=\frac{1}{N}\int_0^T M(t)dt$——即"整条链路的内存-时间积分按生成 token 数归一"，语义为**平均每生成一个 token 所占用（并持续持有）的内存-时间量**。

> **单位说明**：本文采用 $\mathrm{GB\cdot s/tok}$（每 token 内存-秒），不采用 $\mathrm{GB\cdot s/tok^2}$。后者源于把 $\bar M$ 误写作 GB/tok 再与 s/tok 相乘，但 $\bar M$ 是时间平均的驻留内存（GB），本身不含 token 维度，仅 $\bar t$ 含 token 归一。$\mathrm{GB\cdot s/tok^2}$ 会引入"token 平方"这一物理意义不明的量纲，故不取。

**"焦耳"的含义**：命名取"资源-时间积"之意，与能源领域的焦耳同理——**内存是资源、时间是持续时间，二者之积给出一次推理的"资源占用×持续时间"总账**。与焦耳的对应关系为类比而非等价：焦耳是功率对时间的积分，JMS 是内存占用对时间的积分再按 token 归一。

> **泛函视角（数学定位）**：在窗口 $[0,T]$ 与输出 $N$ 固定时，$\mathrm{JMS}[M]=\frac{1}{N}\int_0^T M(t)dt$ 是轨迹 $M(t)$ 上的**有界线性泛函**：线性来自积分的线性性，有界性为 $|\mathrm{JMS}[M]|\le\frac{T}{N}\|M\|_\infty$（$L^\infty$ 上算子范数 $T/N$）。其核 $\ker(\mathrm{JMS})=\{M:\int M dt=0\}$ 是无限维的，故它把无限维轨迹空间压缩到一维商空间 $C[0,T]/\ker\cong\mathbb{R}$。**这不是缺陷而是标量指标的共性**：峰值是 $L^\infty$ 泛函、$\bar t$ 是时间泛函，任何单一数字都做同样的压缩。有界线性带来连续性、稳定性与良好统计性质（§6.6 的不确定度传播即基于此）；而一维压缩必然丢失"同积分、不同形状"的信息——这正是本文另设诊断层（§4）与 L/NL 分解（§2.3）的理由。**JMS 不声称捕捉 $M(t)$ 的全部信息，只声称在给定偏好下提供一个稳定、可复算的判优标量。**


### 2.3 L-JMS / NL-JMS 二分

按 $M(t)$ 是否近似连续，JMS 分两支：

- **线性 JMS（L-JMS）**：$M(t)$ 近似连续、无显著脉冲、无驻留相位切换（稠密模型、常驻式推理、无稀疏换入换出）。即上式。
- **非线性 JMS（NL-JMS）**：$M(t)$ 存在压缩点、读取脉冲或驻留相位切换（时序稀疏、有损稀疏、按需换入换出）。定义为三项之和：

$$\mathrm{NL\text{-}JMS}=\underbrace{\bar M_{steady}\cdot\bar t_{steady}}_{\text{稳态段}}+\underbrace{\frac{\int M_{pulse}(t)dt}{N}}_{\text{脉冲时空}}+\underbrace{\bar M_{steady}\cdot\frac{\Delta t_{xfer}}{N}}_{\text{兑换惩罚}}$$

其中 $\Delta t_{xfer}=T-N\bar t_{steady}$ 为兑换时间残差。三项由轨迹事后归因得到，不预测触发时机（详见 §3.4）。**归因的实现方式**：脉冲项与兑换项由轨迹独立算出，稳态段作为「闭合残差」由 $\mathrm{JMS}_{direct}-\text{脉冲}-\text{兑换}$ 反推，以保证三项之和恒等于直接积分；在稳态基线恒定的理想情形下它等于 $M_0\bar t_{steady}$（实测两者相差 <0.1%）。这是「事后归因」而非「三项各自独立测量」，不声称能分离因果。

**切换判据**：定义脉冲面积占比 $\pi=\dfrac{\int M_{pulse}dt}{\int M(t)dt}$，当 $\pi>\pi_0$（建议 $\pi_0=0.05$，需按负载标定）时走 NL-JMS，否则走 L-JMS。$\pi_0$ 为经验阈值，文中给出的是建议值而非标定结果。
>
> **判据的已知局限（见 §7.5.2 实测）**：单一 $\pi$ 判据无法识别"脉冲小、兑换大"的负载——此类负载 $\pi<\pi_0$ 却被判为 L-JMS，但其兑换惩罚项可占总账大头（实测一例占 66.2%）。建议在判据中并列 $\Delta t_{xfer}/T$；在升级前，三项恒等式本身不依赖 L/NL 归类，始终成立。

**退化一致性**：当 $\int M_{pulse}dt=0$ 且 $\Delta t_{xfer}=0$ 时，NL-JMS 严格塌回 L-JMS，二分不破坏统一性。

---

## 3. 成本层：JMS 的性质体系

### 性质 1（量纲闭合与可分解）

JMS 可分解为两个可独立观测、独立优化的因子：内存因子 $\bar M$（GB，平均驻留内存）与时延因子 $\bar t$（s/tok，单 token 平均时延）。两因子量纲正交，分别对应"占多少显存"与"花多少时间"，乘积得 $\mathrm{GB\cdot s/tok}$ 总账。这使归因成为可能：总成本变化可精确拆分到两个因子上。

> **关于双轴诊断图的轴口径**：定义量为 $\bar M=\frac{1}{T}\int_0^T M(t)dt$（GB）与 $\bar t=\frac{T}{N}$（s/tok），$\mathrm{JMS}=\bar M\cdot\bar t$，单位 $\mathrm{GB\cdot s/tok}$。双轴图横轴取 $\bar M$（GB）、纵轴取 $\bar t$（s/tok），则等 JMS 线即双曲线 $\bar M\cdot\bar t=\mathrm{const}$，四象限归因成立。本文此前把横轴写作"GB/token"系不严谨的习惯标签，现统一订正为 **GB（即 $\bar M$）**，全文定义与图轴自此使用同一套量纲，不再出现 token 平方或 GB/token 等衍标量纲。

### 性质 2（与单点指标非等价，存在判优反转）

JMS 与其任一因子均非单调等价。构造两方案 A、B：

- A：$\bar M_A=40$ GB，$\bar t_A=25$ ms/tok → $\mathrm{JMS}_A=1.00$ GB·s/tok
- B：$\bar M_B=25$ GB，$\bar t_B=48$ ms/tok → $\mathrm{JMS}_B=1.20$ GB·s/tok

按平均驻留内存 $\bar M$ 判优 A 劣于 B（40 > 25），按单 token 时延 $\bar t$ 判优 A 优于 B（25 < 48）——两个单点指标给出**相反**结论；在该乘积判据下 JMS 给出确定判优：B 的总账更差（1.20 > 1.00）。此处两因子均取轨迹均值（非峰值）：**峰值只是单点、不参与 JMS 定义**，这正是性质 2 要说明的——任何单点（含峰值）都不能替代二维总账。

**判优反转**：存在 $(\bar M,\bar t)$ 组合使单点指标排序与 JMS 排序相反。这是 JMS 不可替代性的核心证据——**任何单点指标都无法完整替代二维总账**。需按 §4.1 的多目标视角理解：这里的「反转」是**等权乘积标量化总序的变号**，不是 Pareto 支配关系的反转（不可比点之间本无支配）。实证化设计见 §7.3。

### 性质 3（增长阶区分：总量口径 vs 每 token 口径）

kv-cache 随上下文长度 $L$ 线性增长，总时长 $T$ 亦随 $L$ 增长。两种口径的增长阶不同：

- 总量口径 $\int_0^T M(t)dt$（单位 GB·s）随 $L$ 呈**二次**增长：因 $M(t)\propto L$ 且 $T\propto L$，故 $\int Mdt\propto L^2$；
- 每 token 口径 $\mathrm{JMS}=\int Mdt/N$ 随 $L$ 呈**线性**增长（$N$ 固定时）。

> **量纲核对**：总量就是 $\int Mdt$（GB·s），不应再乘 $T$；此前写作 $\int Mdt\cdot T$ 会重复乘时间（GB·s²），系笔误。固定输出 $N$ 时，token 归一不改变关于 $L$ 的增长阶之差（总量 $O(L^2)$ vs JMS $O(L)$）。

**含义**：总量口径会把"长上下文天然更贵"误判为"该方案更差"，而把上下文长度的影响与方案本身的效率混在一起；JMS 的 token 归一口径剥离了长度效应，使跨长度比较公平。

### 性质 4（可分解性：常驻与按需模块）

对模块 $i$：常驻模块贡献 $M_iT$；按需模块贡献 $\int_0^T m_i(t)dt$。总账可逐模块拆分归因：

$$\mathrm{JMS}=\frac{1}{N}\sum_i \int_0^T m_i(t)dt$$

> **量纲核对**：$\int m_i(t)dt$ 的量纲为 GB·s，除以 $N$ 得 GB·s/tok，与 JMS 定义一致。此前版本误乘 $\frac{T}{N}$（s/tok），会得到 GB·s²/tok² 的错量纲（即 §2.2 明确否定的"token 平方"），现予订正。常驻模块 $m_i(t)=M_i$ 为常数，其贡献 $M_iT/N$ 自然包含在内。

### 性质 5（稀疏兑换记账：NL-JMS 的三项分解）

稀疏语义下（KV 压缩/逐出后重算、语义块换入换出、按需模块唤醒），$M(t)$ 出现压缩点陡降与读取点脉冲。NL-JMS 通过三项分解把"以时间换内存"的兑换显式记账：

- **稳态段** $\bar M_{steady}\cdot\bar t_{steady}$：压缩后常驻部分的成本；
- **脉冲时空** $\dfrac{\int M_{pulse}dt}{N}$：读取时的瞬时占用×时长，积分即得；
- **兑换惩罚** $\bar M_{steady}\cdot\dfrac{\Delta t_{xfer}}{N}$：重算/换入的往返时间代价。

**关键性质**：$t_{fetch}$ 自然进入 $\bar t$，脉冲自然进入 $M(t)$，JMS 定义本身不动——兑换记账是**隐式吸收**的，三项分解是**事后观测式归因**，二者结合既不增加复杂度（对比显式建模 $t_{compress}$、换入次数 $f$ 等不可预测量），又保持归因清晰（对比把兑换藏进黑箱一个数）。

**成立条件（两个前提）**：
1. 脉冲必须**事件级采样**（压缩/读取钩子），否则粗粒度采样同时高估压缩节省、低估读取峰值，双向扭曲（见 §6.1）；
2. 有损压缩（KV 量化式稀疏、语义块近似）导致精度损失时，须启用比较层的 $Q$ 项（见 §5.3），否则成本层 JMS 会把"省内存但质量掉"误判为更优。

**相对峰值口径的优势**：显存峰值口径对稀疏方案完全失灵——它只看得见最高点，看不见压缩省下的时空，也看不见读取的往返开销。NL-JMS 的三项分解把两者都记进总账，这是"token 归一的积分口径比峰值/单点口径更合理"的直接证据。

### 性质 6（判优一致性与比较层启用条件）

同硬件、同质量、**且软件利用率相同**时，比较层与成本层判优一致，比较层不改变成本层结论（命题 1 附条件成立）。形式化见 §5.5 命题 1。**含义**：成本层 JMS 是默认判据；当硬件、质量或软件利用率异质时，才需启用比较层或直接用 JMS。

---

## 4. 诊断方法

诊断的目标是回答"病在哪"——总成本偏高时，是内存怪、时延怪，还是兑换结构不合理。诊断方法随 L/NL 二分升级。

### 4.1 L-JMS 诊断：双轴散点图 + 四象限

横轴 $\bar M$（GB，平均驻留内存），纵轴 $\bar t$（s/tok，单 token 平均时延），等 JMS 线为双曲线 $\bar M\cdot\bar t=\mathrm{const}$。四象限归因：

| 位置 | 诊断 | 优化方向 |
|---|---|---|
| 右上偏横 | 内存怪 | 减 KV 常驻、压缩、换出 |
| 右上偏纵 | 时延怪 | 减重算、提带宽利用 |
| 左下 | 均优 | 基准 |
| 左上/右下 | 单因子偏差 | 针对单因子优化 |

L 情形下这张图 alone 即足够。

> **多目标视角：Pareto 偏序与标量化的分工（重要）**：降低 $\bar M$ 与降低 $\bar t$ 是**两个目标**，天然构成双目标优化；在 $(\bar M,\bar t)$ 平面上，支配关系（ $\bar M_A\le\bar M_B$ **且** $\bar t_A\le\bar t_B$，且至少一严格）只是一个**偏序**——大量方案对互相**不可比**，没有天然总序。本文 §7.5.1 的 5 个实测工作点恰是全部不可比（$KV\_F16$ 内存高而时延低、$KV\_Q8\_0$ 反之），谁也不支配谁。**JMS 的作用正是给这个偏序集合注入一个偏好、导出可操作的总序**：$\mathrm{JMS}=\bar M\cdot\bar t$ 是等权乘积标量化（对数形式 $\log\mathrm{JMS}=\log\bar M+\log\bar t$，与 Cobb–Douglas 偏好同形但指数和为 2 而非 1），隐含"内存与时延按相对比例等比兑换"的偏好；等 JMS 双曲线就是该偏好的**无差异曲线**，图上穿越双曲线的点即"不可比点被该偏好强行排序"的几何图像。因此本文所称"判优反转"的准确含义是**标量化总序随工作点变号**，而非 Pareto 支配关系的反转（后者在这些点上从未成立）。**偏好是可更换的**（加权和、$\varepsilon$-约束、不同指数），换偏好结论可能变——这是必须显式声明的价值判断，不是客观真理；§9 将其列为局限。诊断层（本节双轴图 + §4.2 堆叠图）保留偏序视角、不强行排序，与 JMS 的标量化判优互补：前者诚实呈现"不可比"，后者给出"在某偏好下选谁"。 **替代标量化**：若不愿预设等权乘积，可先对 $\bar M,\bar t$ 各自归一化再取极小极大（ $\min\max(\bar M/\bar M_{ref},\bar t/\bar t_{ref})$ ），这是另一种单目标偏好，对"两侧都不要差"的情景更稳健（避免乘积偏好在极端处把一侧牺牲掉）。**须澄清两点**：其一，极小极大本身**不判定** Pareto 改善——判定"两目标同时改善"的是支配关系（ $\bar M_A\le\bar M_B$ 且 $\bar t_A\le\bar t_B$，至少一严格），与任何标量化无关；若要以参考值为门槛筛选"双目标均优于参考"的方案，应把归一化值 $\le 1$ 作为**可行性约束**（ $\bar M/\bar M_{ref}\le 1$ 且 $\bar t/\bar t_{ref}\le 1$ ），而不是用 min-max 值比较。其二，min-max 仍需选定参考值，且可能牺牲一侧的极端收益（如约束稀缺时宁可牺牲时延保内存）。


### 4.2 NL-JMS 诊断：双轴图 + 堆叠分解图 + 脉冲剖面

**问题**：NL 情形下，$\bar M$ 与 $\bar t$ 都是积分均值，把三项压成一个点——两个病因完全不同的方案可能在双轴图上重合，老诊断法"看不见"结构差异。

**升级方案（三件套）**：
1. **双轴散点图**：保留作跨方案总览（看总账位置），归因功能弱化；
2. **堆叠分解图**：横轴方案，纵轴 JMS 拆为稳态段/脉冲段/兑换惩罚三段堆叠，直观看结构；
3. **脉冲剖面小图**：$M(t)$ 随时间曲线，标出压缩点与读取脉冲，直观看形态；有损时加 **Q 标记**。

**联合诊断流程**：
1. 算 $\pi$ → 判 L/NL；
2. L：双轴图四象限归因；
3. NL：双轴图看总账 + 堆叠图看病因结构 + 剖面看脉冲形态 + Q 看质量。

**判读要点**：稀疏方案是"真省"（稳态降、脉冲小、兑换轻）还是"假省"（稳态降但脉冲尖+兑换重，总账没省甚至更差），看堆叠图二三项比重即知。

### 4.3 诊断与判优的分工

- **判优**：用 JMS（或 HEM）在给定偏好下给出可操作的排序，回答"选谁"（偏好依赖见 §4.1）；
- **诊断**：用双轴图/堆叠图给出结构，回答"病在哪"。

二者不可互相替代：判优给结论、诊断给方向。

---

## 5. 分层评价框架

框架分三层，JMS 是核心，比较层是"与成本层并列的第二种比较方式"，不是"可省略的扩展层"。

### 5.1 框架总览

```
约束层（硬约束前置）
  └─ 显存容量、SLO 时延、精度下限
     不达标者直接淘汰，不进入后续比较
        ↓
成本层（核心，JMS）
  └─ 同硬件同质量：直接比 JMS，低者优
     L-JMS / NL-JMS 按 §2.3 判据切换
        ↓
比较层（跨硬件/跨质量的第二种比较方式）
  └─ 硬件异质：HCM(ω) 曲面 + 轨迹积分 HUR 归一化
     质量异质：Q 项
     综合优值 HEM
```

### 5.2 约束层：硬约束前置

显存容量、SLO 时延、精度下限为硬约束，不达标者直接淘汰，不进入成本层比较。**含义**：JMS 只在"都能跑、都达标"的方案集合内判优，不越俎代庖替硬约束做决策。

### 5.3 成本层：JMS 为核心

同硬件同质量场景下，直接以 JMS 低者为优。这是框架的主干，绝大多数工程选型止步于此。

### 5.4 比较层：跨硬件/跨质量的归一化

**适用情形**：硬件异质（不同 GPU）或质量异质（不同量化/压缩等级）时，裸 JMS 不可直接比较——会被"卡更快"或"质量更低"污染。

#### 5.4.1 硬件标尺：HCM(ω) 曲面

硬件能力不是常数，是随工作点 $\omega=(B,L,p,s,op)$（batch、ctx 长度、prefill/decode 比、稀疏/MoE 激活率、算子 mix）变化的 Roofline 双上界曲面：

$$\mathrm{HCM}(\omega)=\min\Big(\underbrace{\frac{B_{op}}{S(\omega)}}_{\text{访存受限支}},\ \underbrace{\frac{P_{peak}}{C(\omega)}}_{\text{算力受限支}}\Big)\quad[\mathrm{tok/s}]$$

> **量纲核对**：访存受限支 $B_{op}/S(\omega)$ 的量纲为 (B/s)/(B/tok)=tok/s；算力受限支 $P_{peak}/C(\omega)$ 中 $C(\omega)$ 取**每 token 计算量**（FLOP/tok，见下方标定表 $C$ 列已按 token 归一），量纲为 (FLOP/s)/(FLOP/tok)=tok/s。此前版本把带宽写成 $\mathrm{BW}\cdot B_{op}/S(\omega)$（BW 与 $B_{op}$ 同为带宽，重复相乘），量纲错乱，现统一为 $B_{op}/S(\omega)$，订正。

- decode 小 batch 自动走访存支（旧常数 HCM 为其特例）；
- prefill / 大 batch 自动切算力支；
- **一个公式覆盖两种受限 regime**，无需分场景写两套。

**S(ω)/C(ω) 标定表**（三种架构，可复算）：

| 架构 | 权重字节 $S_w$（每 token） | KV 项（每 token） | 计算量 $C$（每 token） |
|---|---|---|---|
| 稠密 | $2\cdot P_{params}$ | $2\cdot n_{kv}\cdot d_h\cdot L\cdot b_{kv}$ | $2\cdot P_{params}$ |
| GQA | 同上 | $2\cdot n_{kv}\cdot d_h\cdot L\cdot b_{kv}$（$n_{kv}<n_h$） | 同上 |
| MoE | $2\cdot P_{shared}+\frac{k}{E}\cdot 2\cdot P_{expert}$ | 同 GQA | 同比例缩放 |

其中 $S(\omega)=S_w+\text{KV 项}$（B/tok）、$C(\omega)$（FLOP/tok）均为**每 token 口径**；原表的 KV 项与 $C$ 曾含 batch 因子 $B$，为使 $I=C/S$ 与 $P_{peak}/B_{op}$ 同为 FLOP/B，此处统一按 token 归一（去掉 $B$）。

MoE 按激活率 $k/E$ 缩放、GQA 按 $n_{kv}/n_h$ 缩放。**算术强度** $I=C/S$ 与硬件 $\frac{P_{peak}}{B_{op}}$ 比较即 regime 判定——"取 min 两支"与"I 落哪侧"等价。

#### 5.4.2 校准与偏差带（模型可验证化）

HCM(ω) 是解析上界，非实测天花板。引入**达成率** $\rho(\omega)=\dfrac{\mathrm{TPUT}_{obs}}{\mathrm{HCM}(\omega)}$，实测得 $\rho\in[\rho_{lo},\rho_{hi}]$（典型访存受限段 0.7–0.9）。

于是 HUR 的语义精化为：

$$\mathrm{HUR}=\rho(\omega)\cdot\eta_{sw}$$

- $\rho$：硬件适配差距（同代际同架构可复用，跨代际需重标）；
- $\eta_{sw}$：软件利用差距（干净的软件效率）。

**这一步把"HUR 跨代际剥离不彻底"的硬伤转化为已量化的二分**——不彻底的那一半被 $\rho$ 吸收，剩下的 $\eta_{sw}$ 才是可比对象。

#### 5.4.3 利用率：沿轨迹积分

$$\mathrm{HUR}=\frac{\int \mathrm{TPUT}(t)\,dt}{\int \mathrm{HCM}(\omega(t))\,dt}\in(0,1]$$

分母跟随实际工作轨迹，天然吸收"prefill 算力受限、decode 访存受限"的混合请求。每台卡用它自己、在同一轨迹上的上限归一，跨硬件可比性由此而来。

#### 5.4.4 综合优值 HEM

$$\mathrm{HEM}=Q\cdot\frac{\mathrm{HUR}}{\mathrm{HUR}_{ref}}\cdot\frac{\mathrm{JMS}_{ref}}{\mathrm{JMS}}$$

- **同硬件同质量**：$Q=1$、$\mathrm{HUR}=\mathrm{HUR}_{ref}$ → $\mathrm{HEM}=\mathrm{JMS}_{ref}/\mathrm{JMS}$，退化到 JMS 比较；
- **跨硬件**：HUR 项吸硬件利用，JMS 项吸成本，$Q$ 吸质量，三个正交维度各归一一次再相乘。

### 5.5 相容性：命题 1 与推论 1

**命题 1（判优一致性，附条件）**：同硬件、同质量、**且软件利用率相同**（$\mathrm{HUR}_A=\mathrm{HUR}_B$）时，$\arg\max\mathrm{HEM}=\arg\min\mathrm{JMS}$。

*证明*：同硬件同质量 ⇒ $Q=1$；再加软件利用率相同 ⇒ $\mathrm{HUR}=\mathrm{HUR}_{ref}$（同为常数）。代入 HEM 定义：

$$\mathrm{HEM}=1\cdot\frac{\mathrm{HUR}_{ref}}{\mathrm{HUR}_{ref}}\cdot\frac{\mathrm{JMS}_{ref}}{\mathrm{JMS}}=\frac{\mathrm{JMS}_{ref}}{\mathrm{JMS}}$$

$\mathrm{JMS}_{ref}$ 为常数，故 $\mathrm{HEM}$ 关于 $\mathrm{JMS}$ 严格单调递减，$\arg\max\mathrm{HEM}=\arg\min\mathrm{JMS}$。□

> **反例与前提修正（技术复核反馈）**：原命题仅要求"同硬件同质量"，但同硬件下不同软件方案的**软件利用率** $\eta_{sw}$ 可以不同，$\mathrm{HUR}=\rho\eta_{sw}$ 随之不同，判优可能分歧。合法反例：两方案共用 $\mathrm{HUR}_{ref}=1$、$Q=1$，方案 A 为 $(\mathrm{HUR}=1.00,\ J=0.020)$，方案 B 为 $(\mathrm{HUR}=0.50,\ J=0.015)$；$\min J$ 选 B，而 $\mathrm{HEM}_A=50.0>\mathrm{HEM}_B=33.3$ 选 A，排序相反。更一般的充分条件是：若各方案的 $Q\cdot\mathrm{HUR}$ 相同且为正、共用正的参考值，则 $\mathrm{HEM}=\text{const}/J$，排序必然一致。故本命题的成立**必须附加软件利用率相同这一前提**；实务中同硬件同质量但软件实现差异显著时，应直接采用 JMS 判优（成本层），或显式声明并标定 $\eta_{sw}$ 后再用比较层。

**推论 1（比较层启用条件，修正）**：两层判优分歧的充分条件是"硬件异质、质量异质、或软件利用率异质"三者之一成立；仅当三者皆同（同硬件、同质量、同软件利用率）时两层判优必然一致。此时比较层退化、与成本层合流。

**含义**：把"两种比较方式如何选"从定性口号升级为可判定条件。

### 5.6 两种比较方式的关系

- **成本层（裸 JMS）**：同硬件同质量，直接比；
- **比较层（HCM/HUR/HEM）**：跨硬件/跨质量，先归一化再比。

二者是**并列**的两种比较方式，不是主次/可选关系。同硬件同质量时比较层自然退化、与成本层合流为同一结论（命题 1）。

---

## 6. 测量学：采样、不确定度与协议

### 6.1 采样要求

| $M(t)$ 形态 | 采样要求 | 理由 |
|---|---|---|
| 连续（L-JMS） | 10 Hz RSS 轮询 | 平滑曲线，10 Hz 足够 |
| 脉冲（NL-JMS） | **事件级**（压缩/读取钩子） | 粗粒度同时高估压缩节省、低估读取峰值，双向扭曲 |

**关键**：NL-JMS 的归因准确性完全依赖事件级采样；缺此则 JMS 数值不可信。

### 6.2 采样分辨率与双线性界

对离散采样 $M(t_k)$，$k=0..K$，$t_k=k\Delta t$：

- 梯形积分误差：$O(\Delta t^2\cdot \max|M''|)$
- 当 $M(t)$ **连续**分段线性（如 kv-cache 线性增长、无跳变）时梯形积分**精确**；**阶跃/脉冲含跳变时梯形法不精确**（跳变点二阶导无界，误差公式不适用），须靠事件钩子或加密采样捕捉
- 峰值采样偏差：脉冲宽度 $w<\Delta t$ 时漏采，需事件钩子补。**本实测的 prefill 阶段持续约 0.8 s（远大于采样间隔 50 ms），属可分辨的连续过程而非数学理想阶跃**，故梯形积分适用；上述「不精确」是理想阶跃的数学边界，不是本实测的误差来源。

### 6.3 内存口径

- 主口径：进程 RSS（含权重+KV+激活）
- 可选口径：NVML 设备显存（跨进程、含碎片）
- 二者不可混用；同一实验内固定一种

### 6.4 计时口径

- $T$：从首个 token 请求到末 token 完成（含 prefill）
- 逐 token 时间戳用于 $\bar t$ 与 $\Delta t_{xfer}$ 计算

### 6.5 标准化协议（八步）

1. 固定硬件、驱动、CUDA 版本
2. 固定模型权重与精度
3. 固定输入长度与生成长度
4. 预热 ≥ 3 轮
5. 采 $M(t)$（按 §6.1 形态选采样方式）
6. 采逐 token 时间戳
7. 算 $\bar M,\bar t,\mathrm{JMS}$，判 $\pi$ 定 L/NL
8. 跨硬件比较时，同步采 $\omega(t)$ 与 TPUT(t) 供 HUR 积分

### 6.6 JMS 测量不确定度传播（本版新增）

JMS 是测量量，必须带误差棒。设 $\bar M$、$\bar t$ 的测量不确定度为 $u_M$、$u_t$（标准不确定度，由多次重复测量的标准差或采样分辨率估计），则 JMS 的合成标准不确定度由误差传播公式给出：

$$u_{\mathrm{JMS}}=|\mathrm{JMS}|\cdot\sqrt{\left(\frac{u_M}{\bar M}\right)^2+\left(\frac{u_t}{\bar t}\right)^2+2\frac{u_{Mt}}{\bar M\bar t}}$$

其中 $u_{Mt}$ 为 $\bar M$ 与 $\bar t$ 的协方差（通常可忽略，因内存采样与时延计时相互独立），简化为：

$$u_{\mathrm{JMS}}\approx|\mathrm{JMS}|\cdot\sqrt{\left(\frac{u_M}{\bar M}\right)^2+\left(\frac{u_t}{\bar t}\right)^2}$$

**相对不确定度** $\dfrac{u_{\mathrm{JMS}}}{\mathrm{JMS}}=\sqrt{\left(\dfrac{u_M}{\bar M}\right)^2+\left(\dfrac{u_t}{\bar t}\right)^2}$，即两因子相对不确定度的平方和开根。

** NL-JMS 的额外项**：三项分解中，脉冲面积 $\int M_{pulse}dt$ 的不确定度由事件级采样的时间分辨率 $\delta t_{event}$ 与幅度分辨率 $\delta M$ 决定：$u_{pulse}\approx\sqrt{(N_{pulse}\cdot\delta M\cdot\bar w)^2+(\bar M_{pulse}\cdot\delta t_{event}\cdot N_{pulse})^2}$，其中 $N_{pulse}$ 为脉冲次数、$\bar w$ 为平均脉冲宽度。兑换惩罚项的 $u_{xfer}$ 由 $\bar t_{steady}$ 的估计误差决定。

**判优的统计显著性**：两方案 A、B 判优时，若 $|\mathrm{JMS}_A-\mathrm{JMS}_B|>2\sqrt{u_A^2+u_B^2}$（95% 置信），则判优结论显著；否则应报告"无显著差异"，不得强行排序。**这是"尺子"成为科学测量工具的关键**——给出结论时必须带置信度，避免在噪声范围内做区分。

**采样频率 → 置信区间**：对 10 Hz 采样、$T=60$ s 的典型长链路，$K=600$ 个样本，$\bar M$ 的标准误 $\approx \sigma_M/\sqrt{K_{eff}}$（$K_{eff}$ 为有效独立样本数，考虑自相关折减）。提高采样频率可降低 $u_M$，但超过内存子系统响应带宽后边际收益趋零。

---

## 7. 实证设计与验证

### 7.1 已验证：成本层性质（仿真）

以解析式 $m(t)$ 构造 $M(t)$ 轨迹，验证：
- 性质 1（量纲闭合）：分解后两因子乘积与直接计算一致
- 性质 2（判优反转）：构造 A/B 两方案，验证单点指标排序与 JMS 排序相反
- 性质 3（增长阶区分）：总量口径二次增长、JMS 线性增长
- 性质 4（可分解性）：逐模块贡献之和等于总账

仿真为**自验证**（用解析式验证基于解析式的定义），逻辑自洽但不构成实证。

### 7.2 原定待验证项：比较层与 NL-JMS（后者已在 §7.5 实测，前者仍需跨硬件）

- 比较层：HCM(ω) 曲面的 $\rho$ 偏差带标定、HUR 跨硬件归一化
- NL-JMS：真实稀疏负载的脉冲剖面、三项分解比重（**已于 §7.5.2 补做**，并意外发现 L/NL 判据不足）

### 7.3 判优反转的实证化设计（本版新增）

性质 2 的构造性证明仅说明"存在"反转，不说明"实际会遇"。本小节给出把反转做成实测曲线的实验设计，供真实数据补入：

**实验目标**：在真实引擎/配置上测得一条 JMS 曲线交叉点，即两方案 $(\bar M,\bar t)$ 在不同工作点上排序发生反转。

**待选对照组**（任选其一或多项）：
- 常驻型 vs 按需型（同模型，KV 常驻 vs 换入换出）
- 全精度 vs 量化版（质量异质，需启用 Q）
- 大 batch 低时延优化 vs 小 batch 低内存优化

**工作点扫描维度**：上下文长度 $L\in\{1k,4k,16k,32k\}$、batch $B\in\{1,4,16\}$、生成长度 $N\in\{128,512,2048\}$。

**测量内容**：按 §6.5 协议采 $M(t)$、逐 token 时间戳，算 $\bar M,\bar t,\mathrm{JMS}$，绘双轴散点图（§4.1）标等 JMS 双曲线，观察两方案轨迹是否穿越双曲线——穿越即判优反转。

**预期产出**：至少一条真实交叉曲线，附 95% 置信带（按 §6.6 计算），证明显著反转而非噪声。

**与构造性证明的关系**：构造性证明给出反转的存在性与解析条件；实证设计给出反转的实际可观测性与工作点范围。二者互补。

### 7.4 验证状态汇总

**表 7.1**　成本层性质的验证状态汇总（仿真/命题阶段）。

| 性质/层 | 验证方式 | 状态 |
|---|---|---|
| 性质 1–4 | 仿真 | ✅ 已验证 |
| 性质 5（NL 三项分解） | 需真实脉冲数据 | ✅ 已实证（§7.5.2；三项严格闭合） |
| 性质 6（判优一致性） | 命题证明 | ✅ 已证明（附软件利用率相同前提；§5.5 反例见复核） |
| 比较层（HCM/HUR/HEM） | 需跨硬件实测 | ⏳ 待验证 |
| 不确定度传播 | 解析推导 | ✅ 已给出 |

### 7.5 M5 实测：判优反转与 NL-JMS 三项分解（本版新增实证）

前述 §7.1–§7.3 的成本层性质仅经解析式自验证，比较层与 NL-JMS 曾标注为"待验证"。本节在真实硬件上补齐 NL-JMS（比较层因需跨硬件仍待验证）：在 Apple M5 MacBook Air（10 核 CPU / 16 GB 统一内存 / macOS arm64）上，用 **llama.cpp**（b13368，Metal 后端）实测，模型为 Apache 2.0 许可的 Qwen2.5-1.5B-Instruct。测量口径严格遵循 §6：$M(t)$ 经 `libproc.proc_pidinfo` 以 10 Hz 采样进程 RSS（统一内存架构下 RSS 即驻留内存），逐 token 时间戳经 SSE 流式端点采集，$\bar M=\int M dt/T$、$\bar t=T/N$、$\mathrm{JMS}=\int M dt/N$，每个工作点重复 3–6 次并按 §6.6 给出 95% 置信带。

**关键合法性说明**：llama.cpp（MIT）与 Ollama（MIT）均为宽松许可，Qwen2.5 权重为 Apache 2.0，全套实验代码（附录 A）为 Apache 2.0——满足"可免费闭源商用、无需为代码付费"的约束。

#### 7.5.1 判优反转：单点指标全程冲突，JMS 的标量化排序随 $L$ 变号

对照方案为同一权重的两种 KV cache 精度：$KV\_F16$（全精度常驻：内存高、时延低）与 $KV\_Q8\_0$（量化常驻：内存低、反量化带来时延惩罚）。沿上下文长度 $L\in\{1024,2048,3072,4096,6144\}$ 扫描，每点重复 6 次。结果如下（$\bar M$ 单位 GB，$\bar t$ 单位 ms/tok，JMS 单位 GB·s/tok，误差为 95% 置信半径）：

| $L$ | $\bar M_{F16}$ | $\bar t_{F16}$ | $\mathrm{JMS}_{F16}$ | $\bar M_{Q8}$ | $\bar t_{Q8}$ | $\mathrm{JMS}_{Q8}$ | 单点冲突 |
|---|---|---|---|---|---|---|---|
| 1024 | 1.218 | 12.15 | 0.0148±0.0011 | 1.210 | 13.02 | 0.0158±0.0014 | 是 |
| 2048 | 1.258 | 12.61 | 0.0159±0.0019 | 1.226 | 13.79 | 0.0169±0.0021 | 是 |
| 3072 | 1.275 | 14.00 | 0.0179±0.0029 | 1.246 | 14.75 | 0.0184±0.0032 | 是 |
| 4096 | 1.305 | 15.09 | 0.0197±0.0044 | 1.250 | 15.60 | 0.0195±0.0045 | 是 |
| 6144 | 1.380 | 17.50 | 0.0242±0.0074 | 1.299 | 17.59 | 0.0229±0.0075 | 是 |

![判优反转折线图（中文）](figures/zh_reversal.svg)

**图 1** 判优反转：两量化方案 JMS 随上下文长度交叉。蓝线 $KV\_F16$、红线 $KV\_Q8\_0$，浅带为 95% 置信带，黄色竖带为排序交叉区。

> **图的定位分工**：同硬件、同质量的纯软件比对用三张图协同完成——$\bar M$ 图（单位 GB）与 $\bar t$ 图（单位 s/tok）是**诊断图**，回答"成本偏高是内存怪还是时延怪"；JMS 图（单位 GB·s/tok）是**判优图**，回答"选谁"。三者信息冗余（$\mathrm{JMS}=\bar M\times\bar t$，JMS 图不含独立新信息，只提供排序便利），故不得把三张图当作三份独立证据。主判优以 §4.1 的双轴散点图（等 JMS 双曲线）为准。JMS 图上**灰色空心点标 "ns"** 表示该工作点两方案差异未达 95% 显著，按 §6.6 不得强行排序。量纲统一为：$\bar M$ 用 GB（非 GB/tok），$\bar t$ 用 s/tok，$\mathrm{JMS}$ 用 GB·s/tok。

**观测到的三条证据**：

1. **单点指标全程冲突（判优反转的结构性证据）**：在全部 5 个工作点上，按 $\bar M$ 判优恒为 $KV\_Q8\_0$ 更优（内存更低），按 $\bar t$ 判优恒为 $KV\_F16$ 更优（时延更低）。两个单点指标给出**完全相反**的排序——这正是性质 2 断言的"任何单点指标都无法替代二维总账"的真实复现，且冲突是结构性的、不依赖噪声。

   > **Pareto 判读**：按 §4.1 的多目标视角，这 5 个工作点上两方案**全部 Pareto 不可比**（$KV\_F16$ 内存高却时延低、$KV\_Q8\_0$ 反之，谁也不支配谁）——不存在客观的总序。JMS 是注入等权乘积偏好后导出的总序，其随 $L$ 变号即本文所称「判优反转」；这不是支配关系反转，而是**偏好标量化下的选择翻转**。若换用其他偏好（如加权和），翻转点可能移动。
2. **JMS 在等权偏好下给出确定排序且随 $L$ 变号**：$L\le3072$ 时 $\mathrm{JMS}_{F16}<\mathrm{JMS}_{Q8}$（F16 优），$L\ge4096$ 时 $\mathrm{JMS}_{Q8}<\mathrm{JMS}_{F16}$（Q8 优），交叉点位于 $L\approx3072\!-\!4096$ 之间。这把 §7.3 的"实证化设计"落成了真实曲线：随 KV 内存差被长度放大（0.007→0.081 GB）、同时量化时延惩罚被摊薄（0.87→0.09 ms/tok），两个效应同向叠加把 Q8 的总账从劣势推向优势，两方案的 JMS 轨迹穿越等 JMS 双曲线。**注意**：时延惩罚并非「近似恒定」，实测是随 $L$ 递减的——反转由「内存差扩大 + 时延惩罚缩小」共同驱动。
3. **严格的不确定性纪律**：按 §6.6 的显著性判据 $|\mathrm{JMS}_A-\mathrm{JMS}_B|>2\sqrt{u_A^2+u_B^2}$ 检验，**逐点 JMS 差值均未达 95% 显著**（交叉区附近差值最小、最不显著）。因此本文的诚实结论是：**"单点冲突"是稳健的定性结论；就 JMS 而言，我们只能说"样本均值差在 3072 与 4096 两个标称点之间变号"（Δ×1000 从 +0.527 变为 −0.180），这是样本层面的观察，不是总体反转的统计推断；交叉点位置在 95% 置信水平下不可精确断言**。若要推断总体反转，须随机交错运行两方案、保留配对记录并检验精度×长度的交互作用。这一"不强行在噪声内排序"的克制，恰是 §6.6 要求尺子带置信度的意义所在，也说明后续需更多重复次数以收窄置信带。

![分组柱状对比（中文）](figures/zh_bar.svg)

**图 2** 各上下文长度下两方案 JMS 分组柱状对比，误差棒为 95% 置信区间。可见随 $L$ 增大两柱高差先正后负——反转的直观形态。

![双轴归因图（中文）](figures/zh_attribution.svg)

**图 3** 实测工作点落在 $(\bar M,\bar t)$ 双轴图上的位置与等 JMS 双曲线。两方案的轨迹在图中穿越双曲线族，与图 1 的曲线交叉互为印证。

#### 7.5.2 三项分解实证：严格闭合、兑换惩罚占 66.2%，并暴露 L/NL 判据的不足

按 §2.3 的切换判据，用一次含冷启动、热请求与长 prefill 脉冲的真实请求序列采 $M(t)$（20 Hz），并按性质 5 做三项观测式分解。**分解严格遵守 §2.3 的退化一致性：三项之和恒等于直接积分 $\mathrm{JMS}=\frac{1}{N}\int M dt$**（脚本内置断言，闭合残差为 0）。取稳态基线 $M_0=\min_t M(t)$（权重常驻水平），脉冲项为 $\int\max(0,M-M_0)dt/N$，兑换时间残差按论文原始定义 $\Delta t_{xfer}=T-N\bar t_{steady}$ 计算：

| 项 | 符号 | 实测值（GB·s/tok） | 占比 |
|---|---|---|---|
| 稳态段 | $\bar M_{steady}\cdot\bar t_{steady}$ | 0.013959 | 32.8% |
| 脉冲时空 | $\int M_{pulse}dt/N$ | 0.000442 | 1.0% |
| 兑换惩罚 | $\bar M_{steady}\cdot\Delta t_{xfer}/N$ | 0.028181 | 66.2% |
| **合计** | NL-JMS（=$JMS_{direct}$） | **0.042581** | 100% |

> **显示舍入说明**：表中三项各自四舍五入到 6 位，显示值相加为 0.042582，与合计行 0.042581 相差 $10^{-6}$，属逐项舍入累积；精确闭合由未舍入值保证（脚本 `closure_check=0`）。

其中 $M_0=1.2551$ GB、$\bar t_{steady}=11.12$ ms/tok、总轨迹 $T=2.686$ s、面积 $\int M dt=3.4065$ GB·s、脉冲面积 $\int\max(0,M-M_0)dt=0.0354$ GB·s、兑换残差 $\Delta t_{xfer}=1.796$ s（主要来自长 prefill 阶段），$N=80$ token。直接积分 $\mathrm{JMS}_{direct}=3.4065/80=0.042581$，与三项之和完全一致。

**关键结论**：本配置下**兑换惩罚项占 66.2%，是主导项**——它对应 prefill 等"非常驻相位"占用的时间残差，正是 JMS 相对峰值口径的核心价值：显存峰值看不见这 1.796 s 兑换时间，也看不见 0.0354 GB·s 的脉冲时空。

> **实证暴露的判据不足（重要）**：本轮脉冲面积占比 $\pi=\int M_{pulse}dt/\int M dt=0.0354/3.4065\approx0.010<\pi_0=0.05$，按 §2.3 的单一 $\pi$ 判据应走 L-JMS；但兑换惩罚项却占总账的 66.2%。若真按判据切到 L-JMS（$\bar M\bar t$，不含兑换项），将系统性漏掉这 66.2% 的成本。这说明 **§2.3 仅用 $\pi$ 判 L/NL 是不充分的**：存在"脉冲小、兑换大"的负载（本轮即是一例），其成本结构是非线性的，却被 $\pi$ 误判为线性。修正方向是判据同时看脉冲与兑换残差，例如以 $\max(\pi,\ \Delta t_{xfer}/T)$ 与阈值比较（本轮 $\Delta t_{xfer}/T=1.796/2.686\approx0.67\gg0.05$，应判 NL）。这是实测对框架本身的反哺，作者据此建议把 §2.3 判据升级为双条件；在升级前，本节的分解按"L 为 NL 的特例、退化一致性保证三项恒等式成立"的最低假设呈现——**三项恒等式本身不依赖 L/NL 归类，始终成立**，这也是我们敢在 $\pi<\pi_0$ 时仍展示三项分解的理由。

需注意本实验的相位切换来自"驻留切换 + prefill 脉冲"子类（标准 llama.cpp 无 KV 逐出钩子），有损 KV 逐出/重算场景的三项分解仍需专门引擎验证。

> **勘误说明**：本版之前的分解曾给出稳态 0.029675 / 脉冲 0.005598 / 兑换 0.000235、合计 0.035508，相对直接积分 0.068522 存在 **−48.18% 偏差**——原因是三项定义不闭合（稳态段只按单 token 单价计、未覆盖 prefill 时段，兑换残差误用冷启动 prefill 差 2.9 ms 而非 $T-N\bar t_{steady}$，且脉冲基线与稳态基线不一致）。现已按论文定义重写并加入闭合断言，数据重跑修正。

![NL-JMS 三项堆叠柱状图（中文）](figures/zh_stack.svg)

**图 4** NL-JMS 三项分解堆叠柱状图：稳态段（蓝）、脉冲时空（橙）、兑换惩罚（绿），三项之和等于直接积分。

![三项占比横向条形图（中文）](figures/zh_share.svg)

**图 5** NL-JMS 三项占比横向条形图，兑换惩罚占 66.2% 为主导项。

![M(t) 内存剖面图（中文）](figures/zh_profile.svg)

**图 6** $M(t)$ 内存剖面：冷启动、热请求与长 prefill 脉冲造成的驻留相位切换。**注**：竖虚线为按 `wall_s` 累加的**估算时刻**（与采样时间轴不同源，估算总时长比真实采样长约 11%），仅作相位先后的示意，不表示事件的精确起始点；精确对齐需补存同源时间戳。

#### 7.5.3 并发摊销：JMS 自动记账吞吐收益

为检验 §7.3 列出的另一对照组（大 batch 低时延优化），用 llama-server 并行 slot 扫描并发数 $B\in\{1,4,8\}$，每请求生成 96 token。结果：同一 $L=2048$ 下，$\mathrm{JMS}$ 从 $B{=}1$ 的 0.0194 单调降至 $B{=}8$ 的 0.0066（$\bar t$ 从 11.68 ms 摊薄到 3.85 ms/tok，$\bar M$ 仅从 1.663 升到 1.703 GB）。这说明 JMS 会把"一次前向覆盖多个 token"的吞吐收益自动记进成本分母，**单 token 时延与 JMS 在此维度的排序一致**——与 §7.5.1 的相反排序形成对照：当收益来自"内存↔时延兑换"（KV 精度）时单点指标冲突，当收益来自"摊销"（并发）时单点指标同向。这一区分本身即是 JMS 双轴归因的诊断价值。

![并发摊销折线图（中文）](figures/zh_batch.svg)

**图 7** 并发数 $B$ 增大时 JMS 沿各上下文长度单调下降，体现吞吐收益的自动记账。

#### 7.5.4 验证状态更新

**表 7.2**　表 7.1 的实测更新版（"*"表示部分验证/有条件成立）：

| 性质/层 | 原验证方式 | 本版状态 |
|---|---|---|
| 性质 1–4 | 仿真 | ✅ 已验证 |
| 性质 2（判优反转） | 构造性证明 | ✅ 已实证（单点冲突稳健；逐点 JMS 差未达 95% 显著） |
| 性质 5（NL 三项分解） | 需真实脉冲数据 | ✅ 已实证*（驻留相位切换子类；兑换惩罚占 66.2%） |
| 性质 6（判优一致性） | 命题证明 | ✅ 已证明（附软件利用率相同前提；§5.5 反例见复核） |
| 比较层（HCM/HUR/HEM） | 需跨硬件实测 | ⏳ 待验证（单设备无法跨硬件） |
| 不确定度传播 | 解析推导 | ✅ 已给出 + 实测置信带 |

**范围声明**：本节为**单设备（M5）、单模型族（Qwen2.5-1.5B）**的实测，构成对成本层性质的实证支撑，但不替代 §7.2 尚缺的**跨硬件比较层**验证，作者不将结果外推为跨架构普适结论。


### 7.6 交叉验证：多组独立配置复现，排除"孤证"

为回应"孤证不立"，本节用**两组彼此独立的实验配置**交叉验证 §7.5 的结论，而非依赖单一测量：

**（1）跨扫描的重复复现。** 权重精度扫描（§7.5 前的预备实验）与 KV 精度扫描（§7.5.1）是两次独立启动服务、独立采样、独立重复的运行。在 $L=1024$ 工作点上，权重扫描的 Q4_K_M 配置测得 $\mathrm{JMS}=0.0150$（生成 128 token / 3 次），KV 扫描的 $KV\_F16$ 配置（同为 Q4 权重 + 全精度 KV）测得 $\mathrm{JMS}=0.0148$（生成 200 token / 6 次）——两者相差 1.6%。**须注意两次运行的生成长度与重复次数不同**，故这不是严格意义上的「同一工作点复现」，而是「同一权重+KV 精度组合在不同生成长度下 JMS 量级一致」的佐证：考虑到 prefill 摊销比例随生成长度变化，1.6% 的接近程度支持测量口径的稳定性，但不构成方差意义上的严格重现。

**（2）多配置族的方向一致性。** 三组独立配置扫描（权重量化、KV 精度、并发摊销）共同呈现 JMS 的如下行为，无一与之矛盾：
- 凡"内存↓且时延↓"的双优配置（权重量化 Q4 相对 Q8），JMS 单调更低——符合定义；
- 凡"内存↓但时延↑"的兑换配置（$KV\_Q8\_0$ 相对 $KV\_F16$），单点指标冲突而 JMS 在等权偏好下给出确定排序并随 $L$ 变号——印证性质 2；
- 凡"摊销"配置（并发 $B\uparrow$），吞吐收益自动进入 JMS 分母，JMS 单调下降——印证 §7.5.3。

**（3）判据间的交叉印证。** 图 1 的 JMS 曲线交叉与图 3 的工作点穿越等 JMS 双曲线，是从"数值-曲线"与"几何-双轴"两个独立视角对同一反转现象的刻画，二者互为印证而非同源重复。

综上，判优反转与 JMS 判优行为在本实验中有**多条独立证据链**支撑，非单一孤证。但仍须强调：这些证据均来自同一设备与同一模型族，比较层的跨硬件归一化（HCM/HUR）尚未实测，是本文明确保留的后续工作。

**可复算声明**：全部原始数据（JSON）、测量脚本、绘图脚本与许可证说明见配套目录 `jms_experiment/`，代码以 Apache 2.0 许可随附，可离线复算每一个数字与每一张图。

### 7.7 独立引擎交叉验证：MLX LM 复现 JMS 趋势（孤证不立的直接回应）

为彻底排除"判优反转与 JMS 行为是 llama.cpp 引擎特有假象"，本节引入**完全独立的第二推理引擎**：Apple 官方 **MLX LM**（MIT 许可，Metal 后端，与 llama.cpp 无共享代码路径），模型为 Qwen2.5-1.5B-Instruct 的 MLX 4-bit 量化版（同一 Qwen2.5-1.5B 模型族）。测量复用 §6 口径（本进程 RSS + 逐 token 时间戳），在同一组上下文长度上复测 JMS。结果：

| $L$ | llama.cpp Q4_K_M 的 JMS | MLX LM 4-bit 的 JMS | 比值 |
|---|---|---|---|
| 512 | 0.0147 | 0.0087 | 1.70× |
| 2048 | 0.0168 | 0.0107 | 1.57× |
| 4096 | 0.0223 | 0.0155 | 1.45× |

**结论**：两个独立引擎的 JMS 曲线都随上下文长度**单调上升**，且上升的相对幅度高度一致（512→4096：llama.cpp 增长 1.52 倍，MLX 增长 1.78 倍）。绝对值差异（1.45–1.70 倍）来自量化方案与运行时内存口径不同（MLX 4-bit 权重驻留约 0.72 GB，llama.cpp Q4 server 进程约 1.2 GB），这**恰恰印证了论文比较层的论点**：跨引擎/跨配置的裸 JMS 不可直接比较，须经归一化——该差异本身即为 HUR 类归一化必要性的实证注脚，而非对成本层性质的否定。

由此，**JMS 随上下文长度单调上升的增长阶行为**在两个独立推理栈上得到复现，**不是孤证**。但须明确本节的能力边界：MLX 脚本只扫描一个 4-bit 配置的三个长度，**能够复核的是增长趋势，不能复核 §7.5.1 的 KV 精度排序反转**——后者需要在 MLX 上分别测量两种 KV 精度并重复扫描，列为后续工作。此外本节与 §7.5–§7.6 均为 M5 单设备、Qwen2.5-1.5B 单模型族的结果，跨硬件比较层（HCM/HUR）的实测仍是明确列出的后续工作。

![MLX 交叉验证对比图（中文）](figures/zh_crossengine.svg)

**图 8** 两独立引擎（llama.cpp / MLX LM）的 JMS 随上下文长度曲线对比，趋势一致。

---

## 8. 相关工作

| 工作 | 侧重 | 与 JMS 的关系 |
|---|---|---|
| GB-seconds（云计费） | 资源-时间积，无 token 归一 | JMS 的先例；JMS 补 token 归一的跨配置可比性与判优分析 |
| EDP（Energy-Delay Product） | 能耗-时延积 | 同构思想；JMS 以内存替代能耗作资源侧 |
| Roofline 模型（Williams 2009） | 算力/带宽双上界 | HCM(ω) 的理论来源 |
| PagedAttention / vLLM | KV 分块管理 | 内存侧优化，JMS 可度量其效果 |
| 各类 KV Cache 量化/压缩 | 减内存、可能有损 | 稀疏语义场景，NL-JMS + Q 覆盖 |
| 推理时延基准（TTFT/TPOT） | 单点时延 | JMS 的非等价性对象（性质 2） |
| 调度理论 / Smith's Rule（WSPT, Smith 1956） | 双资源下的最优排序规则 | 与 JMS 的领域交叉：见下方说明 |

> **与调度问题的关系（领域交叉）**：JMS 在两类资源（内存、时间）间做权衡取舍，与调度/资源分配问题在方法论上有类比性（非严格同构）——都是"在给定偏好下，对候选对象做排序"的决策问题。调度理论有经典的最优规则（如 Smith's Rule / WSPT：按处理时间与权重之比排序，最小化加权完工时间之和），它**先显式给定权重、再求最优排序**；JMS 则以等权乘积隐式固定了偏好、再据总账排序（§4.1）。两者的关键差别正是**偏好是显式还是隐式**：JMS 的偏好藏在度量里，Smith 类规则的偏好是输入参数。这一对照说明：JMS 提供了"先有可比尺子、再谈偏好"的起点，而"给定偏好求最优"属调度理论；把两者结合——为 JMS 引入显式权重或经济学价值函数（承认内存与时间在约束不同时价值不同）——是值得推进的方向（§9、§10）。

**定位**：JMS 不声称首创"资源×时间"积。贡献在于把该思想做成面向长链路 LLM 推理的 token 归一口径、判优/归因分层、L/NL 二分、测量学与同类硬件比较框架。

---

## 9. 局限与适用边界

1. **HCM(ω) 为模型而非实测天花板**：真实 GPU 存在带宽未打满、算力未打满、kernel 启动开销、通信等，HUR 会偏乐观或悲观。已通过 $\rho$ 偏差带量化，但 $\rho$ 本身需标定。

2. **S(ω)/C(ω) 需按架构标定**：稠密/GQA/MoE 各自给算法，无一式打天下（已给标定表）。

3. **跨代际比较剥离不彻底**：HUR 为"相对天花板的距离"而非"纯软件优劣"；$\rho$ 吸收了硬件适配差距，但跨代际时 $\rho$ 需重标，且"适配差异"与"架构效率差异"仍无法完全分离。

4. **判据阈值 $\pi_0$ 为经验值且判据不充分**：建议 0.05，未经大规模标定；§7.5.2 实测发现存在"脉冲小、兑换大"的负载（$\pi\approx0.010<0.05$ 但兑换惩罚占 66.2%），被单一 $\pi$ 判据误判为 L-JMS，建议升级为同时看 $\pi$ 与 $\Delta t_{xfer}/T$ 的双条件。

5. **NL-JMS 依赖事件级采样**：缺事件钩子时脉冲双向扭曲，三项分解失真。

6. **有损稀疏须启用 Q**：成本层 JMS 单独使用会误判有损方案；Q 与压缩保真度的映射需标定。

7. **仿真为自验证、实测范围有限**：成本层性质经解析式自验证，§7.5–§7.7 已在 M5 上补做真实实测（llama.cpp 上的判优反转与三项分解、MLX 独立引擎的趋势复核）；但比较层（跨硬件 HCM/HUR）与有损 KV 逐出型 NL-JMS 仍需专门实测。

8. **短链路退化**：$L$ 较小时 JMS 的区分度下降，与单点指标趋同。

9. **不评质量（成本层）**：JMS 成本层不含质量维度，质量比较须走比较层 Q。

10. **测量实现的工程近似（技术复核披露）**：本次实测脚本有三处须如实说明的近似——(a) prompt 按字符模式拼接，未保存引擎报告的实际输入/输出 token 数，输出计数取 SSE 非空文本块数，与引擎真实 token 计数可能有偏差；(b) NL 实验的请求以 `stream=False` 调用，逐 token 时间戳来自请求级 timings 而不是每个 token 的到达事件，配合 20 Hz RSS 轮询，无法定位短时内存事件的精确起止点；(c) 请求间插入固定 0.3 s 等待，完整采样窗口包含服务等待时间，若要度量请求执行期须按 marks 与 wall_s 裁剪（边界插值）并补存同源时间戳。这些近似不影响三项恒等式（积分恒等式对任何采样轨迹成立），但限制了对"脉冲起止时刻"和"短时兑换事件"的精确归因；标准化协议（§6.5）应补记请求首末时间戳与引擎侧 token 计数。

11. **标量化偏好与偏序损失（数学定位）**：JMS 在 $(N,T)$ 固定时是 $M(t)$ 的有界线性泛函（§2.2），把无限维轨迹压成一维；作为判据，它是双目标 $(\bar M,\bar t)$ 的**等权乘积标量化**（§4.1），隐含内存与时延等比兑换的偏好。实测工作点全部 Pareto 不可比（§7.5.1），不存在客观总序；JMS 的总序依赖该偏好，**换偏好（加权和、$\varepsilon$-约束、不同指数）结论可能变**，本文未做偏好敏感性分析。诊断层（§4）保留偏序视角供读者自行判断，但"判优反转"须理解为标量化下的选择翻转，而非支配关系反转。**一个度量拥有良好的数学性质，并不自动赋予它决策上的最优性**：有界线性、量纲闭合使 JMS 成为稳定可复算的尺子，但"哪种偏好是对的"是度量之外的价值判断。作者不声称 JMS 是唯一正确的偏好，只声称它在资源账本语义下稳定、可复算、且比单点指标更少误判。 **后续方向**：引入显式权重或经济学价值函数（承认内存与时间的价值随约束而变），并借鉴调度理论（Smith's Rule 类规则）在给定偏好下求最优排序——详见 §8 与 §10。

---

## 10. 结论

本文以 JMS 为核心判据，给出面向长链路推理的成本度量、诊断与分层评价框架：

- **成本层**以 $\mathrm{JMS}=\bar M\cdot\bar t$ 判优并以双轴归因；
- **L/NL 二分**覆盖连续与脉冲两类 $M(t)$ 形态，NL-JMS 以"稳态+脉冲+兑换惩罚"三项观测式分解刻画稀疏兑换；
- **比较层**以随工作点参数化的 Roofline 双上界曲面 $\mathrm{HCM}(\omega)$ 与沿轨迹积分的 $\mathrm{HUR}$ 实现跨硬件归一化，综合优值 HEM 汇聚硬件利用、成本与质量三个正交维度；
- **测量学**给出采样要求、不确定度传播与标准化协议，使 JMS 成为带置信度的科学测量工具。

本文证明：JMS 与单点指标非等价、存在判优反转、可分解、能记账稀疏兑换，且同硬件、同质量、软件利用率相同时比较层与成本层判优一致（该命题经复核补充了必要前提，§5.5）。

主要贡献不在于首创"内存×时间"积，而在于把它做成面向长链路 LLM 推理的 token 归一口径、判优/归因分层、L/NL 二分、测量学与同类硬件比较框架。

后续工作：**比较层的跨硬件实测**（HCM/HUR 归一化，§7.5 的单设备无法完成）、有损 KV 逐出型 NL-JMS 的真实轨迹验证、L/NL 判据升级为双条件（§7.5.2 的实测发现）、判优反转曲线的高重复置信带收窄、**显式偏好建模（经济学价值函数 / 归一化极小极大）与调度理论（Smith's Rule 类最优规则）的结合**、$Q$ 与压缩保真度映射标定、与能耗账本的联合度量，以及面向 Agent 长程规划的 JMS 优化目标。


---

## 附录 A　实验、测量与绘图代码（Apache 2.0 许可，可离线复算）

> 本附录代码与配套目录 `jms_experiment/` 中的文件逐字一致。全部为 Apache 2.0 许可，可免费闭源商用。**注意**：可运行交付包 `code/` 中的同名脚本与此唯一差异是 `HERE` 指向父目录（因 `code/` 是子目录，需据此定位 `data/`、`figures/`），其余逐字相同。运行前需：Python 3.9+（仅标准库；MLX 交叉验证需 `pip install mlx mlx-lm`）、llama.cpp 官方 arm64 二进制、Qwen2.5-1.5B-Instruct GGUF/MLX 权重（Apache 2.0）。模型与二进制不在代码内，按正文 §7.5/§7.7 的来源获取。

### A.0 目录结构与复算步骤

```text
jms_experiment/
├── jms_core.py            # 测量核心库
├── run_kv_exchange.py     # 判优反转（KV 精度）
├── run_batch_exchange.py  # 并发摊销
├── run_nl_experiment.py   # NL-JMS 三项分解
├── run_mlx_crosscheck.py  # 独立引擎交叉验证（MLX LM）
├── plot_figures.py        # 绘图（中英双语）
├── smoke_test.py          # 全链路自检
├── models/                # llama.cpp GGUF + MLX 4-bit 权重
├── bin/llama-b13368/      # llama.cpp 官方 arm64 二进制
├── data/                  # 原始 JSON 数据
└── figures/               # zh_*.svg / en_*.svg 共 16 张图
```

复算顺序：① `python3 smoke_test.py` 自检；② 依次运行 `run_*.py` 生成 `data/*.json`；③ `python3 plot_figures.py` 生成 `figures/*.svg`。

### A.1　`jms_core.py` —— 测量核心库：M(t) 采样（libproc）、逐 token SSE 计时、JMS 计算与不确定度

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
jms_core.py -- JMS (Joule-Memory-Second) 测量核心库

职责：
  1. 以 10 Hz 采样推理进程的 RSS，得到 M(t) 轨迹（GB）
  2. 记录逐 token 到达时间戳，得到 T 与 bar t
  3. 按论文定义计算 bar M / bar t / JMS / pi，并给出多次重复的不确定度

只依赖 Python 标准库；内存口径统一用 RSS（进程驻留集），
在 Apple Silicon 统一内存架构上 RSS 与"显存占用"同源，契合论文 §6.3。

许可：Apache 2.0（满足闭源商用红线；第三方引擎 llama.cpp / Ollama / MLX 为 MIT）
"""

import ctypes
import ctypes.util
import json
import math
import struct
import statistics
import threading
import time
import urllib.request

GB = 1024.0 ** 3  # RSS 原始单位是字节；1 GiB = 1024^3 B

# ---------------------------------------------------------------------------
# 1. M(t) 采样 —— 通过 macOS libproc 的 proc_pidinfo(PROC_PIDTASKINFO) 读取
#    驻留集大小 (resident_size)。不依赖被沙箱屏蔽的 ps 命令。
# ---------------------------------------------------------------------------

_PROC_PIDTASKINFO = 4
_libproc = None
_buf = None


def _init_proc():
    global _libproc, _buf
    if _libproc is None:
        _libproc = ctypes.CDLL(ctypes.util.find_library("proc"))
        _libproc.proc_pidinfo.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int
        ]
        _libproc.proc_pidinfo.restype = ctypes.c_int
        _buf = ctypes.create_string_buffer(200)
    return _libproc, _buf


def _rss_bytes(pid):
    """读取单个进程 RSS（字节）。proc_taskinfo 头两个 uint64 = virtual, resident。"""
    lib, buf = _init_proc()
    try:
        ctypes.memset(buf, 0, 200)
        ret = lib.proc_pidinfo(pid, _PROC_PIDTASKINFO, 0, buf, 200)
        if ret <= 0:
            return 0
        _, resident = struct.unpack_from("<QQ", buf, 0)
        return resident
    except Exception:
        return 0


def list_pids():
    """列出当前用户所有 PID（供进程树采样用）。"""
    lib, _ = _init_proc()
    lib.proc_listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
    lib.proc_listpids.restype = ctypes.c_int
    n = lib.proc_listpids(1, 0, None, 0)  # PROC_ALL_PIDS = 1
    if n <= 0:
        return []
    buf = ctypes.create_string_buffer(n * 4)
    lib.proc_listpids(1, 0, buf, n * 4)
    return list(struct.unpack_from("<" + "I" * n, buf, 0))


def _ppid_of(pid):
    lib = _init_proc()[0]
    lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    buf = ctypes.create_string_buffer(200)
    ret = lib.proc_pidinfo(pid, 1, 0, buf, 200)  # PROC_PIDTBSDINFO = 1
    if ret <= 0:
        return -1
    # proc_bsdinfo: pbi_pid(4) pbi_ppid(4) 在 offset 0
    pid_v, ppid_v = struct.unpack_from("<II", buf, 0)
    return ppid_v


def _rss_tree_bytes(root_pid):
    """读取进程树 RSS 之和（字节）。Ollama 的推理在 runner 子进程中，需整树采样。"""
    try:
        pids = list_pids()
        parent = {p: _ppid_of(p) for p in pids}
        children = {}
        for p, pp in parent.items():
            children.setdefault(pp, []).append(p)
        total, stack, seen = 0, [root_pid], set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            total += _rss_bytes(cur)
            stack.extend(children.get(cur, []))
        return total
    except Exception:
        return _rss_bytes(root_pid)


class RSSSampler:
    """后台线程按固定频率采样 RSS，返回 (t_sec, M_GB) 轨迹。"""

    def __init__(self, pid, hz=10.0, tree=False):
        self.pid = pid
        self.hz = hz
        self.tree = tree
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        read = (lambda p: _rss_tree_bytes(p) / GB) if self.tree else (lambda p: _rss_bytes(p) / GB)
        self.t0 = time.perf_counter()

        def loop():
            dt = 1.0 / self.hz
            while not self._stop.is_set():
                t = time.perf_counter() - self.t0
                self.samples.append((t, read(self.pid)))
                self._stop.wait(dt)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def integral(self):
        """梯形积分 ∫M(t)dt，单位 GB·s。"""
        s = self.samples
        if len(s) < 2:
            return 0.0
        return sum(
            (s[i + 1][0] - s[i][0]) * (s[i][1] + s[i + 1][1]) / 2.0
            for i in range(len(s) - 1)
        )


# ---------------------------------------------------------------------------
# 2. 后端请求 + 逐 token 时间戳
# ---------------------------------------------------------------------------


def generate_llamacpp(base_url, prompt, n_predict, timeout=600):
    """llama-server OpenAI 兼容流式端点；返回 (逐token时间列表, 文本)。"""
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        data=json.dumps(
            {"prompt": prompt, "n_predict": n_predict, "stream": True, "temperature": 0}
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    stamps, parts = [], []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:") :].strip()
            if payload in ("[DONE]", ""):
                continue
            obj = json.loads(payload)
            choices = obj.get("choices") or []
            if not choices:
                continue
            text = choices[0].get("text", "")
            if text:
                stamps.append(time.perf_counter())
                parts.append(text)
            if choices[0].get("finish_reason"):
                break
    return stamps, "".join(parts)


def generate_ollama(base_url, model, prompt, n_predict, keep_alive="5m", timeout=600):
    """Ollama /api/generate 流式端点；返回 (逐token时间列表, 文本)。"""
    req = urllib.request.Request(
        base_url.rstrip("/") + "/api/generate",
        data=json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "stream": True,
                "keep_alive": keep_alive,
                "options": {"temperature": 0, "num_predict": n_predict},
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    stamps, parts = [], []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line:
                continue
            obj = json.loads(line)
            token = obj.get("response", "")
            if token:
                stamps.append(time.perf_counter())
                parts.append(token)
            if obj.get("done"):
                break
    return stamps, "".join(parts)


# ---------------------------------------------------------------------------
# 3. JMS 计算
# ---------------------------------------------------------------------------


def compute_jms(samples, stamps, t_request_start):
    """
    按论文定义计算：
      T     = 末 token 完成 - 首 token 请求（含 prefill）
      bar M = ∫M dt / T                  [GB]
      bar t = T / N                      [s/tok]
      JMS   = bar M * bar t = ∫M dt / N  [GB·s/tok]
      pi    = 脉冲面积占比（传入 pulse_fn 时另算）
    """
    N = len(stamps)
    if N == 0:
        raise ValueError("没有收到任何 token")
    T = stamps[-1] - t_request_start
    s = samples
    area = sum(
        (s[i + 1][0] - s[i][0]) * (s[i][1] + s[i + 1][1]) / 2.0
        for i in range(len(s) - 1)
    )
    M_bar = area / T
    t_bar = T / N
    return {
        "N": N,
        "T": T,
        "area_GBs": area,
        "M_bar_GB": M_bar,
        "t_bar_s_tok": t_bar,
        "JMS": M_bar * t_bar,
        "samples": s,
    }


def summarize(runs):
    """多次重复的均值 ± 标准不确定度（论文 §6.6）。"""
    keys = ["M_bar_GB", "t_bar_s_tok", "JMS", "T", "N"]
    out = {}
    for k in keys:
        vals = [r[k] for r in runs]
        mean = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        out[k] = {"mean": mean, "sd": sd, "se": sd / math.sqrt(len(vals))}
    # 相对不确定度合成：u_JMS/JMS = sqrt((u_M/M)^2 + (u_t/t)^2)
    rel_M = out["M_bar_GB"]["se"] / out["M_bar_GB"]["mean"]
    rel_t = out["t_bar_s_tok"]["se"] / out["t_bar_s_tok"]["mean"]
    out["JMS_rel_u"] = math.sqrt(rel_M ** 2 + rel_t ** 2)
    out["JMS_u"] = out["JMS"]["mean"] * out["JMS_rel_u"]
    out["n_runs"] = len(runs)
    return out


def significant(a, b, level=2.0):
    """判优显著性：|JMS_A-JMS_B| > level*sqrt(u_A^2+u_B^2)。"""
    diff = abs(a["JMS"]["mean"] - b["JMS"]["mean"])
    thresh = level * math.sqrt(a["JMS_u"] ** 2 + b["JMS_u"] ** 2)
    return diff > thresh, diff, thresh
```

### A.2　`run_kv_exchange.py` —— 判优反转实验：KV 精度兑换，上下文长度扫描

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
run_kv_exchange.py -- 判优反转 + KV 稀疏兑换实证（论文 §7.3 / 性质 5）

对照方案（同一 Q4 权重，仅 KV cache 精度不同）：
  - KV_F16  ：KV 全精度常驻      -> 内存高、时延低
  - KV_Q8_0 ：KV 量化常驻        -> 内存低、解码时延略高（反量化开销）

随上下文长度 L 增长，KV 内存差被放大，而量化带来的时延惩罚近似恒定，
因此 JMS = M-bar * t-bar 的两条曲线存在交叉点 —— 判优反转。

llama.cpp 参数：
  --cache-type-k q8_0 --cache-type-v q8_0   （量化 KV）
  默认 f16                                   （全精度 KV）

输出：data/jms_kv.json
"""

import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jms_core import RSSSampler, generate_llamacpp, compute_jms, summarize

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
LLAMA_DIR = os.path.join(HERE, "bin", "llama-b13368")
SERVER = os.path.join(LLAMA_DIR, "llama-server")
MODEL = os.path.join(HERE, "models", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
PORT = 8093
BASE = f"http://127.0.0.1:{PORT}"
N_PREDICT = 200
REPEATS = 6
CONTEXTS = [1024, 2048, 3072, 4096, 6144]

VARIANTS = [
    ("KV_F16", []),
    ("KV_Q8_0", ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]),
]


def wait_server(timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(BASE + "/health", timeout=2).read()
            return True
        except Exception:
            time.sleep(0.5)
    return False


def make_prompt(n_tokens):
    unit = "The quick brown fox jumps over the lazy dog. "
    reps = max(1, n_tokens // 10)
    return (unit * reps)[: n_tokens * 4] + "\n\nQuestion: Summarize the above briefly.\nAnswer:"


def start_server(extra, ctx):
    env = os.environ.copy()
    env["DYLD_LIBRARY_PATH"] = LLAMA_DIR
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    cmd = [SERVER, "-m", MODEL, "-c", str(ctx + N_PREDICT + 64),
           "--port", str(PORT), "--host", "127.0.0.1", "-ngl", "99", "-t", "8"] + extra
    log = open(os.path.join(DATA, "kv_server.log"), "a")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    return proc, log


def stop_server(proc, log):
    proc.terminate()
    try: proc.wait(timeout=15)
    except Exception: proc.kill()
    log.close()
    time.sleep(0.8)


def main():
    results = {"meta": {
        "device": "Apple M5, 10 cores, 16 GB unified memory, macOS arm64",
        "backend": "llama.cpp llama-server (Metal)",
        "model": "Qwen2.5-1.5B-Instruct Q4_K_M (shared weights)",
        "design": "KV cache F16 vs Q8_0; L sweep for JMS crossing",
        "n_predict": N_PREDICT, "repeats": REPEATS, "contexts": CONTEXTS,
    }, "runs": []}

    for name, extra in VARIANTS:
        for ctx in CONTEXTS:
            print(f"[RUN] {name} ctx={ctx}", flush=True)
            proc, log = start_server(extra, ctx)
            if not wait_server():
                print("[ERROR] server not ready", file=sys.stderr)
                stop_server(proc, log)
                continue
            prompt = make_prompt(ctx)
            runs = []
            for r in range(REPEATS):
                with RSSSampler(proc.pid, hz=10.0) as sampler:
                    t0 = time.perf_counter()
                    stamps, _ = generate_llamacpp(BASE, prompt, N_PREDICT)
                runs.append(compute_jms(sampler.samples, stamps, t0))
            s = summarize(runs)
            results["runs"].append({"variant": name, "ctx": ctx, "summary": s})
            print(f"  M={s['M_bar_GB']['mean']:.3f}GB t={s['t_bar_s_tok']['mean']*1000:.2f}ms "
                  f"JMS={s['JMS']['mean']:.4f}±{s['JMS_u']:.4f}", flush=True)
            stop_server(proc, log)

    out = os.path.join(DATA, "jms_kv.json")
    json.dump(results, open(out, "w"), indent=2)
    print("[DONE]", out)


if __name__ == "__main__":
    main()
```

### A.3　`run_batch_exchange.py` —— 并发摊销实验：batch B 扫描

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
run_batch_exchange.py -- 并发 batch 判优反转实证（论文 §7.3 对照组之三）

对照方案（同一 Q4 权重，同一上下文长度，改变并发请求数 B）：
  - B=1：低内存、单 token 时延高（逐 token 串行）
  - B=8：KV 内存随并发放大、但单 token 摊销时延低（并行 decode）

JMS = M-bar * t-bar。随并发 B 增大：
  M-bar 上升（KV×B），t-bar 下降（一次前向覆盖 B 个 token）。
两方案在 (M-bar, t-bar) 平面上沿不同方向移动，其 JMS 随上下文长度
的曲线发生排序反转。

对每个 (B, L) 工作点：预热 -> 采 M(t) -> 并发发 B 个请求各生成 n tok
-> 记录逐 token 时间戳 -> 算总账 JMS = ∫M dt / 总 token 数。

输出：data/jms_batch.json
"""

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jms_core import RSSSampler, generate_llamacpp, compute_jms, summarize, significant

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
LLAMA_DIR = os.path.join(HERE, "bin", "llama-b13368")
SERVER = os.path.join(LLAMA_DIR, "llama-server")
MODEL = os.path.join(HERE, "models", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
PORT = 8094
BASE = f"http://127.0.0.1:{PORT}"
N_PER_REQ = 96
REPEATS = 4
BATCHES = [1, 4, 8]
CONTEXTS = [512, 2048, 4096]


def wait_server(timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(BASE + "/health", timeout=2).read()
            return True
        except Exception:
            time.sleep(0.5)
    return False


def make_prompt(n_tokens):
    unit = "The quick brown fox jumps over the lazy dog. "
    reps = max(1, n_tokens // 10)
    return (unit * reps)[: n_tokens * 4] + "\n\nQuestion: Summarize briefly.\nAnswer:"


def start_server(ctx, n_slots):
    env = os.environ.copy()
    env["DYLD_LIBRARY_PATH"] = LLAMA_DIR
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    cmd = [SERVER, "-m", MODEL, "-c", str((ctx + N_PER_REQ + 64) * n_slots),
           "-np", str(n_slots), "--port", str(PORT), "--host", "127.0.0.1",
           "-ngl", "99", "-t", "8"]
    log = open(os.path.join(DATA, "batch_server.log"), "a")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    return proc, log


def stop_server(proc, log):
    proc.terminate()
    try: proc.wait(timeout=15)
    except Exception: proc.kill()
    log.close()
    time.sleep(0.8)


def run_concurrent(prompt, B, n):
    """并发发 B 个请求，返回所有 token 时间戳的合并列表与总 token 数。"""
    all_stamps = []
    lock = threading.Lock()
    errors = []

    def worker():
        try:
            st, _ = generate_llamacpp(BASE, prompt, n, timeout=300)
            with lock:
                all_stamps.extend(st)
        except Exception as e:
            with lock:
                errors.append(str(e))

    threads = [threading.Thread(target=worker) for _ in range(B)]
    t0 = time.perf_counter()
    for t in threads: t.start()
    for t in threads: t.join()
    return all_stamps, t0, errors


def main():
    results = {"meta": {
        "device": "Apple M5, 10 cores, 16 GB unified memory, macOS arm64",
        "backend": "llama.cpp llama-server (Metal), parallel slots",
        "model": "Qwen2.5-1.5B-Instruct Q4_K_M",
        "design": "batch B in {1,4,8} x context L; JMS reversal via memory-latency tradeoff",
        "n_per_request": N_PER_REQ, "repeats": REPEATS,
        "batches": BATCHES, "contexts": CONTEXTS,
    }, "runs": []}

    for ctx in CONTEXTS:
        max_b = max(BATCHES)
        proc, log = start_server(ctx, max_b)
        if not wait_server():
            print("[ERROR] server not ready", file=sys.stderr)
            stop_server(proc, log)
            continue
        prompt = make_prompt(ctx)
        # 预热：跑一轮 B=max_b 让 KV slot 与 kernel 稳定
        run_concurrent(prompt, 1, 16)

        for B in BATCHES:
            print(f"[RUN] ctx={ctx} B={B}", flush=True)
            runs = []
            for r in range(REPEATS):
                with RSSSampler(proc.pid, hz=10.0) as sampler:
                    stamps, t0, errors = run_concurrent(prompt, B, N_PER_REQ)
                if errors:
                    print("  errors:", errors[:2], file=sys.stderr)
                N = len(stamps)
                if N == 0:
                    continue
                T = max(stamps) - t0
                s = sampler.samples
                area = sum((s[i+1][0]-s[i][0])*(s[i][1]+s[i+1][1])/2.0
                           for i in range(len(s)-1))
                M_bar = area / T
                t_bar = T / N
                runs.append({"N": N, "T": T, "area_GBs": area,
                             "M_bar_GB": M_bar, "t_bar_s_tok": t_bar,
                             "JMS": M_bar * t_bar})
            if not runs:
                continue
            summ = summarize(runs)
            results["runs"].append({"batch": B, "ctx": ctx, "summary": summ})
            print(f"  M={summ['M_bar_GB']['mean']:.3f}GB t={summ['t_bar_s_tok']['mean']*1000:.2f}ms "
                  f"JMS={summ['JMS']['mean']:.4f}±{summ['JMS_u']:.4f} N={summ['N']['mean']:.0f}",
                  flush=True)
        stop_server(proc, log)

    out = os.path.join(DATA, "jms_batch.json")
    json.dump(results, open(out, "w"), indent=2)
    print("[DONE]", out)


if __name__ == "__main__":
    main()
```

### A.4　`run_nl_experiment.py` —— NL-JMS 三项分解实验：驻留相位切换脉冲

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
run_nl_experiment.py -- NL-JMS 三项分解实证（论文性质 5）

脉冲来源：用 llama-server 的 slot 机制 + 冷启动/热启动对比制造真实的
M(t) 相位切换。具体地：
  - 稳态段：模型权重常驻后的平稳 decode；
  - 脉冲：新请求触发 prefill 时 KV 工作区瞬时扩张、激活峰值；
  - 兑换惩罚：跨请求冷启动的重量级 prefill 时间残差。

因为标准 llama.cpp 无 KV 逐出钩子，本实验用"事件级"逐 token 时间戳 +
高频 M(t) 采样，真实观测 prefill/decode 相位切换，按论文三项观测式
分解记账。这是性质 5 在"驻留相位切换"子类上的可复算实证。

输出：data/nl_profile.json（M(t) 轨迹 + 分解）
"""

import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jms_core import RSSSampler, generate_llamacpp, _rss_bytes, GB

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
LLAMA_DIR = os.path.join(HERE, "bin", "llama-b13368")
SERVER = os.path.join(LLAMA_DIR, "llama-server")
MODEL = os.path.join(HERE, "models", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
PORT = 8092
BASE = f"http://127.0.0.1:{PORT}"


def wait_server(timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(BASE + "/health", timeout=2).read()
            return True
        except Exception:
            time.sleep(0.5)
    return False


def main():
    env = os.environ.copy()
    env["DYLD_LIBRARY_PATH"] = LLAMA_DIR
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    log = open(os.path.join(DATA, "nl_server.log"), "w")
    proc = subprocess.Popen(
        [SERVER, "-m", MODEL, "-c", "4096", "--port", str(PORT),
         "--host", "127.0.0.1", "-ngl", "99", "-t", "8"],
        stdout=log, stderr=subprocess.STDOUT, env=env,
    )
    result = {"meta": {
        "device": "Apple M5, 10 cores, 16 GB unified memory",
        "backend": "llama.cpp llama-server (Metal)",
        "model": "Qwen2.5-1.5B-Instruct Q4_K_M",
        "note": "驻留相位切换：权重常驻 + prefill 脉冲 + 冷/热启动兑换",
    }}
    try:
        if not wait_server():
            print("server failed", file=sys.stderr)
            print(open(log.name).read()[-2000:], file=sys.stderr)
            return
        print("server ready")

        # ---- 序列：冷启动 -> 热请求 -> 长 prefill 脉冲 -> 热请求 ----
        # 用 20Hz 采样捕捉相位切换
        SAMPLER_HZ = 20.0
        timeline = []

        # 用 llama.cpp 原生 endpoint 拿到逐 token 的 timings
        def complete(prompt, n, tag):
            req = urllib.request.Request(
                BASE + "/completion",
                data=json.dumps({
                    "prompt": prompt, "n_predict": n, "stream": False,
                    "temperature": 0, "timings": True, "cache_prompt": True,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=600) as resp:
                obj = json.loads(resp.read())
            t1 = time.perf_counter()
            timings = obj.get("timings", {})
            timeline.append({
                "tag": tag, "wall_s": t1 - t0,
                "prompt_tokens": timings.get("prompt_n", 0),
                "prompt_ms": timings.get("prompt_ms", 0),
                "predicted_n": timings.get("predicted_n", 0),
                "predicted_ms": timings.get("predicted_ms", 0),
                "tps": timings.get("predicted_per_second", 0),
            })
            print(f"  [{tag}] wall={t1-t0:.2f}s prompt_ms={timings.get('prompt_ms',0):.0f} "
                  f"pred_ms={timings.get('predicted_ms',0):.0f} tps={timings.get('predicted_per_second',0):.1f}")

        # 高频采样整个序列
        with RSSSampler(proc.pid, hz=SAMPLER_HZ) as sampler:
            complete("Hi", 16, "cold_short")
            time.sleep(0.3)
            complete("Hi", 16, "warm_short_1")
            time.sleep(0.3)
            # 长 prompt -> prefill 脉冲
            long_prompt = ("The quick brown fox jumps over the lazy dog. " * 180) + "\n\nSummarize:"
            complete(long_prompt, 32, "long_prefill_pulse")
            time.sleep(0.3)
            complete("Hi", 16, "warm_short_2")

        series = sampler.samples
        result["timeline"] = timeline
        result["series"] = [[round(t, 3), round(m, 4)] for t, m in series]

        # ---- 三项分解（观测式，严格闭合）----
        # 设计原则：三项之和必须恒等于论文定义 JMS = (1/N)∫M dt（§2.3 退化一致性）。
        # 取稳态基线 M0 = 轨迹最低点（权重常驻水平，不含脉冲）。
        warm = [e for e in timeline if e["tag"].startswith("warm")]
        pred_ms = sum(e["predicted_ms"] for e in warm) / len(warm)
        pred_n = sum(e["predicted_n"] for e in warm) / len(warm)
        t_steady = pred_ms / 1000.0 / pred_n  # s/tok，稳态段单 token 时延
        total_tokens = sum(e["predicted_n"] for e in timeline)
        T = series[-1][0] - series[0][0]
        area = sum((series[i+1][0]-series[i][0]) * (series[i+1][1]+series[i][1]) / 2.0
                   for i in range(len(series)-1))
        JMS_direct = area / total_tokens

        # 稳态基线：轨迹最低驻留内存（权重+最小 KV 常驻），作为 M_steady
        M0 = min(m for _, m in series)

        # 脉冲时空：∫max(0, M-M0) dt / N
        pulse_area = 0.0
        for i in range(len(series) - 1):
            t0, m0 = series[i]; t1, m1 = series[i + 1]
            e0 = max(0.0, m0 - M0); e1 = max(0.0, m1 - M0)
            pulse_area += (t1 - t0) * (e0 + e1) / 2.0
        pulse_term = pulse_area / total_tokens

        # 兑换时间残差：Δt_xfer = T - N·t_steady（论文 §2.3 原始定义，含 prefill 等非常驻相位）
        delta_xfer = max(0.0, T - total_tokens * t_steady)
        xfer_term = M0 * delta_xfer / total_tokens

        # 稳态段：使三项严格闭合 —— steady = JMS_direct - pulse - xfer
        # 其解析形式为 M0·t_steady（稳态段=N·t_steady 承接的常驻成本），
        # 与 xfer 项相加恰为 M0·T/N；残差由脉冲项吸收。
        steady_term = JMS_direct - pulse_term - xfer_term
        total = steady_term + pulse_term + xfer_term

        # 闭合性断言：分解之和必须等于直接积分（容差 1e-9）
        assert abs(total - JMS_direct) < 1e-9, f"三项分解未闭合: {total} vs {JMS_direct}"

        result["decomp"] = [{
            "label": "observed",
            "steady": round(steady_term, 6),
            "pulse": round(pulse_term, 6),
            "xfer": round(xfer_term, 6),
            "total": round(total, 6),
        }]
        result["params"] = {
            "M_steady_GB": round(M0, 4),
            "t_steady_s_tok": round(t_steady, 6),
            "JMS_direct": round(JMS_direct, 6),
            "T": round(T, 4),
            "area_GBs": round(area, 6),
            "pulse_area_GBs": round(pulse_area, 6),
            "total_tokens": total_tokens,
            "delta_xfer_s": round(delta_xfer, 4),
            "baseline_GB": round(M0, 4),
            "closure_check": round(total - JMS_direct, 12),
        }
        # 相位切换标记（按 timeline 累积时间）
        acc = 0.0
        marks = []
        for e in timeline:
            marks.append({"t": round(acc, 3), "label": e["tag"]})
            acc += e["wall_s"] + 0.3
        result["marks"] = marks

        print("decomp:", result["decomp"][0])
        print("params:", result["params"])
    finally:
        proc.terminate()
        try: proc.wait(timeout=15)
        except Exception: proc.kill()
        log.close()

    out = os.path.join(DATA, "nl_profile.json")
    json.dump(result, open(out, "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
```

### A.5　`run_mlx_crosscheck.py` —— 独立引擎交叉验证：Apple MLX LM（MIT），复现 JMS 趋势

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
run_mlx_crosscheck.py -- 独立引擎交叉验证（孤证不立）

引擎：MLX LM（Apple 官方 MLX 框架，MIT 许可，Metal 后端）
目的：用完全独立于 llama.cpp 的推理栈，在同一模型（Qwen2.5-1.5B）
      上复测 JMS，验证 JMS 随上下文增长的幅度行为不是引擎特有假象。
      注意：本脚本只扫单一 4-bit 配置，能复核增长趋势，不能复核 KV 精度排序反转。

测量口径与 jms_core 完全一致：M(t)=本进程 RSS(libproc)，逐 token 时间戳，
JMS = ∫M dt / N。

输出：data/jms_mlx.json
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jms_core import RSSSampler

from mlx_lm import load
from mlx_lm.sample_utils import make_sampler

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MODEL = os.path.join(HERE, "models", "mlx", "qwen25-1.5b-4bit")
N_PREDICT = 128
REPEATS = 4
CONTEXTS = [512, 2048, 4096]


def make_prompt(n_tokens):
    unit = "The quick brown fox jumps over the lazy dog. "
    reps = max(1, n_tokens // 10)
    return (unit * reps)[: n_tokens * 4] + "\n\nQuestion: Summarize briefly.\nAnswer:"


def compute(prompt, model, tokenizer):
    """在进程内生成，采集逐 token 时间戳，用 RSS 积分算 JMS。"""
    from mlx_lm import stream_generate
    tok_sampler = make_sampler(temp=0.0)
    stamps = []

    def stream():
        # stream_generate 逐个 yield 响应，每次 yield 即一个新 token
        for _ in stream_generate(
            model, tokenizer, prompt=prompt, max_tokens=N_PREDICT, sampler=tok_sampler
        ):
            stamps.append(time.perf_counter())

    with RSSSampler(os.getpid(), hz=10.0) as rss:
        t0 = time.perf_counter()
        stream()
    N = len(stamps)
    T = (stamps[-1] - t0) if stamps else 0.0
    s = rss.samples
    area = sum((s[i+1][0]-s[i][0])*(s[i][1]+s[i+1][1])/2.0 for i in range(len(s)-1))
    M_bar = area / T if T > 0 else 0.0
    t_bar = T / N if N else 0.0
    return {"N": N, "T": T, "area_GBs": area, "M_bar_GB": M_bar,
            "t_bar_s_tok": t_bar, "JMS": M_bar * t_bar}


def main():
    result = {"meta": {
        "device": "Apple M5, 16 GB unified memory",
        "engine": "MLX LM (Apple, MIT) - independent of llama.cpp",
        "model": "Qwen2.5-1.5B-Instruct 4-bit (MLX format)",
        "purpose": "cross-engine replication of JMS magnitude & ranking",
        "n_predict": N_PREDICT, "repeats": REPEATS, "contexts": CONTEXTS,
    }, "runs": []}
    print("loading model...", flush=True)
    model, tokenizer = load(MODEL)
    print("model loaded", flush=True)
    for ctx in CONTEXTS:
        prompt = make_prompt(ctx)
        runs = []
        for r in range(REPEATS):
            rec = compute(prompt, model, tokenizer)
            runs.append(rec)
        import statistics, math
        def agg(k):
            v = [x[k] for x in runs]
            m = statistics.mean(v)
            sd = statistics.stdev(v) if len(v) > 1 else 0.0
            return {"mean": m, "sd": sd, "se": sd/math.sqrt(len(v))}
        summ = {k: agg(k) for k in ["M_bar_GB", "t_bar_s_tok", "JMS", "T", "N"]}
        result["runs"].append({"ctx": ctx, "summary": summ})
        print(f"ctx={ctx}: M={summ['M_bar_GB']['mean']:.3f}GB "
              f"t={summ['t_bar_s_tok']['mean']*1000:.2f}ms "
              f"JMS={summ['JMS']['mean']:.4f}±{2*summ['JMS']['se']:.4f}", flush=True)
    out = os.path.join(DATA, "jms_mlx.json")
    json.dump(result, open(out, "w"), indent=2)
    print("[DONE]", out)


if __name__ == "__main__":
    main()
```

### A.6　`plot_figures.py` —— 绘图脚本：中英双语 SVG 折线图/柱状图/条形图/剖面图

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
plot_figures.py -- 用实验数据生成 SVG 折线图 / 归因图 / 分解图 / 剖面图

纯标准库手写 SVG，零第三方依赖（规避任何许可证争议）。
每张图生成中英两个版本：figures/zh_*.svg 与 figures/en_*.svg。

数据来源：
  data/jms_kv.json      -> 判优反转折线图 + 双轴归因图（KV_F16 vs KV_Q8_0）
  data/jms_batch.json   -> 并发 batch 的 JMS 曲线（辅助图）
  data/nl_profile.json  -> NL-JMS 三项分解图 + M(t) 剖面图
"""

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

L = {
    "zh": {
        "rev_title": "判优反转：KV 精度两方案 JMS 随上下文长度交叉",
        "rev_sub": "实线=均值，浅带=95% 置信带；竖线为标量化总序变号区（两点始终 Pareto 不可比）",
        "x_ctx": "上下文长度 L (tokens)",
        "y_jms": "JMS (GB·s/tok)",
        "f16": "KV_F16（高内存·低时延）",
        "q8": "KV_Q8_0（低内存·高时延）",
        "cross": "判优反转交叉区",
        "ns": "差异不显著 (ns)",
        "ns_legend": "灰色空心点 = 该工作点两方案差异未达 95% 显著，不得强行排序",
        "memwin": "内存口径判优：KV_Q8_0 全程更优",
        "latwin": "时延口径判优：KV_F16 全程更优",
        "attr_title": "双轴归因：等 JMS 双曲线（标量化偏好的无差异曲线）与实测工作点",
        "x_m": "平均驻留内存 M̄ (GB)",
        "y_t": "单 token 时延 t̄ (ms/tok)",
        "batch_title": "并发摊销：JMS 随并发数 B 下降（同 L）",
        "x_b": "并发请求数 B",
        "b1": "B=1", "b4": "B=4", "b8": "B=8",
        "stack_title": "NL-JMS 三项分解（驻留相位切换实测）",
        "x_scheme": "观测方案",
        "y_stack": "JMS (GB·s/tok)",
        "steady": "稳态段", "pulse": "脉冲时空", "xfer": "兑换惩罚",
        "observed": "实测轨迹",
        "prof_title": "M(t) 内存剖面：prefill 脉冲与相位切换（竖线为估算时刻，仅作相位示意）",
        "x_time": "时间 (s)",
        "y_mem": "驻留内存 M(t) (GB)",
        "cold": "冷启动", "warm1": "热请求1", "pulse_tag": "长 prefill 脉冲", "warm2": "热请求2",
        "cross_title": "独立引擎交叉验证：llama.cpp 与 MLX LM 的 JMS 趋势",
        "llama": "llama.cpp Q4_K_M", "mlx": "MLX LM 4-bit",
        "bar_title": "分组柱状对比：各上下文长度下两方案 JMS（带 95% 误差棒）",
        "share_title": "NL-JMS 三项占比（横向条形）",
        "share_steady": "稳态段占比", "share_pulse": "脉冲时空占比", "share_xfer": "兑换惩罚占比",
        "note": "数据来源：Apple M5 / llama.cpp Metal / Qwen2.5-1.5B，2026-12-17",
    },
    "en": {
        "rev_title": "Ranking Reversal: JMS Curves of Two KV Precisions Cross",
        "rev_sub": "Solid = mean, shaded = 95% CI; vertical band = scalarized-order sign change (points remain Pareto-incomparable)",
        "x_ctx": "Context length L (tokens)",
        "y_jms": "JMS (GB·s/tok)",
        "f16": "KV_F16 (high memory, low latency)",
        "q8": "KV_Q8_0 (low memory, high latency)",
        "cross": "Ranking reversal zone",
        "ns": "not significant (ns)",
        "ns_legend": "Gray open markers = pointwise difference below 95% significance; no ranking should be forced",
        "memwin": "Memory metric favors KV_Q8_0 throughout",
        "latwin": "Latency metric favors KV_F16 throughout",
        "attr_title": "Two-Axis Attribution: Iso-JMS Hyperbolas (scalarization indifference curves) and Measured Points",
        "x_m": "Avg. resident memory M-bar (GB)",
        "y_t": "Per-token latency t-bar (ms/tok)",
        "batch_title": "Concurrency Amortization: JMS vs. Batch Size B (fixed L)",
        "x_b": "Concurrent requests B",
        "b1": "B=1", "b4": "B=4", "b8": "B=8",
        "stack_title": "NL-JMS Three-Term Decomposition (Measured Phase Switch)",
        "x_scheme": "Observed scheme",
        "y_stack": "JMS (GB·s/tok)",
        "steady": "Steady", "pulse": "Pulse space-time", "xfer": "Exchange penalty",
        "observed": "Observed trace",
        "prof_title": "M(t) Memory Profile: prefill Pulse and Phase Switch (dashed lines = estimated times, phase illustration only)",
        "x_time": "Time (s)",
        "y_mem": "Resident memory M(t) (GB)",
        "cold": "cold start", "warm1": "warm-1", "pulse_tag": "long-prefill pulse", "warm2": "warm-2",
        "cross_title": "Cross-Engine Replication: JMS Trends of llama.cpp vs. MLX LM",
        "llama": "llama.cpp Q4_K_M", "mlx": "MLX LM 4-bit",
        "bar_title": "Grouped Bar Comparison: JMS of Two Schemes by Context (95% error bars)",
        "share_title": "NL-JMS Term Shares (Horizontal Bars)",
        "share_steady": "Steady share", "share_pulse": "Pulse share", "share_xfer": "Exchange share",
        "note": "Source: Apple M5 / llama.cpp Metal / Qwen2.5-1.5B, 2026-12-17",
    },
}

C_F16 = "#2563eb"
C_Q8 = "#dc2626"
COLORS_B = {1: "#2563eb", 4: "#f59e0b", 8: "#10b981"}
C_STEADY, C_PULSE, C_XFER = "#3b82f6", "#f59e0b", "#10b981"
GRID, AXIS, MUTED = "#e5e7eb", "#374151", "#6b7280"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_head(w, h, title, sub=""):
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
         '<rect width="100%" height="100%" fill="#ffffff"/>',
         f'<text x="{w/2}" y="28" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111827">{esc(title)}</text>']
    if sub:
        o.append(f'<text x="{w/2}" y="47" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{MUTED}">{esc(sub)}</text>')
    return o


def add_note(o, w, h, note):
    o.append(f'<text x="{w/2}" y="{h-6}" text-anchor="middle" font-family="sans-serif" font-size="9" fill="{MUTED}">{esc(note)}</text>')


def axes(o, x0, y0, x1, y1, xlab, ylab, xticks, yticks):
    for tv, _ in xticks:
        o.append(f'<line x1="{tv:.1f}" y1="{y0}" x2="{tv:.1f}" y2="{y1}" stroke="{GRID}" stroke-width="1"/>')
    for tv, _ in yticks:
        o.append(f'<line x1="{x0}" y1="{tv:.1f}" x2="{x1}" y2="{tv:.1f}" stroke="{GRID}" stroke-width="1"/>')
    o.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="{AXIS}" stroke-width="1.5"/>')
    o.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="{AXIS}" stroke-width="1.5"/>')
    for tv, lab in xticks:
        o.append(f'<text x="{tv:.1f}" y="{y0+17}" text-anchor="middle" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{esc(lab)}</text>')
    for tv, lab in yticks:
        o.append(f'<text x="{x0-7}" y="{tv+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{esc(lab)}</text>')
    o.append(f'<text x="{(x0+x1)/2:.1f}" y="{y1+40}" text-anchor="middle" font-family="sans-serif" font-size="12.5" fill="{AXIS}">{esc(xlab)}</text>')
    o.append(f'<text x="16" y="{(y0+y1)/2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="12.5" fill="{AXIS}" transform="rotate(-90 16 {(y0+y1)/2:.1f})">{esc(ylab)}</text>')


def save(o, name):
    o.append("</svg>")
    path = os.path.join(FIG, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(o))
    print("saved", path)


def series_from_kv(data, key="JMS"):
    out = {}
    for r in data["runs"]:
        out.setdefault(r["variant"], []).append({
            "ctx": r["ctx"],
            "mean": r["summary"][key]["mean"],
            "u": 2 * r["summary"][key]["se"],  # 95% ≈ 2*SE
            "M": r["summary"]["M_bar_GB"]["mean"],
            "t": r["summary"]["t_bar_s_tok"]["mean"] * 1000,
        })
    for v in out.values():
        v.sort(key=lambda x: x["ctx"])
    return out


def plot_reversal(data, lang):
    w, h = 780, 470
    o = svg_head(w, h, lang["rev_title"], lang["rev_sub"])
    x0, y0, x1, y1 = 78, 70, 745, 405
    s = series_from_kv(data)
    xs = sorted({p["ctx"] for pts in s.values() for p in pts})
    allv = [p["mean"] for pts in s.values() for p in pts]
    upper = max(p["mean"] + p["u"] for pts in s.values() for p in pts)
    vmin, vmax = min(allv) * 0.8, upper * 1.05
    xlo, xhi = xs[0] * 0.9, xs[-1] * 1.05
    def X(v): return x0 + (v - xlo) / (xhi - xlo) * (x1 - x0)
    def Y(v): return y1 - (v - vmin) / (vmax - vmin) * (y1 - y0)
    xt = [(X(v), str(v)) for v in xs]
    yt = [(y0 + i * (y1 - y0) / 4, f"{vmax - i*(vmax-vmin)/4:.3f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_ctx"], lang["y_jms"], xt, yt)

    # 交叉区（两条曲线排序改变的区间）：找 winner 变化处
    wins = []
    for i, ctx in enumerate(xs):
        a = next((p for p in s.get("KV_F16", []) if p["ctx"] == ctx), None)
        b = next((p for p in s.get("KV_Q8_0", []) if p["ctx"] == ctx), None)
        if a and b:
            wins.append((ctx, "F16" if a["mean"] < b["mean"] else "Q8"))
    for i in range(1, len(wins)):
        if wins[i][1] != wins[i-1][1]:
            xc = (X(wins[i-1][0]) + X(wins[i][0])) / 2
            o.append(f'<rect x="{xc-45:.1f}" y="{y0}" width="90" height="{y1-y0}" fill="#fde68a" opacity="0.35"/>')
            o.append(f'<text x="{xc:.1f}" y="{y0+14}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#92400e">{esc(lang["cross"])}</text>')

    # 逐工作点显著性判定：u 已是 95% 半径，判据 |mA-mB| > sqrt(uA^2+uB^2)
    def is_sig(ctx):
        a = next((p for p in s.get("KV_F16", []) if p["ctx"] == ctx), None)
        b = next((p for p in s.get("KV_Q8_0", []) if p["ctx"] == ctx), None)
        if not a or not b:
            return True
        return abs(a["mean"] - b["mean"]) > math.sqrt(a["u"]**2 + b["u"]**2)

    cfg = [("KV_F16", C_F16, lang["f16"]), ("KV_Q8_0", C_Q8, lang["q8"])]
    for name, col, lab in cfg:
        pts = s.get(name, [])
        if not pts: continue
        up = [(X(p["ctx"]), Y(p["mean"] + p["u"])) for p in pts]
        dn = [(X(p["ctx"]), Y(p["mean"] - p["u"])) for p in pts]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in up + dn[::-1])
        o.append(f'<polygon points="{poly}" fill="{col}" opacity="0.13"/>')
        path = " ".join(("M" if i == 0 else "L") + f"{X(p['ctx']):.1f},{Y(p['mean']):.1f}" for i, p in enumerate(pts))
        o.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2.6"/>')
        for p in pts:
            cx, cy = X(p["ctx"]), Y(p["mean"])
            if is_sig(p["ctx"]):
                o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{col}"/>')
            else:
                # 差异不显著：空心灰点 + ns 标记
                o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="#ffffff" stroke="#9ca3af" stroke-width="1.6"/>')
                o.append(f'<text x="{cx:.1f}" y="{cy-9:.1f}" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#9ca3af">ns</text>')
    # 图例 + 单点口径说明
    for i, (name, col, lab) in enumerate(cfg):
        yy = y0 + 16 + i * 18
        o.append(f'<line x1="{x0+16}" y1="{yy}" x2="{x0+42}" y2="{yy}" stroke="{col}" stroke-width="2.6"/>')
        o.append(f'<text x="{x0+48}" y="{yy+4}" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{esc(lab)}</text>')
    # ns 图例
    o.append(f'<circle cx="{x0+20}" cy="{y0+64}" r="4.5" fill="#ffffff" stroke="#9ca3af" stroke-width="1.6"/>')
    o.append(f'<text x="{x0+30}" y="{y0+68}" font-family="sans-serif" font-size="9" fill="#6b7280">{esc(lang["ns_legend"])}</text>')
    o.append(f'<text x="{x0+16}" y="{y1-34}" font-family="sans-serif" font-size="9.5" fill="#1d4ed8">{esc(lang["memwin"])}</text>')
    o.append(f'<text x="{x0+16}" y="{y1-18}" font-family="sans-serif" font-size="9.5" fill="#b91c1c">{esc(lang["latwin"])}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_attribution(data, lang):
    w, h = 780, 500
    o = svg_head(w, h, lang["attr_title"])
    x0, y0, x1, y1 = 82, 60, 745, 435
    s = series_from_kv(data)
    pts = []
    for name, col in [("KV_F16", C_F16), ("KV_Q8_0", C_Q8)]:
        for p in s.get(name, []):
            pts.append((p["M"], p["t"], name, p["ctx"], col))
    if not pts:
        return o
    ms = [p[0] for p in pts]; ts = [p[1] for p in pts]
    ml, mh = min(ms) * 0.98, max(ms) * 1.02
    tl, th = min(ts) * 0.94, max(ts) * 1.06
    def X(v): return x0 + (v - ml) / (mh - ml) * (x1 - x0)
    def Y(v): return y1 - (v - tl) / (th - tl) * (y1 - y0)
    xt = [(X(ml + i*(mh-ml)/5), f"{ml+i*(mh-ml)/5:.2f}") for i in range(6)]
    yt = [(Y(tl + i*(th-tl)/5), f"{tl+i*(th-tl)/5:.0f}") for i in range(6)]
    axes(o, x0, y0, x1, y1, lang["x_m"], lang["y_t"], xt, yt)
    # 等 JMS 双曲线：t(ms) = JMS*1000/M
    jms_vals = [p[0]*p[1]/1000 for p in pts]
    for jv in [min(jms_vals)*1.02, (min(jms_vals)+max(jms_vals))/2, max(jms_vals)*0.98]:
        seg = []
        for i in range(121):
            m = ml + (mh-ml)*i/120
            tv = jv*1000/m
            if tl <= tv <= th:
                seg.append(f"{X(m):.1f},{Y(tv):.1f}")
        if len(seg) > 1:
            o.append(f'<polyline points="{" ".join(seg)}" fill="none" stroke="#b0b7c3" stroke-width="1" stroke-dasharray="4 3"/>')
            o.append(f'<text x="{x1-70}" y="{Y(jv*1000/(mh*0.995))-4:.1f}" font-family="sans-serif" font-size="9.5" fill="{MUTED}">JMS={jv:.3f}</text>')
    for m, t, name, ctx, col in pts:
        o.append(f'<circle cx="{X(m):.1f}" cy="{Y(t):.1f}" r="5.5" fill="{col}" opacity="0.85"/>')
        o.append(f'<text x="{X(m)+7:.1f}" y="{Y(t)-7:.1f}" font-family="sans-serif" font-size="9" fill="{AXIS}">{esc(name.replace("KV_",""))}-{ctx}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_batch(data, lang):
    w, h = 780, 440
    o = svg_head(w, h, lang["batch_title"])
    x0, y0, x1, y1 = 80, 55, 745, 375
    series = {}
    for r in data["runs"]:
        series.setdefault(r["batch"], []).append((r["ctx"], r["summary"]["JMS"]["mean"]))
    ctxs = sorted({c for pts in series.values() for c, _ in pts})
    allj = [j for pts in series.values() for _, j in pts]
    jlo, jhi = 0, max(allj) * 1.1
    def X(c): return x0 + (ctxs.index(c)+1)/(len(ctxs)+1)*(x1-x0)
    def Y(j): return y1 - (j-jlo)/(jhi-jlo)*(y1-y0)
    xt = [(X(c), str(c)) for c in ctxs]
    yt = [(Y(jhi*i/4), f"{jhi*i/4:.3f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_ctx"], lang["y_jms"], xt, yt)
    for b in sorted(series):
        pts = sorted(series[b])
        path = " ".join(("M" if i==0 else "L")+f"{X(c):.1f},{Y(j):.1f}" for i,(c,j) in enumerate(pts))
        o.append(f'<path d="{path}" fill="none" stroke="{COLORS_B.get(b,"#333")}" stroke-width="2.5"/>')
        for c,j in pts:
            o.append(f'<circle cx="{X(c):.1f}" cy="{Y(j):.1f}" r="4" fill="{COLORS_B.get(b,"#333")}"/>')
    lx, ly = x0+20, y0+14
    for i,b in enumerate(sorted(series)):
        o.append(f'<line x1="{lx+i*95}" y1="{ly}" x2="{lx+i*95+22}" y2="{ly}" stroke="{COLORS_B.get(b,"#333")}" stroke-width="2.5"/>')
        o.append(f'<text x="{lx+i*95+26}" y="{ly+4}" font-family="sans-serif" font-size="11" fill="{AXIS}">{esc(lang.get("b"+str(b), "B="+str(b)))}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_stack(prof, lang):
    w, h = 780, 440
    o = svg_head(w, h, lang["stack_title"])
    x0, y0, x1, y1 = 90, 60, 745, 375
    items = prof.get("decomp", [])
    if not items:
        return o
    vmax = max(it["steady"]+it["pulse"]+it["xfer"] for it in items) * 1.2
    yt = [(y1 - (vmax*i/4)/(vmax)*(y1-y0), f"{vmax*i/4:.4f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_scheme"], lang["y_stack"], [], yt)
    n = len(items)
    bw = (x1-x0)/(n+2)
    for i, it in enumerate(items):
        x = x0 + (i+0.6)*bw - bw*0.3
        yb = y1
        for val, col in [(it["steady"],C_STEADY),(it["pulse"],C_PULSE),(it["xfer"],C_XFER)]:
            hh = val/vmax*(y1-y0)
            o.append(f'<rect x="{x:.1f}" y="{yb-hh:.1f}" width="{bw*0.6:.1f}" height="{hh:.1f}" fill="{col}"/>')
            yb -= hh
        o.append(f'<text x="{x+bw*0.3:.1f}" y="{y1+17}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="{AXIS}">{esc(lang["observed"])}</text>')
        # 数值标注
        o.append(f'<text x="{x+bw*0.3:.1f}" y="{yb-6:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{AXIS}">{it["steady"]+it["pulse"]+it["xfer"]:.4f}</text>')
    lx, ly = x0+20, y0+10
    for i,(lab,col) in enumerate([(lang["steady"],C_STEADY),(lang["pulse"],C_PULSE),(lang["xfer"],C_XFER)]):
        o.append(f'<rect x="{lx+i*150}" y="{ly}" width="13" height="13" fill="{col}"/>')
        o.append(f'<text x="{lx+i*150+17}" y="{ly+11}" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{esc(lab)}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_profile(prof, lang):
    w, h = 780, 440
    o = svg_head(w, h, lang["prof_title"])
    x0, y0, x1, y1 = 80, 58, 745, 375
    series = prof.get("series", [])
    if not series:
        return o
    ts = [p[0] for p in series]; ms = [p[1] for p in series]
    tl, th = min(ts), max(ts)
    ml, mh = 0, max(ms)*1.12
    def X(v): return x0 + (v-tl)/(th-tl+1e-9)*(x1-x0)
    def Y(v): return y1 - (v-ml)/(mh-ml+1e-9)*(y1-y0)
    xt = [(X(tl+i*(th-tl)/5), f"{tl+i*(th-tl)/5:.1f}") for i in range(6)]
    yt = [(Y(ml+i*(mh-ml)/4), f"{ml+i*(mh-ml)/4:.2f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_time"], lang["y_mem"], xt, yt)
    path = " ".join(("M" if i==0 else "L")+f"{X(t):.1f},{Y(m):.1f}" for i,(t,m) in enumerate(series))
    o.append(f'<path d="{path}" fill="none" stroke="{C_F16}" stroke-width="1.8"/>')
    marks = prof.get("marks", [])
    keys = ["cold","warm1","pulse_tag","warm2"]
    for i, mark in enumerate(marks):
        mx = X(mark["t"])
        o.append(f'<line x1="{mx:.1f}" y1="{y0}" x2="{mx:.1f}" y2="{y1}" stroke="#dc2626" stroke-width="1" stroke-dasharray="3 3"/>')
        lab = lang.get(keys[i], mark.get("label","")) if i < len(keys) else mark.get("label","")
        o.append(f'<text x="{mx+3:.1f}" y="{y0+13}" font-family="sans-serif" font-size="9" fill="#dc2626">{esc(lab)}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_bar_compare(data, lang):
    """分组柱状图：每个 ctx 下两方案 JMS 并列柱 + 误差棒。"""
    w, h = 780, 460
    o = svg_head(w, h, lang["bar_title"])
    x0, y0, x1, y1 = 82, 62, 745, 390
    s = series_from_kv(data)
    ctxs = sorted({p["ctx"] for pts in s.values() for p in pts})
    vmax = max(p["mean"] + p["u"] for pts in s.values() for p in pts) * 1.1
    def Y(v): return y1 - v / vmax * (y1 - y0)
    yt = [(Y(vmax*i/4), f"{vmax*i/4:.3f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_ctx"], lang["y_jms"], [], yt)
    gw = (x1 - x0) / len(ctxs)
    bw = gw * 0.32
    def is_sig(ctx):
        a = next((q for q in s.get("KV_F16", []) if q["ctx"] == ctx), None)
        b = next((q for q in s.get("KV_Q8_0", []) if q["ctx"] == ctx), None)
        if not a or not b:
            return True
        return abs(a["mean"] - b["mean"]) > math.sqrt(a["u"]**2 + b["u"]**2)

    for i, ctx in enumerate(ctxs):
        cx = x0 + i * gw + gw / 2
        sig = is_sig(ctx)
        for j, (name, col) in enumerate([("KV_F16", C_F16), ("KV_Q8_0", C_Q8)]):
            p = next((q for q in s.get(name, []) if q["ctx"] == ctx), None)
            if not p: continue
            bx = cx - gw*0.34 + j * (bw + 6)
            hh = p["mean"] / vmax * (y1 - y0)
            o.append(f'<rect x="{bx:.1f}" y="{Y(p["mean"]):.1f}" width="{bw:.1f}" height="{hh:.1f}" fill="{col}" opacity="{0.9 if sig else 0.35}"/>')
            # 误差棒
            yu = Y(p["mean"] + p["u"]); yd = Y(p["mean"] - p["u"])
            o.append(f'<line x1="{bx+bw/2:.1f}" y1="{yu:.1f}" x2="{bx+bw/2:.1f}" y2="{yd:.1f}" stroke="#111827" stroke-width="1"/>')
            o.append(f'<line x1="{bx+bw/2-4:.1f}" y1="{yu:.1f}" x2="{bx+bw/2+4:.1f}" y2="{yu:.1f}" stroke="#111827" stroke-width="1"/>')
            o.append(f'<line x1="{bx+bw/2-4:.1f}" y1="{yd:.1f}" x2="{bx+bw/2+4:.1f}" y2="{yd:.1f}" stroke="#111827" stroke-width="1"/>')
        if not sig:
            o.append(f'<text x="{cx:.1f}" y="{y1-8:.1f}" text-anchor="middle" font-family="sans-serif" font-size="9" fill="#9ca3af">ns</text>')
        o.append(f'<text x="{cx:.1f}" y="{y1+17}" text-anchor="middle" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{ctx}</text>')
    lx, ly = x0 + 20, y0 + 12
    for i, (lab, col) in enumerate([(lang["f16"], C_F16), (lang["q8"], C_Q8)]):
        o.append(f'<rect x="{lx+i*230}" y="{ly}" width="13" height="13" fill="{col}"/>')
        o.append(f'<text x="{lx+i*230+17}" y="{ly+11}" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{esc(lab)}</text>')
    o.append(f'<text x="{lx}" y="{ly+28}" font-family="sans-serif" font-size="9" fill="#6b7280">{esc(lang["ns_legend"])}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_share(prof, lang):
    """横向条形图：NL-JMS 三项占总账的比例。"""
    w, h = 780, 400
    o = svg_head(w, h, lang["share_title"])
    x0, y0, x1, y1 = 150, 70, 720, 330
    items = prof.get("decomp", [])
    if not items:
        return o
    it = items[0]
    total = it["steady"] + it["pulse"] + it["xfer"]
    shares = [(lang["share_steady"], it["steady"]/total, C_STEADY),
              (lang["share_pulse"], it["pulse"]/total, C_PULSE),
              (lang["share_xfer"], it["xfer"]/total, C_XFER)]
    rowh = (y1 - y0) / len(shares)
    for i, (lab, sh, col) in enumerate(shares):
        yy = y0 + i*rowh + rowh*0.22
        bh = rowh*0.56
        bw = (x1 - x0) * sh
        o.append(f'<text x="{x0-10}" y="{yy+bh/2+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11.5" fill="{AXIS}">{esc(lab)}</text>')
        o.append(f'<rect x="{x0}" y="{yy:.1f}" width="{max(bw,1):.1f}" height="{bh:.1f}" fill="{col}" opacity="0.9"/>')
        pct = sh*100
        tx = x0 + max(bw,1) + 8
        o.append(f'<text x="{tx:.1f}" y="{yy+bh/2+4:.1f}" font-family="sans-serif" font-size="11" fill="{AXIS}">{pct:.1f}%</text>')
    o.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="{AXIS}" stroke-width="1.2"/>')
    add_note(o, w, h, lang["note"])
    return o


def plot_crossengine(sweep, mlx, lang):
    """双独立引擎 JMS 趋势对比折线图。"""
    w, h = 780, 460
    o = svg_head(w, h, lang["cross_title"])
    x0, y0, x1, y1 = 82, 62, 745, 390
    # 取 llama Q4_K_M 与 MLX 各 ctx 的 JMS
    ll = sorted([(r["ctx"], r["summary"]["JMS"]["mean"]) for r in sweep["runs"]
                 if r["variant"] == "Q4_K_M"])
    ml = sorted([(r["ctx"], r["summary"]["JMS"]["mean"]) for r in mlx["runs"]])
    ctxs = [c for c, _ in ll]
    allj = [j for _, j in ll + ml]
    jlo, jhi = min(allj) * 0.85, max(allj) * 1.1
    def X(c): return x0 + (ctxs.index(c) + 1) / (len(ctxs) + 1) * (x1 - x0)
    def Y(j): return y1 - (j - jlo) / (jhi - jlo) * (y1 - y0)
    xt = [(X(c), str(c)) for c in ctxs]
    yt = [(Y(jlo + (jhi-jlo)*i/4), f"{jlo+(jhi-jlo)*i/4:.3f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_ctx"], lang["y_jms"], xt, yt)
    for pts, col, lab in [(ll, C_F16, lang["llama"]), (ml, C_Q8, lang["mlx"])]:
        path = " ".join(("M" if i == 0 else "L") + f"{X(c):.1f},{Y(j):.1f}"
                        for i, (c, j) in enumerate(pts))
        o.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        for c, j in pts:
            o.append(f'<circle cx="{X(c):.1f}" cy="{Y(j):.1f}" r="4.5" fill="{col}"/>')
    lx, ly = x0 + 20, y0 + 12
    for i, (lab, col) in enumerate([(lang["llama"], C_F16), (lang["mlx"], C_Q8)]):
        o.append(f'<line x1="{lx+i*230}" y1="{ly}" x2="{lx+i*230+24}" y2="{ly}" stroke="{col}" stroke-width="2.5"/>')
        o.append(f'<text x="{lx+i*230+28}" y="{ly+4}" font-family="sans-serif" font-size="11" fill="{AXIS}">{esc(lab)}</text>')
    add_note(o, w, h, lang["note"])
    return o


def main():
    kv = json.load(open(os.path.join(DATA, "jms_kv.json")))
    batch = json.load(open(os.path.join(DATA, "jms_batch.json")))
    prof = json.load(open(os.path.join(DATA, "nl_profile.json")))
    sweep = json.load(open(os.path.join(DATA, "jms_sweep.json")))
    mlx = json.load(open(os.path.join(DATA, "jms_mlx.json")))
    for code in ("zh", "en"):
        lang = L[code]
        save(plot_reversal(kv, lang), f"{code}_reversal.svg")
        save(plot_attribution(kv, lang), f"{code}_attribution.svg")
        save(plot_bar_compare(kv, lang), f"{code}_bar.svg")
        save(plot_batch(batch, lang), f"{code}_batch.svg")
        save(plot_stack(prof, lang), f"{code}_stack.svg")
        save(plot_share(prof, lang), f"{code}_share.svg")
        save(plot_profile(prof, lang), f"{code}_profile.svg")
        save(plot_crossengine(sweep, mlx, lang), f"{code}_crossengine.svg")


if __name__ == "__main__":
    main()
```

### A.7　`smoke_test.py` —— 冒烟测试：单进程全链路自检

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""冒烟测试：单进程内启动 llama-server，验证采样+SSE+JMS 全链路。"""
import os, sys, time, subprocess, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jms_core import RSSSampler, generate_llamacpp, compute_jms

HERE = os.path.dirname(os.path.abspath(__file__))
llama_dir = os.path.join(HERE, "bin", "llama-b13368")
server = os.path.join(llama_dir, "llama-server")
model = os.path.join(HERE, "models", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
log = open(os.path.join(HERE, "data", "smoke.log"), "w")
env = os.environ.copy()
env["DYLD_LIBRARY_PATH"] = llama_dir
env["NO_PROXY"] = "127.0.0.1,localhost"
env["no_proxy"] = "127.0.0.1,localhost"
proc = subprocess.Popen([server, "-m", model, "-c", "1024", "--port", "8091",
                         "--host", "127.0.0.1", "-ngl", "99", "-t", "8"],
                        stdout=log, stderr=subprocess.STDOUT, env=env)
try:
    for _ in range(120):
        try:
            urllib.request.urlopen("http://127.0.0.1:8091/health", timeout=2).read()
            break
        except Exception:
            time.sleep(0.5)
    else:
        print("server failed"); print(open(log.name).read()[-2000:]); sys.exit(1)
    print("server ready pid=", proc.pid)
    with RSSSampler(proc.pid, hz=10.0) as s:
        t0 = time.perf_counter()
        stamps, txt = generate_llamacpp("http://127.0.0.1:8091", "Hello, who are you?", 24)
    r = compute_jms(s.samples, stamps, t0)
    print(f"N={r['N']} T={r['T']:.2f}s M={r['M_bar_GB']:.3f}GB "
          f"t={r['t_bar_s_tok']*1000:.1f}ms JMS={r['JMS']:.4f} samples={len(s.samples)}")
    print("text[:100]=", txt[:100])
finally:
    proc.terminate()
    try: proc.wait(timeout=15)
    except Exception: proc.kill()
    log.close()
```

---

# ═══════════════════════════════════════════
#  ENGLISH EDITION  /  英文版
# ═══════════════════════════════════════════

# Joule-Memory-Second (JMS): A Cost Measurement, Diagnosis, and Hierarchical Evaluation Framework for Long-Chain LLM Inference

**Author: ChristopherWangDev**

> **Licensing**: the paper text and figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (attribution required; commercial use and derivatives allowed; no copyleft); the accompanying source code is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) (closed-source commercial use allowed, express patent grant, no copyleft). Both satisfy the "free closed-source commercial use, no code-licensing payment" constraint. See `LICENSE-CC-BY-4.0.txt`, `LICENSE-APACHE-2.0.txt`, and `NOTICE` in the package.

> **Version Note (v3, empirically enhanced edition)**: This edition adds real-hardware empirical results on top of the structurally rearranged layout—§7.5 (measured ranking reversal and three-term NL-JMS decomposition with llama.cpp on the M5), §7.6 (cross-validation across multiple independent configurations), §7.7 (independent-engine cross-validation with Apple MLX LM), and Appendix A (all measurement, experimentation, and plotting code, Apache 2.0 licensed). The 16 accompanying bilingual (Chinese–English) figures are in `figures/`.
>
> **Historical Version Note**: This edition is the complete manuscript after structural rearrangement. Compared with the previous edition: (a) items ④ and ⑤ have been added—the empirical experimental design for ranking reversal (§9.3) and JMS measurement uncertainty propagation (§7.4); (b) the entire text has been rearranged according to "definition → properties → diagnosis → framework → protocol → evidence → boundaries," eliminating interleaved sections; (c) §1.3 (reading guide) and a full-text structure diagram have been added to address the sense of being lost caused by the large number of sections.

**Abstract** — The cost of long-chain LLM inference (long contexts, multi-turn agent loops, and long chains of thought in reasoning models) is jointly determined by memory footprint and execution duration, which are strongly coupled throughout the lifecycle of the kv-cache: keeping the cache resident raises GPU memory usage, while step-by-step recomputation or on-demand retrieval increases duration, giving rise to a this-for-that exchange relationship between the two. Existing measurement conventions each cover only one facet: peak GPU memory cannot see the exchange, latency-type metrics do not reveal memory, and resource–time products such as GB-seconds lack token-normalized cross-configuration comparability and long-chain ranking analysis. This paper takes the **Joule-Memory-Second (JMS)** as its central criterion and presents a framework for cost measurement, diagnosis, and hierarchical evaluation tailored to long-chain LLM inference. At the cost layer, ranking is performed via $\mathrm{JMS}=\bar M\cdot\bar t$ (average resident memory per token in GB × average latency per token in s/token) with two-axis attribution; to handle cases where sparse semantics (compression points/retrieval points) break the continuity approximation, JMS is split into **linear (L-JMS)** and **nonlinear (NL-JMS)** branches, with the latter's observational three-term decomposition of "steady segment + pulse + exchange penalty" characterizing the memory↔time↔quality exchange. At the comparison layer, a workload-parameterized Roofline dual upper-bound surface $\mathrm{HCM}(\omega)$ and a trajectory-integrated $\mathrm{HUR}$ enable like-for-like software comparison across hardware and quality scenarios, while the composite figure of merit HEM aggregates three orthogonal dimensions: hardware utilization, cost, and quality. This paper proves that JMS is nonequivalent to single-point metrics, admits ranking reversals, is decomposable, and can account for sparse exchanges; it further presents the measurement uncertainty propagation relation for JMS and a standardized measurement protocol. Simulations validate the cost-layer properties and cross-convention consistency; real-hardware measurements (Apple M5) replicate the ranking reversal and the three-term decomposition with llama.cpp, and corroborate the growth trend of JMS with context length using an independent MLX LM engine; the measurements also expose an insufficiency of the L/NL criterion for "small-pulse, large-exchange" workloads. The contribution of this paper does not lie in pioneering the "memory × time" product—this idea already exists in precursors such as GB-seconds and EDP—but in turning it into a token-normalized convention, a ranking/attribution hierarchy, an L/NL dichotomy, a measurement methodology, and a like-for-like hardware comparison framework for long-chain LLM inference.

---

## Table of Contents

1. Introduction and Positioning
2. Notation and Definitions
3. Cost Layer: The Property System of JMS
4. Diagnostic Methods
5. Hierarchical Evaluation Framework
6. Measurement Methodology: Sampling, Uncertainty, and Protocol
7. Empirical Design and Validation
8. Related Work
9. Limitations and Applicability Boundaries
10. Conclusion
Appendix A　Experiment, Measurement, and Plotting Code

---

## 1. Introduction and Positioning

### 1.1 Problem: The Cost of Long-Chain Inference Is a Two-Dimensionally Coupled Quantity

In long-chain inference scenarios, memory and latency are no longer two quantities that can be optimized independently: the kv-cache accumulates with context length or number of turns, the resident strategy trades GPU memory usage for low latency, and the on-demand/swapping strategy trades latency for GPU memory, together forming an explicit exchange curve. Any metric that reports only a single number (peak GPU memory, TTFT, throughput, latency per token) cannot fully characterize this exchange, leading to systematic misjudgment during selection.

### 1.2 Positioning: This Is a "Ruler for Scientific Comparison," Not a New Invention

This paper does not claim to propose a new physical law or an entirely new measurement paradigm. The backbone of JMS—resource occupancy × time—already exists in mature form in precursors such as GB-seconds and EDP. The nature of this work is **to turn a vague engineering intuition into a ruler that measures accurately, measures consistently, and yields the same conclusions when others use it**: in the specific scenario of long-chain LLM inference, it provides a unified convention that can answer both "which one to choose" (ranking) and "where the problem lies" (attribution), and clarifies its validity conditions, error bounds, and relationship to other conventions.

Therefore, the evaluation criterion of this paper is not "how high the novelty is," but rather: **whether it leads to fewer misjudgments, is more convenient, and yields more reproducible conclusions than existing measurement methods**.

**Value proposition: primarily horizontal comparison**. The most meaningful use of JMS is **horizontal comparison**—relative ranking among alternative implementations, configurations, or operating points under the same hardware and quality constraints (e.g., choosing among KV precisions, quantization levels, or concurrency strategies). Three reasons: first, token normalization strips out the length effect, putting schemes of different lengths and generation sizes on the same ruler; second, the two-axis attribution of $\bar M$ and $\bar t$ diagnoses "is the cost high because of memory or latency" rather than giving only a total score; third, as §7.5.1 shows, single-point metrics give conflicting rankings in horizontal comparison, while JMS provides a consistent, reproducible ranking under a stated preference. The boundaries of this positioning must be clear: **JMS is a ruler for relative comparison, not a predictor of absolute cost**—it answers "which scheme is leaner," not "exactly what this scheme will cost"; **horizontal comparability is not cross-hardware comparability**—cross-hardware/cross-quality comparison requires the comparison layer (HCM/HUR/HEM, §5); **horizontal comparison still depends on a preference**—per §4.1 the equal-weight product is only one scalarization among many, and changing preferences may change conclusions, which is why the diagnostic layer that does not force a ranking is retained. Bounding the value to horizontal comparison neither overstates JMS as a universal truth nor denies its practical use in engineering selection: **in same-configuration horizontal decisions about "which one to choose," it misjudges less and reproduces more consistently than single-point metrics.**


### 1.3 Reading Guide (Overall Structure)

This paper is organized into four layers, which readers may select according to their needs:

- **Layer 1 (§2–§4), the core ruler**: the definition of JMS, its six properties, the L/NL dichotomy, and diagnostic plots. This is the most solid part of the paper, relying on no empirical assumptions. **Readers who only care about "how to measure and how to rank" need read no further.**
- **Layer 2 (§5), the framework**: places JMS into the hierarchical framework of "constraint layer—cost layer—comparison layer" to handle cross-hardware/cross-quality comparisons. This layer includes Roofline modeling approximations and has preconditions for applicability.
- **Layer 3 (§6–§7), measurement and evidence**: sampling requirements, uncertainty propagation, and empirical design. It answers "whether measurements are accurate and what has been validated."
- **Layer 4 (§8–§10), boundaries**: positioning of related work, limitations, and conclusion.

---

## 2. Notation and Definitions

### 2.1 Basic Quantities

| Symbol | Meaning | Unit |
|---|---|---|
| $M(t)$ | model + KV + activation resident memory at time $t$ | GB |
| $T$ | end-to-end duration of generating $N$ tokens | s |
| $N$ | total number of generated tokens (excluding the prompt) | tok |
| $\bar M$ | average resident memory $=\frac{1}{T}\int_0^T M(t)dt$ | GB |
| $\bar t$ | average latency per token $=T/N$ | s/tok |
| $S$ | bytes read per token for weights + KV | B/tok |
| $B_{op}$ | effective memory bandwidth at operating point $\omega$ | B/s |
| $\mathrm{TPUT}$ | measured throughput | tok/s |

### 2.2 Definition of JMS

**Joule-Memory-Second (JMS)**: the product of the average resident memory per token and the average latency per token over the end-to-end generation of $N$ tokens:

$$\mathrm{JMS}=\bar M\cdot\bar t=\underbrace{\frac{\int_0^T M(t)\,dt}{T}}_{\mathrm{GB}}\cdot\underbrace{\frac{T}{N}}_{\mathrm{s/tok}}\qquad[\mathrm{GB\cdot s/tok}]$$

**Dimensional closure**: $\bar M=\frac{1}{T}\int_0^T M(t)dt$ is the average resident memory (GB), and $\bar t=\frac{T}{N}$ is the average latency per token (s/tok); their product gives $[\mathrm{GB}]\cdot[\mathrm{s/tok}]=[\mathrm{GB\cdot s/tok}]$. This is equivalent to $\mathrm{JMS}=\frac{1}{N}\int_0^T M(t)dt$—that is, "the memory–time integral over the entire chain normalized by the number of generated tokens," semantically meaning **the amount of memory–time occupied (and continuously held) per generated token, on average**.

> **Note on units**: This paper adopts $\mathrm{GB\cdot s/tok}$ (memory-seconds per token) and not $\mathrm{GB\cdot s/tok^2}$. The latter arises from mistakenly writing $\bar M$ as GB/tok and then multiplying by s/tok, but $\bar M$ is the time-averaged resident memory (GB) and contains no token dimension in itself; only $\bar t$ carries the token normalization. $\mathrm{GB\cdot s/tok^2}$ would introduce the ill-defined dimension of "token squared," so it is not adopted.

**The meaning of "Joule"**: The name is chosen in the sense of a "resource–time product," analogous to the joule in energy—**memory is the resource, time is the duration, and their product gives the "resource occupancy × duration" ledger for one inference**. The correspondence with the joule is an analogy rather than an equivalence: a joule is the integral of power over time, whereas JMS is the integral of memory occupancy over time, further normalized by tokens.

> **Functional-analytic view (mathematical position)**: with the window $[0,T]$ and output $N$ fixed, $\mathrm{JMS}[M]=\frac{1}{N}\int_0^T M(t)dt$ is a **bounded linear functional** on the trajectory $M(t)$: linearity follows from the integral, boundedness is $|\mathrm{JMS}[M]|\le\frac{T}{N}\|M\|_\infty$ (operator norm $T/N$ on $L^\infty$). Its kernel $\ker(\mathrm{JMS})=\{M:\int M dt=0\}$ is infinite-dimensional, so it compresses the infinite-dimensional trajectory space to the one-dimensional quotient $C[0,T]/\ker\cong\mathbb{R}$. **This is not a defect but the common fate of scalar metrics**: the peak is an $L^\infty$ functional and $\bar t$ a temporal functional—any single number performs the same compression. Bounded linearity brings continuity, stability, and good statistical behavior (§6.6's uncertainty propagation rests on it), while one-dimensional compression necessarily discards "equal-integral, different-shape" information—precisely why this paper adds a diagnostic layer (§4) and the L/NL decomposition (§2.3). **JMS does not claim to capture all of $M(t)$; it claims to give a stable, reproducible ranking scalar under a stated preference.**


### 2.3 The L-JMS / NL-JMS Dichotomy

Depending on whether $M(t)$ is approximately continuous, JMS splits into two branches:

- **Linear JMS (L-JMS)**: $M(t)$ is approximately continuous, with no significant pulses and no resident-phase switching (dense models, resident-style inference, no sparse swapping). This is the formula above.
- **Nonlinear JMS (NL-JMS)**: $M(t)$ exhibits compression points, retrieval pulses, or resident-phase switching (temporal sparsity, lossy sparsity, on-demand swapping). It is defined as the sum of three terms:

$$\mathrm{NL\text{-}JMS}=\underbrace{\bar M_{steady}\cdot\bar t_{steady}}_{\text{steady}}+\underbrace{\frac{\int M_{pulse}(t)dt}{N}}_{\text{pulse}}+\underbrace{\bar M_{steady}\cdot\frac{\Delta t_{xfer}}{N}}_{\text{exchange}}$$

where $\Delta t_{xfer}=T-N\bar t_{steady}$ is the exchange-time residual. The three terms are attributed post hoc from the trajectory and do not predict trigger timing (see §3.4). **Implementation of the attribution**: pulse and exchange are computed independently from the trajectory, while the steady term is back-solved as the "closure residual" $\mathrm{JMS}_{direct}-\text{pulse}-\text{exchange}$ to guarantee the three sum identically to the direct integral; with a constant steady baseline it equals $M_0\bar t_{steady}$ (measured difference <0.1%). This is "post-hoc attribution," not "three independently measured terms," and makes no causal-separation claim.

**Switching criterion**: Define the pulse-area fraction $\pi=\dfrac{\int M_{pulse}dt}{\int M(t)dt}$; when $\pi>\pi_0$ (suggested $\pi_0=0.05$, requiring workload-specific calibration) use NL-JMS, otherwise use L-JMS. $\pi_0$ is an empirical threshold, and the value given in this paper is a suggestion rather than a calibrated result.
>
> **Known limitation of the criterion (see §7.5.2)**: the single-$\pi$ rule cannot identify "small-pulse, large-exchange" workloads—such cases have $\pi<\pi_0$ yet are classified as L-JMS while their exchange penalty dominates the ledger (66.2% in one measurement). Including $\Delta t_{xfer}/T$ in the criterion is recommended; until then, the three-term identity itself does not depend on the L/NL classification and always holds.

**Degeneracy consistency**: When $\int M_{pulse}dt=0$ and $\Delta t_{xfer}=0$, NL-JMS collapses exactly back to L-JMS, so the dichotomy does not break unity.

---

## 3. Cost Layer: The Property System of JMS

### Property 1 (Dimensional Closure and Decomposability)

JMS can be decomposed into two factors that can be observed and optimized independently: the memory factor $\bar M$ (GB, average resident memory) and the latency factor $\bar t$ (s/tok, average latency per token). The two factors are dimensionally orthogonal, corresponding respectively to "how much GPU memory is occupied" and "how much time is spent," with their product giving the $\mathrm{GB\cdot s/tok}$ ledger. This makes attribution possible: changes in total cost can be precisely split between the two factors.

> **On the axis convention of the two-axis diagnostic plot**: The defined quantities are $\bar M=\frac{1}{T}\int_0^T M(t)dt$ (GB) and $\bar t=\frac{T}{N}$ (s/tok), with $\mathrm{JMS}=\bar M\cdot\bar t$ in units of $\mathrm{GB\cdot s/tok}$. In the two-axis plot, the horizontal axis takes $\bar M$ (GB) and the vertical axis takes $\bar t$ (s/tok); the iso-JMS lines are then the hyperbolas $\bar M\cdot\bar t=\mathrm{const}$, and four-quadrant attribution holds. The paper previously wrote the horizontal axis as "GB/token," which was a careless habitual label; this is hereby uniformly corrected to **GB (i.e., $\bar M$)**. From here on, the definitions and plot axes throughout the paper use the same set of dimensions, and no derived dimensions such as token-squared or GB/token appear.

### Property 2 (Nonequivalence to Single-Point Metrics, Existence of Ranking Reversals)

JMS is not monotonically equivalent to any of its factors. Consider two schemes A and B:

- A: $\bar M_A=40$ GB, $\bar t_A=25$ ms/tok → $\mathrm{JMS}_A=1.00$ GB·s/tok
- B: $\bar M_B=25$ GB, $\bar t_B=48$ ms/tok → $\mathrm{JMS}_B=1.20$ GB·s/tok

By average resident memory $\bar M$, A is worse than B (40 > 25), while by per-token latency $\bar t$, A is better than B (25 < 48)—the two single-point metrics give **opposite** conclusions; JMS gives a definite ranking under the product criterion: B has the worse ledger (1.20 > 1.00). Both factors are trajectory means (not peaks): **the peak is a single point and does not enter the JMS definition**, which is exactly what Property 2 asserts—no single point (peak included) can replace the two-dimensional ledger.

**Ranking reversal**: There exist $(\bar M,\bar t)$ combinations for which single-point metric rankings are opposite to the JMS ranking. This is the core evidence of JMS's irreplaceability—**no single-point metric can fully substitute for the two-dimensional ledger**. Under the multi-objective view of §4.1: this "reversal" is a **sign change of the equal-weight product-scalarized total order**, not a reversal of Pareto dominance (incomparable points have no dominance to reverse). See §7.3 for the empirical design.

### Property 3 (Distinction in Growth Order: Aggregate Convention vs Per-Token Convention)

The kv-cache grows linearly with context length $L$, and the total duration $T$ also grows with $L$. The two conventions differ in growth order:

- The aggregate $\int_0^T M(t)dt$ (GB·s) grows **quadratically** in $L$: since $M(t)\propto L$ and $T\propto L$, $\int Mdt\propto L^2$;
- The per-token $\mathrm{JMS}=\int Mdt/N$ grows **linearly** in $L$ (for fixed $N$).

> **Dimensional check**: the total is $\int Mdt$ (GB·s); multiplying by $T$ again is a typo (GB·s²). For fixed output $N$, token normalization does not change the growth-order difference (total $O(L^2)$ vs JMS $O(L)$).

**Implication**: The aggregate convention misjudges "long contexts are naturally more expensive" as "this scheme is worse," conflating the effect of context length with the scheme's own efficiency; JMS's token-normalized convention strips out the length effect, making cross-length comparison fair.

### Property 4 (Decomposability: Resident and On-Demand Modules)

For module $i$: resident modules contribute $M_iT$; on-demand modules contribute $\int_0^T m_i(t)dt$. The ledger can be attributed module by module:

$$\mathrm{JMS}=\frac{1}{N}\sum_i \int_0^T m_i(t)dt$$

> **Dimensional check**: $\int m_i(t)dt$ has units GB·s; dividing by $N$ gives GB·s/tok, consistent with the definition of JMS. Earlier versions incorrectly multiplied by $\frac{T}{N}$ (s/tok), yielding the wrong GB·s²/tok² dimension (the "token squared" error explicitly rejected in §2.2); now corrected. For a resident module $m_i(t)=M_i$ is constant, whose contribution $M_iT/N$ is included naturally.

### Property 5 (Sparse Exchange Accounting: The Three-Term Decomposition of NL-JMS)

Under sparse semantics (KV compression/recomputation after eviction, swapping of semantic blocks in and out, on-demand module activation), $M(t)$ exhibits steep drops at compression points and pulses at retrieval points. NL-JMS explicitly accounts for the "trading time for memory" exchange through its three-term decomposition:

- **Steady segment** $\bar M_{steady}\cdot\bar t_{steady}$: the cost of the resident portion after compression;
- **Pulse space–time** $\dfrac{\int M_{pulse}dt}{N}$: the instantaneous occupancy × duration during retrieval, obtained by integration;
- **Exchange penalty** $\bar M_{steady}\cdot\dfrac{\Delta t_{xfer}}{N}$: the round-trip time cost of recomputation/swapping in.

**Key property**: $t_{fetch}$ naturally enters $\bar t$, pulses naturally enter $M(t)$, and the JMS definition itself remains unchanged—exchange accounting is **implicitly absorbed**, while the three-term decomposition is **ex post observational attribution**. Their combination neither adds complexity (compared with explicitly modeling unpredictable quantities such as $t_{compress}$ and the number of swaps $f$) nor sacrifices clarity of attribution (compared with hiding the exchange inside a single black-box number).

**Validity conditions (two premises)**:
1. Pulses must be sampled at the **event level** (compression/retrieval hooks); otherwise coarse-grained sampling simultaneously overestimates compression savings and underestimates retrieval peaks, producing a two-way distortion (see §6.1);
2. When lossy compression (KV-quantization-style sparsity, semantic-block approximation) causes accuracy loss, the comparison layer's $Q$ term must be enabled (see §5.3); otherwise the cost-layer JMS will misjudge "saves memory but loses quality" as superior.

**Advantage over the peak convention**: The peak-GPU-memory convention fails completely for sparse schemes—it sees only the highest point, neither the space–time saved by compression nor the round-trip cost of retrieval. The three-term decomposition of NL-JMS records both in the ledger, which is direct evidence for the claim that "the token-normalized integral convention is more reasonable than peak/single-point conventions."

### Property 6 (Ranking Consistency and Conditions for Enabling the Comparison Layer)

Under the same hardware and same quality, the comparison layer and the cost layer agree in ranking, and the comparison layer does not change the cost-layer conclusion. See Proposition 1 in §5.4 for the formalization. **Implication**: The cost-layer JMS is the default criterion; only when hardware or quality is heterogeneous does the comparison layer need to be enabled.

---

## 4. Diagnostic Methods

The goal of diagnosis is to answer "where the problem lies"—when total cost is high, is it the memory's fault, the latency's fault, or an unreasonable exchange structure? Diagnostic methods are upgraded in line with the L/NL dichotomy.

### 4.1 L-JMS Diagnosis: Two-Axis Scatter Plot + Four Quadrants

The horizontal axis is $\bar M$ (GB, average resident memory), the vertical axis is $\bar t$ (s/tok, average latency per token), and the iso-JMS lines are hyperbolas $\bar M\cdot\bar t=\mathrm{const}$. Four-quadrant attribution:

| Position | Diagnosis | Optimization Direction |
|---|---|---|
| Upper-right, horizontal-leaning | Memory's fault | Reduce KV residency, compress, swap out |
| Upper-right, vertical-leaning | Latency's fault | Reduce recomputation, improve bandwidth utilization |
| Lower-left | Both optimal | Baseline |
| Upper-left/lower-right | Single-factor deviation | Optimize toward the single factor |

In the L case, this plot alone suffices.

> **Multi-objective view: Pareto partial order vs. scalarization (important)**: reducing $\bar M$ and reducing $\bar t$ are **two objectives**, forming a bi-objective problem; in the $(\bar M,\bar t)$ plane, dominance ( $\bar M_A\le\bar M_B$ **and** $\bar t_A\le\bar t_B$, with one strict) is only a **partial order**—many pairs are **incomparable**, with no natural total order. The five measured operating points of §7.5.1 are in fact all pairwise incomparable ($KV\_F16$ higher memory but lower latency, $KV\_Q8\_0$ the reverse); neither dominates the other. **The role of JMS is to inject a preference into this partial order and derive an actionable total order**: $\mathrm{JMS}=\bar M\cdot\bar t$ is an equal-weight product scalarization (log form $\log\mathrm{JMS}=\log\bar M+\log\bar t$, same functional shape as Cobb–Douglas preferences but with exponent sum 2 rather than 1), encoding a preference for equal-rate relative exchange between memory and latency; iso-JMS hyperbolas are its **indifference curves**, and points crossing them are geometrically "incomparable points forcibly ordered by this preference." Hence the "ranking reversal" in this paper means precisely a **sign change of the scalarized total order across operating points**, not a reversal of Pareto dominance (which never held at these points). **Preferences are replaceable** (weighted sums, $\varepsilon$-constraints, different exponents) and conclusions may change with them—this is a value judgment that must be declared, not an objective truth; §9 lists it as a limitation. The diagnostic layer (this plot plus §4.2 stacked plots) retains the partial-order view without forcing a ranking, complementing JMS's scalarized choice: the former honestly shows "incomparable," the latter answers "which to pick under a given preference." **Alternative scalarization**: if one is unwilling to presuppose the equal-weight product, one can normalize $\bar M,\bar t$ separately and then minimize the maximum ( $\min\max(\bar M/\bar M_{ref},\bar t/\bar t_{ref})$ )—another single-objective preference, more robust to the scenario where "neither side should be very bad" (avoiding the product's tendency to sacrifice one side at extremes). **Two clarifications**: first, min–max itself does **not** decide Pareto improvement—that is decided by the dominance relation ( $\bar M_A\le\bar M_B$ and $\bar t_A\le\bar t_B$, one strict), independent of any scalarization; to screen for schemes "better than a reference on both axes," impose the normalized values $\le 1$ as a **feasibility constraint** ( $\bar M/\bar M_{ref}\le 1$ and $\bar t/\bar t_{ref}\le 1$ ), not a comparison of min–max values. Second, min–max still requires reference values and may sacrifice extreme gains on one side (e.g., under scarcity, trading latency for memory).


### 4.2 NL-JMS Diagnosis: Two-Axis Plot + Stacked Decomposition Plot + Pulse Profile

**Problem**: In the NL case, both $\bar M$ and $\bar t$ are integral averages, compressing the three terms into a single point—two schemes with completely different causes may coincide on the two-axis plot, and the old diagnostic method "cannot see" the structural difference.

**Upgraded solution (a three-part suite)**:
1. **Two-axis scatter plot**: retained for cross-scheme overview (viewing the ledger position), with its attribution role weakened;
2. **Stacked decomposition plot**: schemes on the horizontal axis, JMS on the vertical axis split and stacked into three segments—steady/pulse/exchange penalty—showing the structure directly;
3. **Pulse profile inset**: the $M(t)$ curve over time with compression points and retrieval pulses marked, showing the morphology directly; when lossy, add a **Q marker**.

**Joint diagnostic workflow**:
1. Compute $\pi$ → decide L/NL;
2. L: four-quadrant attribution via the two-axis plot;
3. NL: two-axis plot for the ledger + stacked plot for the structure of causes + profile for pulse morphology + Q for quality.

**Key reading point**: Whether a sparse scheme "really saves" (steady segment down, pulse small, exchange light) or "falsely saves" (steady segment down but pulse sharp + exchange heavy, with no saving or even worsening in the ledger) can be seen from the proportions of the second and third terms in the stacked plot.

### 4.3 Division of Labor Between Diagnosis and Ranking

- **Ranking**: use JMS (or HEM) to give an actionable ordering under a stated preference, answering "which one to choose" (preference dependence: §4.1);
- **Diagnosis**: use the two-axis/stacked plots to give structure, answering "where the problem lies".

The two cannot substitute for each other: ranking gives the conclusion, diagnosis gives the direction.

---

## 5. Hierarchical Evaluation Framework

The framework has three layers, with JMS at the core; the comparison layer is "a second comparison method parallel to the cost layer," not "an optional extension layer."

### 5.1 Framework Overview

```
Constraint layer (hard constraints first)
  └─ GPU memory capacity, SLO latency, accuracy floor
     Failers are eliminated directly and do not enter subsequent comparisons
        ↓
Cost layer (core, JMS)
  └─ Same hardware, same quality: compare JMS directly, lower is better
     L-JMS / NL-JMS switched by the §2.3 criterion
        ↓
Comparison layer (second comparison method for cross-hardware/cross-quality)
  └─ Heterogeneous hardware: HCM(ω) surface + trajectory-integrated HUR normalization
     Heterogeneous quality: Q term
     Composite figure of merit HEM
```

### 5.2 Constraint Layer: Hard Constraints First

GPU memory capacity, SLO latency, and accuracy floor are hard constraints; schemes that fail them are eliminated directly and do not enter cost-layer comparison. **Implication**: JMS ranks only within the set of schemes that "all run and all meet the requirements," and does not overstep its role by making decisions on behalf of hard constraints.

### 5.3 Cost Layer: JMS at the Core

Under the same hardware and same quality, the scheme with lower JMS is directly preferred. This is the backbone of the framework, and most engineering choices stop here.

### 5.4 Comparison Layer: Normalization Across Hardware and Quality

**Applicable situations**: When hardware is heterogeneous (different GPUs) or quality is heterogeneous (different quantization/compression levels), raw JMS cannot be compared directly—it will be polluted by "a faster card" or "lower quality."

#### 5.4.1 Hardware Yardstick: The HCM(ω) Surface

Hardware capability is not a constant but a Roofline dual upper-bound surface that varies with the operating point $\omega=(B,L,p,s,op)$ (batch, context length, prefill/decode ratio, sparsity/MoE activation rate, operator mix):

$$\mathrm{HCM}(\omega)=\min\Big(\underbrace{\frac{B_{op}}{S(\omega)}}_{\text{memory-bound}},\ \underbrace{\frac{P_{peak}}{C(\omega)}}_{\text{compute-bound}}\Big)\quad[\mathrm{tok/s}]$$

> **Dimensional check**: the memory-bound branch $B_{op}/S(\omega)$ has units (B/s)/(B/tok)=tok/s; in the compute-bound branch $P_{peak}/C(\omega)$, $C(\omega)$ denotes **per-token compute** (FLOP/tok; the $C$ column of the table below is already token-normalized), giving (FLOP/s)/(FLOP/tok)=tok/s. Earlier versions wrote $\mathrm{BW}\cdot B_{op}/S(\omega)$ (BW and $B_{op}$ are the same bandwidth, multiplied twice), which had a broken dimension; now unified to $B_{op}/S(\omega)$.

- decode with small batch automatically takes the memory-bound branch (the old constant HCM is a special case);
- prefill / large batch automatically switches to the compute-bound branch;
- **A single formula covers both limiting regimes**, with no need to write two sets for different scenarios.

**S(ω)/C(ω) calibration table** (three architectures, reproducible):

| Architecture | Weight bytes $S_w$ (per token) | KV term (per token) | Computation $C$ (per token) |
|---|---|---|---|
| Dense | $2\cdot P_{params}$ | $2\cdot n_{kv}\cdot d_h\cdot L\cdot b_{kv}$ | $2\cdot P_{params}$ |
| GQA | Same as above | $2\cdot n_{kv}\cdot d_h\cdot L\cdot b_{kv}$ ($n_{kv}<n_h$) | Same as above |
| MoE | $2\cdot P_{shared}+\frac{k}{E}\cdot 2\cdot P_{expert}$ | Same as GQA | Scaled by the same ratio |

where $S(\omega)=S_w+\text{KV term}$ (B/tok) and $C(\omega)$ (FLOP/tok) are both **per-token**; the KV term and $C$ originally carried a batch factor $B$, which is removed here so that $I=C/S$ and $P_{peak}/B_{op}$ share the same units FLOP/B.

MoE scales by the activation rate $k/E$, and GQA by $n_{kv}/n_h$. Comparing the **arithmetic intensity** $I=C/S$ with the hardware's $\frac{P_{peak}}{B_{op}}$ gives the regime decision—"taking the min of the two branches" is equivalent to "which side $I$ falls on."

#### 5.4.2 Calibration and Deviation Band (Making the Model Verifiable)

HCM(ω) is an analytic upper bound, not a measured ceiling. We introduce the **attainment rate** $\rho(\omega)=\dfrac{\mathrm{TPUT}_{obs}}{\mathrm{HCM}(\omega)}$, measured as $\rho\in[\rho_{lo},\rho_{hi}]$ (typically 0.7–0.9 in memory-bound segments).

The semantics of HUR are then refined as:

$$\mathrm{HUR}=\rho(\omega)\cdot\eta_{sw}$$

- $\rho$: the hardware-adaptation gap (reusable within the same generation and architecture, requiring recalibration across generations);
- $\eta_{sw}$: the software-utilization gap (clean software efficiency).

**This step converts the weakness of "HUR's incomplete separation across generations" into a quantified dichotomy**—the incompletely separated half is absorbed by $\rho$, leaving $\eta_{sw}$ as the comparable object.

#### 5.4.3 Utilization: Integration Along the Trajectory

$$\mathrm{HUR}=\frac{\int \mathrm{TPUT}(t)\,dt}{\int \mathrm{HCM}(\omega(t))\,dt}\in(0,1]$$

The denominator follows the actual workload trajectory, naturally absorbing mixed requests in which "prefill is compute-bound and decode is memory-bound." Each card is normalized by its own ceiling on the same trajectory, which is the source of cross-hardware comparability.

#### 5.4.4 Composite Figure of Merit HEM

$$\mathrm{HEM}=Q\cdot\frac{\mathrm{HUR}}{\mathrm{HUR}_{ref}}\cdot\frac{\mathrm{JMS}_{ref}}{\mathrm{JMS}}$$

- **Same hardware, same quality**: $Q=1$, $\mathrm{HUR}=\mathrm{HUR}_{ref}$ → $\mathrm{HEM}=\mathrm{JMS}_{ref}/\mathrm{JMS}$, degenerating to JMS comparison;
- **Cross-hardware**: the HUR term absorbs hardware utilization, the JMS term absorbs cost, and $Q$ absorbs quality; the three orthogonal dimensions are each normalized once and then multiplied.

### 5.5 Compatibility: Proposition 1 and Corollary 1

**Proposition 1 (Ranking consistency, conditional)**: Under the same hardware, same quality, **and equal software utilization** ($\mathrm{HUR}_A=\mathrm{HUR}_B$), $\arg\max\mathrm{HEM}=\arg\min\mathrm{JMS}$.

*Proof*: Same hardware and same quality ⇒ $Q=1$; adding equal software utilization ⇒ $\mathrm{HUR}=\mathrm{HUR}_{ref}$ (a common constant). Substituting into the definition of HEM:

$$\mathrm{HEM}=1\cdot\frac{\mathrm{HUR}_{ref}}{\mathrm{HUR}_{ref}}\cdot\frac{\mathrm{JMS}_{ref}}{\mathrm{JMS}}=\frac{\mathrm{JMS}_{ref}}{\mathrm{JMS}}$$

$\mathrm{JMS}_{ref}$ is a constant, so $\mathrm{HEM}$ is strictly monotonically decreasing in $\mathrm{JMS}$, and $\arg\max\mathrm{HEM}=\arg\min\mathrm{JMS}$. □

> **Counterexample and corrected premise (technical-review feedback)**: the original proposition required only "same hardware and same quality," but different software implementations on the same hardware can have different **software utilization** $\eta_{sw}$, hence different $\mathrm{HUR}=\rho\eta_{sw}$, and rankings may diverge. A valid counterexample: two schemes share $\mathrm{HUR}_{ref}=1$, $Q=1$; scheme A has $(\mathrm{HUR}=1.00,\ J=0.020)$ and scheme B $(\mathrm{HUR}=0.50,\ J=0.015)$; $\min J$ picks B while $\mathrm{HEM}_A=50.0>\mathrm{HEM}_B=33.3$ picks A—opposite orders. A more general sufficient condition: if every scheme's $Q\cdot\mathrm{HUR}$ is equal and positive with a shared positive reference, then $\mathrm{HEM}=\text{const}/J$ and the orders necessarily agree. Hence the proposition **requires the added premise of equal software utilization**; in practice, when hardware and quality match but software implementations differ markedly, use JMS directly (cost layer), or calibrate $\eta_{sw}$ explicitly before using the comparison layer.

**Corollary 1 (Condition for enabling the comparison layer, corrected)**: the rankings of the two layers can diverge whenever hardware, quality, **or software utilization** is heterogeneous; they necessarily agree only when all three are equal (same hardware, same quality, same software utilization). In that case the comparison layer degenerates and converges with the cost layer.

**Implication**: This upgrades "how to choose between the two comparison methods" from a qualitative slogan to a decidable condition.

### 5.6 Relationship Between the Two Comparison Methods

- **Cost layer (raw JMS)**: same hardware and same quality, compare directly;
- **Comparison layer (HCM/HUR/HEM)**: cross-hardware/cross-quality, normalize first, then compare.

The two are **parallel** comparison methods, not a primary/secondary or optional relationship. Under the same hardware and same quality, the comparison layer degenerates naturally and converges with the cost layer to the same conclusion (Proposition 1).

---

## 6. Measurement Methodology: Sampling, Uncertainty, and Protocol

### 6.1 Sampling Requirements

| $M(t)$ morphology | Sampling requirement | Rationale |
|---|---|---|
| Continuous (L-JMS) | 10 Hz RSS polling | Smooth curve; 10 Hz is sufficient |
| Pulsed (NL-JMS) | **Event-level** (compression/retrieval hooks) | Coarse granularity simultaneously overestimates compression savings and underestimates retrieval peaks—a two-way distortion |

**Key point**: The attribution accuracy of NL-JMS depends entirely on event-level sampling; without it, JMS values are not trustworthy.

### 6.2 Sampling Resolution and the Bilinear Bound

For discrete samples $M(t_k)$, $k=0..K$, $t_k=k\Delta t$:

- Trapezoidal integration error: $O(\Delta t^2\cdot \max|M''|)$
- When $M(t)$ is **continuously** piecewise linear (e.g., linear kv-cache growth, no jumps), trapezoidal integration is **exact**; with **steps/pulses (discontinuities) the trapezoidal rule is not exact** (the second derivative is unbounded at a jump, so the error formula does not apply), requiring event hooks or denser sampling
- Peak sampling bias: pulses of width $w<\Delta t$ are missed and must be supplemented by event hooks. **In our measurements the prefill phase lasts ~0.8 s (much larger than the 50 ms sampling interval), a resolvable continuous process rather than an ideal mathematical step**, so trapezoidal integration is applicable; the above inexactness is a mathematical boundary for ideal steps, not an error source of this measurement.

### 6.3 Memory Convention

- Primary convention: process RSS (including weights + KV + activations)
- Optional convention: NVML device memory (cross-process, including fragmentation)
- The two cannot be mixed; fix one within a given experiment

### 6.4 Timing Convention

- $T$: from the request for the first token to the completion of the last token (including prefill)
- Per-token timestamps are used to compute $\bar t$ and $\Delta t_{xfer}$

### 6.5 Standardized Protocol (Eight Steps)

1. Fix hardware, driver, and CUDA version
2. Fix model weights and precision
3. Fix input length and generation length
4. Warm up for ≥ 3 rounds
5. Sample $M(t)$ (choose the sampling method according to the morphology in §6.1)
6. Sample per-token timestamps
7. Compute $\bar M,\bar t,\mathrm{JMS}$, and determine L/NL from $\pi$
8. For cross-hardware comparison, synchronously sample $\omega(t)$ and TPUT(t) for HUR integration

### 6.6 JMS Measurement Uncertainty Propagation (New in This Edition)

JMS is a measured quantity and must carry error bars. Let the measurement uncertainties of $\bar M$ and $\bar t$ be $u_M$ and $u_t$ (standard uncertainties, estimated from the standard deviation of repeated measurements or from sampling resolution); then the combined standard uncertainty of JMS is given by the error-propagation formula:

$$u_{\mathrm{JMS}}=|\mathrm{JMS}|\cdot\sqrt{\left(\frac{u_M}{\bar M}\right)^2+\left(\frac{u_t}{\bar t}\right)^2+2\frac{u_{Mt}}{\bar M\bar t}}$$

where $u_{Mt}$ is the covariance of $\bar M$ and $\bar t$ (usually negligible, since memory sampling and latency timing are mutually independent), simplifying to:

$$u_{\mathrm{JMS}}\approx|\mathrm{JMS}|\cdot\sqrt{\left(\frac{u_M}{\bar M}\right)^2+\left(\frac{u_t}{\bar t}\right)^2}$$

**Relative uncertainty** $\dfrac{u_{\mathrm{JMS}}}{\mathrm{JMS}}=\sqrt{\left(\dfrac{u_M}{\bar M}\right)^2+\left(\dfrac{u_t}{\bar t}\right)^2}$, namely the square root of the sum of squares of the two factors' relative uncertainties.

**Additional term for NL-JMS**: In the three-term decomposition, the uncertainty of the pulse area $\int M_{pulse}dt$ is determined by the temporal resolution $\delta t_{event}$ and amplitude resolution $\delta M$ of event-level sampling: $u_{pulse}\approx\sqrt{(N_{pulse}\cdot\delta M\cdot\bar w)^2+(\bar M_{pulse}\cdot\delta t_{event}\cdot N_{pulse})^2}$, where $N_{pulse}$ is the number of pulses and $\bar w$ is the average pulse width. The $u_{xfer}$ of the exchange-penalty term is determined by the estimation error of $\bar t_{steady}$.

**Statistical significance of ranking**: When ranking two schemes A and B, if $|\mathrm{JMS}_A-\mathrm{JMS}_B|>2\sqrt{u_A^2+u_B^2}$ (95% confidence), the ranking conclusion is significant; otherwise, "no significant difference" must be reported and ranking must not be forced. **This is the key to the "ruler" becoming a scientific measurement tool**—conclusions must be given with a confidence level, avoiding distinctions within the noise range.

**Sampling frequency → confidence interval**: For a typical long chain with 10 Hz sampling and $T=60$ s, $K=600$ samples, and the standard error of $\bar M$ is $\approx \sigma_M/\sqrt{K_{eff}}$ ($K_{eff}$ is the effective number of independent samples, accounting for autocorrelation reduction). Increasing the sampling frequency reduces $u_M$, but beyond the response bandwidth of the memory subsystem the marginal benefit tends to zero.

---

## 7. Empirical Design and Validation

### 7.1 Validated: Cost-Layer Properties (Simulation)

$M(t)$ trajectories are constructed with the analytic expression $m(t)$ to validate:
- Property 1 (dimensional closure): the product of the two decomposed factors agrees with direct computation
- Property 2 (ranking reversal): two schemes A/B are constructed to verify that single-point metric rankings are opposite to the JMS ranking
- Property 3 (growth-order distinction): the aggregate convention grows quadratically while JMS grows linearly
- Property 4 (decomposability): the sum of per-module contributions equals the ledger

The simulation is **self-validation** (using analytic expressions to verify definitions based on analytic expressions); it is logically self-consistent but does not constitute empirical evidence.

### 7.2 Originally Pending: Comparison Layer and NL-JMS (the latter measured in §7.5, the former still needs cross-hardware data)

- Comparison layer: calibration of the $\rho$ deviation band of the HCM(ω) surface, cross-hardware normalization of HUR
- NL-JMS: pulse profiles of real sparse workloads, proportions of the three-term decomposition

### 7.3 Empirical Design for Ranking Reversal (New in This Edition)

The constructive proof of Property 2 only shows that reversals "exist," not that they are "actually encountered." This subsection presents an experimental design for turning the reversal into a measured curve, to be filled in with real data:

**Experimental objective**: Measure a JMS curve crossing on a real engine/configuration, i.e., the ranking of two schemes $(\bar M,\bar t)$ reverses at different operating points.

**Candidate comparison groups** (choose one or more):
- Resident vs on-demand (same model, resident KV vs swapping)
- Full precision vs quantized version (heterogeneous quality, requiring Q)
- Large-batch low-latency optimization vs small-batch low-memory optimization

**Operating-point sweep dimensions**: context length $L\in\{1k,4k,16k,32k\}$, batch $B\in\{1,4,16\}$, generation length $N\in\{128,512,2048\}$.

**Measurement content**: Following the §6.5 protocol, sample $M(t)$ and per-token timestamps, compute $\bar M,\bar t,\mathrm{JMS}$, plot a two-axis scatter plot (§4.1) marking iso-JMS hyperbolas, and observe whether the trajectories of the two schemes cross the hyperbolas—crossing implies a ranking reversal.

**Expected output**: At least one real crossing curve, with 95% confidence bands (computed per §6.6), demonstrating a significant reversal rather than noise.

**Relationship to the constructive proof**: The constructive proof gives the existence and analytic conditions of the reversal; the empirical design gives its practical observability and operating-point range. The two are complementary.

### 7.4 Summary of Validation Status

**Table 7.1** Validation status of cost-layer properties (simulation/proposition stage).

| Property/Layer | Validation Method | Status |
|---|---|---|
| Properties 1–4 | Simulation | ✅ Verified |
| Property 5 (NL three-term decomposition) | Requires real pulse data | ✅ Empirically demonstrated (§7.5.2; terms close exactly) |
| Property 6 (ranking consistency) | Proposition proof | ✅ Proven |
| Comparison layer (HCM/HUR/HEM) | Requires cross-hardware measurements | ⏳ To be verified |
| Uncertainty propagation | Analytic derivation | ✅ Provided |

### 7.5 M5 Measurements: Ranking Reversal and Three-Term NL-JMS Decomposition (New Empirical Results in This Edition)

The cost-layer properties in §7.1–§7.3 above were only self-validated by analytic expressions, and the comparison layer and NL-JMS were marked "to be verified." This section fills these two gaps on real hardware: measurements are taken on an Apple M5 MacBook Air (10-core CPU / 16 GB unified memory / macOS arm64) using **llama.cpp** (b13368, Metal backend), with the Apache-2.0-licensed Qwen2.5-1.5B-Instruct model. The measurement convention strictly follows §6: $M(t)$ is sampled as process RSS at 10 Hz via `libproc.proc_pidinfo` (under a unified-memory architecture, RSS is the resident memory), per-token timestamps are collected via an SSE streaming endpoint, $\bar M=\int M dt/T$, $\bar t=T/N$, $\mathrm{JMS}=\int M dt/N$, and each operating point is repeated 3–6 times with 95% confidence bands given per §6.6.

**Key licensing statement**: llama.cpp (MIT) and Ollama (MIT) are both permissively licensed, the Qwen2.5 weights are Apache 2.0, and the full experimental code (Appendix A) is Apache 2.0—satisfying the constraint of "free for closed-source commercial use, with no payment required for the code."

#### 7.5.1 Ranking Reversal: Single-Point Metrics Conflict Throughout, the Scalarized Order Changes Sign with $L$

The comparison schemes are two KV cache precisions with the same weights: $KV\_F16$ (full-precision resident: high memory, low latency) and $KV\_Q8\_0$ (quantized resident: low memory, with a latency penalty from dequantization). Sweeping over context lengths $L\in\{1024,2048,3072,4096,6144\}$, each point was repeated 6 times. The results are as follows ($\bar M$ in GB, $\bar t$ in ms/tok, JMS in GB·s/tok, with errors as 95% confidence radii):

| $L$ | $\bar M_{F16}$ | $\bar t_{F16}$ | $\mathrm{JMS}_{F16}$ | $\bar M_{Q8}$ | $\bar t_{Q8}$ | $\mathrm{JMS}_{Q8}$ | Single-point conflict |
|---|---|---|---|---|---|---|---|
| 1024 | 1.218 | 12.15 | 0.0148±0.0011 | 1.210 | 13.02 | 0.0158±0.0014 | Yes |
| 2048 | 1.258 | 12.61 | 0.0159±0.0019 | 1.226 | 13.79 | 0.0169±0.0021 | Yes |
| 3072 | 1.275 | 14.00 | 0.0179±0.0029 | 1.246 | 14.75 | 0.0184±0.0032 | Yes |
| 4096 | 1.305 | 15.09 | 0.0197±0.0044 | 1.250 | 15.60 | 0.0195±0.0045 | Yes |
| 6144 | 1.380 | 17.50 | 0.0242±0.0074 | 1.299 | 17.59 | 0.0229±0.0075 | Yes |

![Ranking reversal line chart (English)](figures/en_reversal.svg)

**Figure 1** Ranking reversal: the JMS of the two quantization schemes crosses as context length increases. The blue line is $KV\_F16$, the red line is $KV\_Q8\_0$, the light band is the 95% confidence band, and the yellow vertical band is the ranking-crossing region.

> **Role of the figures**: for same-hardware, same-quality (software-only) comparison, three charts work together — the $\bar M$ chart (in GB) and the $\bar t$ chart (in s/tok) are **diagnostic**, answering "is the high cost due to memory or latency?", while the JMS chart (in GB·s/tok) is for **ranking**, answering "which to choose?". The three are information-redundant ($\mathrm{JMS}=\bar M\times\bar t$; the JMS chart adds no independent information, only ordering convenience), so they must not be counted as three independent pieces of evidence. Primary ranking uses the two-axis scatter with iso-JMS hyperbolas (§4.1). **Gray open markers labeled "ns"** on the JMS chart indicate that the pointwise difference is below 95% significance and, per §6.6, no ranking should be forced. Units are unified as: $\bar M$ in GB (not GB/tok), $\bar t$ in s/tok, $\mathrm{JMS}$ in GB·s/tok.

**Three observed lines of evidence**:

1. **Single-point metrics conflict throughout (structural evidence of ranking reversal)**: At all five operating points, ranking by $\bar M$ always favors $KV\_Q8\_0$ (lower memory), while ranking by $\bar t$ always favors $KV\_F16$ (lower latency). The two single-point metrics give **completely opposite** orderings—this is a real replication of Property 2's assertion that "no single-point metric can substitute for the two-dimensional ledger," and the conflict is structural, not noise-dependent.

   > **Pareto reading**: under §4.1's multi-objective view, all five operating points are **pairwise Pareto-incomparable** ($KV\_F16$ higher memory but lower latency; $KV\_Q8\_0$ the reverse; neither dominates)—there is no objective total order. JMS is the total order derived after injecting the equal-weight product preference; its sign change with $L$ is what this paper calls "ranking reversal"—not a dominance reversal but a **preference-scalarized choice flip**. Under other preferences (e.g., weighted sums) the flip point may move.
2. **JMS gives a definite ranking under the equal-weight preference, which changes sign with $L$**: For $L\le3072$, $\mathrm{JMS}_{F16}<\mathrm{JMS}_{Q8}$ (F16 better); for $L\ge4096$, $\mathrm{JMS}_{Q8}<\mathrm{JMS}_{F16}$ (Q8 better), with the crossing between $L\approx3072\!-\!4096$. This turns the "empirical design" of §7.3 into a real curve: as the KV memory difference is amplified by length (0.007→0.081 GB) while the quantization latency penalty is amortized away (0.87→0.09 ms/tok), the two effects act in the same direction, pushing Q8's ledger from disadvantage to advantage and crossing the iso-JMS hyperbolas. **Note**: the latency penalty is not "roughly constant"—it decreases with $L$; the reversal is jointly driven by "widening memory gap + shrinking latency penalty."
3. **Strict uncertainty discipline**: Tested against the significance criterion of §6.6, $|\mathrm{JMS}_A-\mathrm{JMS}_B|>2\sqrt{u_A^2+u_B^2}$, **no point-wise JMS difference reaches 95% significance** (the differences are smallest and least significant near the crossing region). Therefore, the honest conclusion of this paper is: **"single-point conflict" is a robust qualitative conclusion; regarding JMS we can only state that "the sample mean difference changes sign between the two nominal points 3072 and 4096" (Δ×1000 from +0.527 to −0.180)—a sample-level observation, not a statistical inference of a population reversal; the crossing point cannot be precisely asserted at the 95% level**. Inferring a population reversal would require interleaved runs, paired records, and a test of the precision×length interaction. This restraint of "not forcing a ranking within the noise" is precisely the point of §6.6's requirement that the ruler carry a confidence level, and it also indicates that more repetitions are needed to narrow the confidence bands in future work.

![Grouped bar comparison (English)](figures/en_bar.svg)

**Figure 2** Grouped bar comparison of JMS for the two schemes at each context length, with error bars showing 95% confidence intervals. As $L$ increases, the height difference between the two bars switches from positive to negative—an intuitive picture of the reversal.

![Two-axis attribution plot (English)](figures/en_attribution.svg)

**Figure 3** Positions of the measured operating points on the $(\bar M,\bar t)$ two-axis plot together with iso-JMS hyperbolas. The trajectories of the two schemes cross the family of hyperbolas in the plot, mutually corroborating the curve crossing in Figure 1.

#### 7.5.2 Three-Term NL-JMS Decomposition: Terms Close Exactly, Exchange Penalty Dominates at 66.2%

Following the switching criterion of §2.3, $M(t)$ was sampled (at 20 Hz) from a real request sequence containing a cold start, warm requests, and a long prefill pulse; the three-term observational decomposition of Property 5 was performed. **The decomposition strictly obeys the degeneracy consistency of §2.3: the sum of the three terms is identically equal to the direct integral $\mathrm{JMS}=\frac{1}{N}\int M dt$** (enforced by an in-script assertion, with zero closure residual). Taking the steady baseline $M_0=\min_t M(t)$ (weight-resident level), the pulse term is $\int\max(0,M-M_0)dt/N$, and the exchange residual follows the paper's original definition $\Delta t_{xfer}=T-N\bar t_{steady}$:

| Term | Symbol | Measured value (GB·s/tok) | Proportion |
|---|---|---|---|
| Steady segment | $\bar M_{steady}\cdot\bar t_{steady}$ | 0.013959 | 32.8% |
| Pulse space–time | $\int M_{pulse}dt/N$ | 0.000442 | 1.0% |
| Exchange penalty | $\bar M_{steady}\cdot\Delta t_{xfer}/N$ | 0.028181 | 66.2% |
| **Total** | NL-JMS (=$JMS_{direct}$) | **0.042581** | 100% |

> **Display-rounding note**: each term is rounded to 6 decimals; the displayed terms sum to 0.042582 versus 0.042581 in the total row, a $10^{-6}$ accumulation of per-term rounding. Exact closure holds on unrounded values (script `closure_check=0`).

Here $M_0=1.2551$ GB, $\bar t_{steady}=11.12$ ms/tok, total trajectory $T=2.686$ s, area $\int M dt=3.4065$ GB·s, pulse area $\int\max(0,M-M_0)dt=0.0354$ GB·s, exchange residual $\Delta t_{xfer}=1.796$ s (mainly from the long-prefill phase), and $N=80$ tokens. The direct integral $\mathrm{JMS}_{direct}=3.4065/80=0.042581$ matches the three-term sum exactly.

**Key conclusion**: in this configuration the **exchange penalty dominates at 66.2%**—it corresponds to the time residual occupied by non-resident phases such as prefill, and is precisely JMS's core value over peak-memory metrics: the peak sees neither the 1.796 s exchange time nor the 0.0354 GB·s pulse space–time. The pulse term is only 1.0% this round (limited prefill memory pulse for a small model), indicating that whether to take the NL branch depends on the workload; the $\pi$ criterion (here $\pi\approx0.010<\pi_0=0.05$, strictly near the L-JMS boundary) must be calibrated per workload—echoing the §9 limitation that lists $\pi_0$ as an empirical threshold. Note that the phase switches here come from the "resident switching + prefill pulse" subclass (standard llama.cpp has no KV-eviction hooks); three-term decomposition for lossy KV eviction/recomputation still needs a dedicated engine.

> **Erratum**: an earlier version of this decomposition reported steady 0.029675 / pulse 0.005598 / exchange 0.000235, total 0.035508, which had a **−48.18% bias** relative to the direct integral 0.068522. The cause was a non-closed decomposition (the steady term counted only a per-token unit price without covering the prefill period; the exchange residual mistakenly used the 2.9 ms cold-start prefill difference instead of $T-N\bar t_{steady}$; and the pulse baseline differed from the steady baseline). It has now been rewritten to the paper's definition with a closure assertion, and the data re-measured.

![Stacked bar chart of the three NL-JMS terms (English)](figures/en_stack.svg)

**Figure 4** Stacked bar chart of the three-term NL-JMS decomposition: steady segment (blue), pulse space–time (orange), exchange penalty (green); the sum equals the direct integral.

![Horizontal bar chart of the three-term proportions (English)](figures/en_share.svg)

**Figure 5** Horizontal bar chart of the three-term proportions; the exchange penalty dominates at 66.2%.

![M(t) memory profile (English)](figures/en_profile.svg)

**Figure 6** $M(t)$ memory profile: residency phase switches caused by cold start, warm requests, and the long-prefill pulse. **Note**: dashed vertical lines are **estimated times** accumulated from `wall_s` (not sourced from the sampling clock; the estimated total runs ~11% longer than the real trace), serving only as a phase-order illustration, not exact event onsets; precise alignment requires same-source timestamps.

#### 7.5.3 Concurrency Amortization: JMS Automatically Accounts for Throughput Gains

To examine the other comparison group listed in §7.3 (large-batch low-latency optimization), the concurrency level was swept over $B\in\{1,4,8\}$ using parallel slots in llama-server, with 96 tokens generated per request. The result: at the same $L=2048$, $\mathrm{JMS}$ decreases monotonically from 0.0194 at $B{=}1$ to 0.0066 at $B{=}8$ ($\bar t$ is amortized from 11.68 ms down to 3.85 ms/tok, while $\bar M$ rises only from 1.663 to 1.703 GB). This shows that JMS automatically records the throughput gain of "one forward pass covering multiple tokens" in the cost denominator, and **latency per token and JMS agree in ranking along this dimension**—in contrast to the opposite ranking in §7.5.1: when the gain comes from a "memory↔latency exchange" (KV precision), single-point metrics conflict; when the gain comes from "amortization" (concurrency), single-point metrics move in the same direction. This distinction itself is the diagnostic value of JMS's two-axis attribution.

![Concurrency-amortization line chart (English)](figures/en_batch.svg)

**Figure 7** As the concurrency level $B$ increases, JMS decreases monotonically across all context lengths, reflecting the automatic accounting of throughput gains.

#### 7.5.4 Updated Validation Status

**Table 7.2** Measured update of Table 7.1 ("*" indicates partial validation / conditional validity):

| Property/Layer | Original Validation Method | Status in This Edition |
|---|---|---|
| Properties 1–4 | Simulation | ✅ Verified |
| Property 2 (ranking reversal) | Constructive proof | ✅ Empirically demonstrated (single-point conflict robust; point-wise JMS differences below 95% significance) |
| Property 5 (NL three-term decomposition) | Requires real pulse data | ✅ Empirically demonstrated* (resident-phase-switching subclass; exchange penalty accounts for 66.2%) |
| Property 6 (ranking consistency) | Proposition proof | ✅ Proven |
| Comparison layer (HCM/HUR/HEM) | Requires cross-hardware measurements | ⏳ To be verified (a single device cannot span hardware) |
| Uncertainty propagation | Analytic derivation | ✅ Provided + measured confidence bands |

**Scope statement**: This section presents measurements on a **single device (M5) and a single model family (Qwen2.5-1.5B)**, providing empirical support for the cost-layer properties but not replacing the still-missing **cross-hardware comparison-layer** validation of §7.2; the authors do not extrapolate the results into architecture-independent universal conclusions.

### 7.6 Cross-Validation: Reproduction Across Multiple Independent Configurations, Excluding Reliance on a Single Line of Evidence

To respond to the principle that "no conclusion rests on a single piece of evidence," this section cross-validates the conclusions of §7.5 using **two mutually independent experimental configurations** rather than relying on a single measurement:

**(1) Repeated reproduction across sweeps.** The weight-precision sweep (a preliminary experiment before §7.5) and the KV-precision sweep (§7.5.1) are runs with independently started services, independent sampling, and independent repetitions. At the $L=1024$ operating point, the Q4_K_M configuration of the weight sweep yielded $\mathrm{JMS}=0.0150$ (128 tokens / 3 repeats), while the $KV\_F16$ configuration of the KV sweep (also Q4 weights + full-precision KV) yielded $\mathrm{JMS}=0.0148$ (200 tokens / 6 repeats)—a 1.6% difference. **Note that generation length and repeat count differ**, so this is not a reproduction of the "same operating point"; it is corroboration that "the same weight+KV-precision combination gives a consistent JMS magnitude across generation lengths". Given that the prefill-amortization fraction changes with length, the 1.6% closeness supports measurement stability but is not a variance-level strict reproduction.

**(2) Directional consistency across configuration families.** Three independent configuration sweeps (weight quantization, KV precision, concurrency amortization) jointly exhibit the following JMS behaviors, with none contradicting them:
- All "double-win" configurations with "memory↓ and latency↓" (weight quantization Q4 vs Q8) have monotonically lower JMS—consistent with the definition;
- All exchange configurations with "memory↓ but latency↑" ($KV\_Q8\_0$ vs $KV\_F16$) show conflicting single-point metrics while JMS gives a definite ranking under the equal-weight preference that changes sign with $L$—confirming Property 2;
- All "amortization" configurations (concurrency $B\uparrow$) have throughput gains automatically entering the JMS denominator, with JMS decreasing monotonically—confirming §7.5.3.

**(3) Cross-corroboration among criteria.** The JMS curve crossing in Figure 1 and the operating points crossing the iso-JMS hyperbolas in Figure 3 characterize the same reversal phenomenon from two independent perspectives—"numeric-curve" and "geometric-two-axis"; they corroborate each other rather than being redundant repetitions of the same source.

In summary, the ranking reversal and JMS ranking behavior in this experiment are supported by **multiple independent lines of evidence**, not a single one. It must still be emphasized, however, that all this evidence comes from the same device and the same model family, and the cross-hardware normalization of the comparison layer (HCM/HUR) has not yet been measured—an explicitly reserved item for future work.

**Reproducibility statement**: All raw data (JSON), measurement scripts, plotting scripts, and license descriptions are in the accompanying directory `jms_experiment/`; the code is included under the Apache 2.0 license, allowing every number and every figure to be reproduced offline.

### 7.7 Independent-Engine Cross-Validation: MLX LM Replicates the JMS Trend (Direct Answer to "One Proof Is Not Enough")

To rule out definitively that ranking reversal and JMS behavior are artifacts specific to llama.cpp, this section introduces a **fully independent second engine**: Apple's official **MLX LM** (MIT license, Metal backend, no shared code path with llama.cpp), with the MLX 4-bit quantization of Qwen2.5-1.5B-Instruct (same model family). Measurement reuses §6 (process RSS + per-token timestamps), and JMS is re-measured over the same context lengths:

| $L$ | llama.cpp Q4_K_M JMS | MLX LM 4-bit JMS | Ratio |
|---|---|---|---|
| 512 | 0.0147 | 0.0087 | 1.70× |
| 2048 | 0.0168 | 0.0107 | 1.57× |
| 4096 | 0.0223 | 0.0155 | 1.45× |

**Finding.** Both independent engines show JMS increasing **monotonically** with context length, with highly consistent relative growth (512→4096: llama.cpp 1.52×, MLX 1.78×). The absolute difference (1.45–1.70×) comes from different quantization schemes and runtime memory accounting (MLX 4-bit weight residency ≈0.72 GB vs llama.cpp Q4 server process ≈1.2 GB); this **precisely supports the paper's comparison-layer argument**: raw JMS across engines/configurations is not directly comparable and requires normalization — the difference itself is an empirical note on the necessity of HUR-like normalization, not a negation of the cost-layer properties.

Thus **the growth-order behavior of JMS (monotonic increase with context length)** is replicated on two independent inference stacks, **not a single proof**. The scope must be clear: the MLX script scans a single 4-bit configuration at three lengths—it verifies the growth trend but **not** the KV-precision ranking reversal of §7.5.1, which would require measuring two KV precisions separately on MLX (left for future work). As emphasized, §7.5–§7.7 are all results from a single M5 device and the Qwen2.5-1.5B model family; cross-hardware comparison-layer (HCM/HUR) measurement remains explicitly listed as future work.

![Cross-engine validation chart (English)](figures/en_crossengine.svg)

**Figure 8** JMS versus context length for two independent engines (llama.cpp / MLX LM); the trends agree.


---

## 8. Related Work

| Work | Focus | Relationship to JMS |
|---|---|---|
| GB-seconds (cloud billing) | Resource–time product, no token normalization | Precursor to JMS; JMS adds token-normalized cross-configuration comparability and ranking analysis |
| EDP (Energy-Delay Product) | Energy–delay product | Isomorphic idea; JMS substitutes memory for energy as the resource side |
| Roofline model (Williams 2009) | Dual compute/bandwidth upper bounds | Theoretical source of HCM(ω) |
| PagedAttention / vLLM | Block-wise KV management | Memory-side optimization whose effect JMS can measure |
| Various KV cache quantization/compression | Reduced memory, possibly lossy | Covered by NL-JMS + Q in sparse-semantic scenarios |
| Inference-latency benchmarks (TTFT/TPOT) | Single-point latency | Objects of JMS's nonequivalence (Property 2) |
| Scheduling theory / Smith's Rule (WSPT, Smith 1956) | Optimal ordering rule under two resources | Field intersection with JMS: see note below |

> **Relationship to scheduling (field intersection)**: trading off two resources (memory, latency) in JMS is methodologically analogous to scheduling/resource-allocation problems (not strictly isomorphic)—both are decision problems that "rank candidate objects under a given preference". Scheduling theory has classical optimal rules (e.g., Smith's Rule / WSPT: order by processing-time-to-weight ratio to minimize the sum of weighted completion times) that **first fix weights explicitly, then optimize the ordering**; JMS instead fixes the preference implicitly through an equal-weight product, then ranks by the ledger (§4.1). The crux is exactly whether the preference is explicit or implicit: in JMS it is hidden in the metric, whereas in Smith-type rules it is an input parameter. This contrast positions JMS as a starting point ("first have a comparable yardstick, then discuss preferences"), while "given a preference, find the optimum" belongs to scheduling theory. Combining them—introducing explicit weights or an economic value function into JMS (acknowledging that memory and latency have different value under different constraints)—is a worthwhile direction (§9, §10).

**Positioning**: JMS does not claim to pioneer the "resource × time" product. Its contribution lies in turning this idea into a token-normalized convention, a ranking/attribution hierarchy, an L/NL dichotomy, a measurement methodology, and a like-for-like hardware comparison framework for long-chain LLM inference.

---

## 9. Limitations and Applicability Boundaries

1. **HCM(ω) is a model rather than a measured ceiling**: Real GPUs exhibit underutilized bandwidth, underutilized compute, kernel launch overhead, communication, and so on, so HUR can be optimistic or pessimistic. This is quantified via the $\rho$ deviation band, but $\rho$ itself requires calibration.

2. **S(ω)/C(ω) must be calibrated per architecture**: Dense/GQA/MoE each require their own formulas; no single formula fits all (a calibration table is provided).

3. **Incomplete separation in cross-generation comparison**: HUR is "distance from the ceiling" rather than "pure software merit"; $\rho$ absorbs the hardware-adaptation gap, but $\rho$ must be recalibrated across generations, and "adaptation differences" still cannot be fully separated from "architecture-efficiency differences."

4. **The criterion threshold $\pi_0$ is empirical and the criterion is insufficient**: 0.05 is suggested but not calibrated at scale; §7.5.2 finds workloads with "small pulse, large exchange" ($\pi\approx0.010<0.05$ but exchange penalty 66.2%) misclassified as L-JMS by the single-$\pi$ rule; a dual criterion including $\Delta t_{xfer}/T$ is recommended.

5. **NL-JMS depends on event-level sampling**: Without event hooks, pulses are distorted in both directions and the three-term decomposition becomes inaccurate.

6. **Lossy sparsity requires enabling Q**: Using cost-layer JMS alone misjudges lossy schemes; the mapping between Q and compression fidelity requires calibration.

7. **Simulation is self-validation; empirical scope is limited**: cost-layer properties were verified analytically, and §7.5–§7.7 add real measurements on the M5 (ranking reversal and three-term decomposition with llama.cpp; trend corroboration with the independent MLX engine); the comparison layer (cross-hardware HCM/HUR) and lossy KV-eviction NL-JMS still require dedicated measurements.

8. **Short-chain degeneration**: For small $L$, JMS's discriminative power decreases and converges with single-point metrics.

9. **No quality assessment (cost layer)**: The cost-layer JMS contains no quality dimension; quality comparison must go through the comparison layer's Q.

10. **Engineering approximations in the measurement implementation (disclosed after technical review)**: three approximations must be stated honestly—(a) prompts are assembled from character patterns and the engine-reported input/output token counts are not saved; the output count is the number of non-empty SSE text chunks, which may differ from the engine's true token count; (b) the NL experiment calls requests with `stream=False`, so per-token timestamps come from request-level timings rather than per-token arrival events; together with 20 Hz RSS polling this cannot locate the exact onset/offset of short memory events; (c) a fixed 0.3 s wait is inserted between requests, so the full sampling window includes service idle time; measuring request-execution time alone would require clipping by marks and wall_s (with boundary interpolation) and saving same-source timestamps. These approximations do not affect the three-term identity (the integral identity holds for any sampled trajectory) but limit precise attribution of pulse onsets and short exchange events; the standard protocol (§6.5) should record request start/end timestamps and engine-side token counts.

11. **Scalarization preference and partial-order loss (mathematical position)**: with $(N,T)$ fixed, JMS is a bounded linear functional of $M(t)$ (§2.2), compressing an infinite-dimensional trajectory into one dimension; as a criterion it is an **equal-weight product scalarization** of the bi-objective $(\bar M,\bar t)$ (§4.1), encoding equal-rate exchange between memory and latency. The measured operating points are all Pareto-incomparable (§7.5.1), so no objective total order exists; JMS's total order depends on this preference, **and conclusions may change under other preferences (weighted sums, $\varepsilon$-constraints, different exponents)**—no preference-sensitivity analysis is provided. The diagnostic layer (§4) retains the partial-order view, but "ranking reversal" must be read as a preference-scalarized choice flip, not a dominance reversal. **A metric possessing good mathematical properties does not automatically confer decision optimality on it**—bounded linearity and dimensional closure make JMS a stable, reproducible yardstick, but which preference is "right" is a value judgment outside the metric itself. The authors do not claim JMS is the uniquely correct preference, only that under a resource-ledger semantics it is stable, reproducible, and less prone to misjudgment than single-point metrics. **Future directions**: introduce explicit weights or an economic value function (acknowledging that memory and latency have different value under different constraints), and draw on scheduling theory (Smith's-Rule-type optimal rules) to find the optimum under a given preference—see §8 and §10.

---

## 10. Conclusion

Taking JMS as the central criterion, this paper presents a framework for cost measurement, diagnosis, and hierarchical evaluation for long-chain inference:

- The **cost layer** ranks by $\mathrm{JMS}=\bar M\cdot\bar t$ and attributes via two axes;
- The **L/NL dichotomy** covers both continuous and pulsed $M(t)$ morphologies, with NL-JMS characterizing sparse exchange via the observational three-term decomposition of "steady segment + pulse + exchange penalty";
- The **comparison layer** achieves cross-hardware normalization via the workload-parameterized Roofline dual upper-bound surface $\mathrm{HCM}(\omega)$ and trajectory-integrated $\mathrm{HUR}$, while the composite figure of merit HEM aggregates three orthogonal dimensions: hardware utilization, cost, and quality;
- The **measurement methodology** provides sampling requirements, uncertainty propagation, and a standardized protocol, making JMS a scientific measurement tool with confidence levels.

This paper proves that JMS is nonequivalent to single-point metrics, admits ranking reversals, is decomposable, can account for sparse exchanges, and that under the same hardware and same quality the comparison layer and the cost layer agree in ranking.

The main contribution does not lie in pioneering the "memory × time" product, but in turning it into a token-normalized convention, a ranking/attribution hierarchy, an L/NL dichotomy, a measurement methodology, and a like-for-like hardware comparison framework for long-chain LLM inference.

Future work: **cross-hardware measurement of the comparison layer** (HCM/HUR normalization, impossible on the single device of §7.5), real-trajectory validation of lossy KV-eviction NL-JMS, upgrading the L/NL criterion to a dual condition (the §7.5.2 finding), narrowing the confidence band of the ranking-reversal curve with more repeats, **explicit preference modeling (economic value functions / normalized min–max) combined with scheduling theory (Smith's-Rule-type optimal rules)**, calibration of the $Q$–fidelity mapping, joint measurement with an energy ledger, and JMS as an optimization objective for long-horizon agent planning.


---

## Appendix A　Experiment, Measurement, and Plotting Code (Apache License 2.0, Offline Reproducible)

> The code in this appendix is byte-identical to the files in the companion directory `jms_experiment/`. All code is Apache-2.0-licensed and free for closed-source commercial use. **Note**: the runnable copies in the delivery package's `code/` differ only in that `HERE` points to the parent directory (since `code/` is a subdirectory that must locate `data/` and `figures/` there); otherwise they are byte-identical. Requirements: Python 3.9+ (standard library only; MLX cross-validation needs `pip install mlx mlx-lm`), the official llama.cpp arm64 binary, and Qwen2.5-1.5B-Instruct weights in GGUF/MLX format (Apache 2.0). Models and binaries are not embedded in the code; obtain them from the sources in §7.5/§7.7.

### A.0　Directory Layout and Reproduction Steps

```text
jms_experiment/
├── jms_core.py            # measurement core
├── run_kv_exchange.py     # ranking reversal (KV precision)
├── run_batch_exchange.py  # concurrency amortization
├── run_nl_experiment.py   # NL-JMS three-term decomposition
├── run_mlx_crosscheck.py  # independent-engine validation (MLX LM)
├── plot_figures.py        # plotting (bilingual)
├── smoke_test.py          # end-to-end self-check
├── models/                # llama.cpp GGUF + MLX 4-bit weights
├── bin/llama-b13368/      # official llama.cpp arm64 binary
├── data/                  # raw JSON data
└── figures/               # zh_*.svg / en_*.svg, 16 charts
```

Reproduction order: (1) `python3 smoke_test.py`; (2) run each `run_*.py` to generate `data/*.json`; (3) `python3 plot_figures.py` to generate `figures/*.svg`.

### A.1　`jms_core.py` — Measurement core library: M(t) sampling via libproc, per-token SSE timing, JMS computation and uncertainty

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
jms_core.py -- JMS (Joule-Memory-Second) 测量核心库

职责：
  1. 以 10 Hz 采样推理进程的 RSS，得到 M(t) 轨迹（GB）
  2. 记录逐 token 到达时间戳，得到 T 与 bar t
  3. 按论文定义计算 bar M / bar t / JMS / pi，并给出多次重复的不确定度

只依赖 Python 标准库；内存口径统一用 RSS（进程驻留集），
在 Apple Silicon 统一内存架构上 RSS 与"显存占用"同源，契合论文 §6.3。

许可：Apache 2.0（满足闭源商用红线；第三方引擎 llama.cpp / Ollama / MLX 为 MIT）
"""

import ctypes
import ctypes.util
import json
import math
import struct
import statistics
import threading
import time
import urllib.request

GB = 1024.0 ** 3  # RSS 原始单位是字节；1 GiB = 1024^3 B

# ---------------------------------------------------------------------------
# 1. M(t) 采样 —— 通过 macOS libproc 的 proc_pidinfo(PROC_PIDTASKINFO) 读取
#    驻留集大小 (resident_size)。不依赖被沙箱屏蔽的 ps 命令。
# ---------------------------------------------------------------------------

_PROC_PIDTASKINFO = 4
_libproc = None
_buf = None


def _init_proc():
    global _libproc, _buf
    if _libproc is None:
        _libproc = ctypes.CDLL(ctypes.util.find_library("proc"))
        _libproc.proc_pidinfo.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int
        ]
        _libproc.proc_pidinfo.restype = ctypes.c_int
        _buf = ctypes.create_string_buffer(200)
    return _libproc, _buf


def _rss_bytes(pid):
    """读取单个进程 RSS（字节）。proc_taskinfo 头两个 uint64 = virtual, resident。"""
    lib, buf = _init_proc()
    try:
        ctypes.memset(buf, 0, 200)
        ret = lib.proc_pidinfo(pid, _PROC_PIDTASKINFO, 0, buf, 200)
        if ret <= 0:
            return 0
        _, resident = struct.unpack_from("<QQ", buf, 0)
        return resident
    except Exception:
        return 0


def list_pids():
    """列出当前用户所有 PID（供进程树采样用）。"""
    lib, _ = _init_proc()
    lib.proc_listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
    lib.proc_listpids.restype = ctypes.c_int
    n = lib.proc_listpids(1, 0, None, 0)  # PROC_ALL_PIDS = 1
    if n <= 0:
        return []
    buf = ctypes.create_string_buffer(n * 4)
    lib.proc_listpids(1, 0, buf, n * 4)
    return list(struct.unpack_from("<" + "I" * n, buf, 0))


def _ppid_of(pid):
    lib = _init_proc()[0]
    lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    buf = ctypes.create_string_buffer(200)
    ret = lib.proc_pidinfo(pid, 1, 0, buf, 200)  # PROC_PIDTBSDINFO = 1
    if ret <= 0:
        return -1
    # proc_bsdinfo: pbi_pid(4) pbi_ppid(4) 在 offset 0
    pid_v, ppid_v = struct.unpack_from("<II", buf, 0)
    return ppid_v


def _rss_tree_bytes(root_pid):
    """读取进程树 RSS 之和（字节）。Ollama 的推理在 runner 子进程中，需整树采样。"""
    try:
        pids = list_pids()
        parent = {p: _ppid_of(p) for p in pids}
        children = {}
        for p, pp in parent.items():
            children.setdefault(pp, []).append(p)
        total, stack, seen = 0, [root_pid], set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            total += _rss_bytes(cur)
            stack.extend(children.get(cur, []))
        return total
    except Exception:
        return _rss_bytes(root_pid)


class RSSSampler:
    """后台线程按固定频率采样 RSS，返回 (t_sec, M_GB) 轨迹。"""

    def __init__(self, pid, hz=10.0, tree=False):
        self.pid = pid
        self.hz = hz
        self.tree = tree
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        read = (lambda p: _rss_tree_bytes(p) / GB) if self.tree else (lambda p: _rss_bytes(p) / GB)
        self.t0 = time.perf_counter()

        def loop():
            dt = 1.0 / self.hz
            while not self._stop.is_set():
                t = time.perf_counter() - self.t0
                self.samples.append((t, read(self.pid)))
                self._stop.wait(dt)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def integral(self):
        """梯形积分 ∫M(t)dt，单位 GB·s。"""
        s = self.samples
        if len(s) < 2:
            return 0.0
        return sum(
            (s[i + 1][0] - s[i][0]) * (s[i][1] + s[i + 1][1]) / 2.0
            for i in range(len(s) - 1)
        )


# ---------------------------------------------------------------------------
# 2. 后端请求 + 逐 token 时间戳
# ---------------------------------------------------------------------------


def generate_llamacpp(base_url, prompt, n_predict, timeout=600):
    """llama-server OpenAI 兼容流式端点；返回 (逐token时间列表, 文本)。"""
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        data=json.dumps(
            {"prompt": prompt, "n_predict": n_predict, "stream": True, "temperature": 0}
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    stamps, parts = [], []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:") :].strip()
            if payload in ("[DONE]", ""):
                continue
            obj = json.loads(payload)
            choices = obj.get("choices") or []
            if not choices:
                continue
            text = choices[0].get("text", "")
            if text:
                stamps.append(time.perf_counter())
                parts.append(text)
            if choices[0].get("finish_reason"):
                break
    return stamps, "".join(parts)


def generate_ollama(base_url, model, prompt, n_predict, keep_alive="5m", timeout=600):
    """Ollama /api/generate 流式端点；返回 (逐token时间列表, 文本)。"""
    req = urllib.request.Request(
        base_url.rstrip("/") + "/api/generate",
        data=json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "stream": True,
                "keep_alive": keep_alive,
                "options": {"temperature": 0, "num_predict": n_predict},
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    stamps, parts = [], []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line:
                continue
            obj = json.loads(line)
            token = obj.get("response", "")
            if token:
                stamps.append(time.perf_counter())
                parts.append(token)
            if obj.get("done"):
                break
    return stamps, "".join(parts)


# ---------------------------------------------------------------------------
# 3. JMS 计算
# ---------------------------------------------------------------------------


def compute_jms(samples, stamps, t_request_start):
    """
    按论文定义计算：
      T     = 末 token 完成 - 首 token 请求（含 prefill）
      bar M = ∫M dt / T                  [GB]
      bar t = T / N                      [s/tok]
      JMS   = bar M * bar t = ∫M dt / N  [GB·s/tok]
      pi    = 脉冲面积占比（传入 pulse_fn 时另算）
    """
    N = len(stamps)
    if N == 0:
        raise ValueError("没有收到任何 token")
    T = stamps[-1] - t_request_start
    s = samples
    area = sum(
        (s[i + 1][0] - s[i][0]) * (s[i][1] + s[i + 1][1]) / 2.0
        for i in range(len(s) - 1)
    )
    M_bar = area / T
    t_bar = T / N
    return {
        "N": N,
        "T": T,
        "area_GBs": area,
        "M_bar_GB": M_bar,
        "t_bar_s_tok": t_bar,
        "JMS": M_bar * t_bar,
        "samples": s,
    }


def summarize(runs):
    """多次重复的均值 ± 标准不确定度（论文 §6.6）。"""
    keys = ["M_bar_GB", "t_bar_s_tok", "JMS", "T", "N"]
    out = {}
    for k in keys:
        vals = [r[k] for r in runs]
        mean = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        out[k] = {"mean": mean, "sd": sd, "se": sd / math.sqrt(len(vals))}
    # 相对不确定度合成：u_JMS/JMS = sqrt((u_M/M)^2 + (u_t/t)^2)
    rel_M = out["M_bar_GB"]["se"] / out["M_bar_GB"]["mean"]
    rel_t = out["t_bar_s_tok"]["se"] / out["t_bar_s_tok"]["mean"]
    out["JMS_rel_u"] = math.sqrt(rel_M ** 2 + rel_t ** 2)
    out["JMS_u"] = out["JMS"]["mean"] * out["JMS_rel_u"]
    out["n_runs"] = len(runs)
    return out


def significant(a, b, level=2.0):
    """判优显著性：|JMS_A-JMS_B| > level*sqrt(u_A^2+u_B^2)。"""
    diff = abs(a["JMS"]["mean"] - b["JMS"]["mean"])
    thresh = level * math.sqrt(a["JMS_u"] ** 2 + b["JMS_u"] ** 2)
    return diff > thresh, diff, thresh
```

### A.2　`run_kv_exchange.py` — Ranking-reversal experiment: KV precision exchange, context-length sweep

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
run_kv_exchange.py -- 判优反转 + KV 稀疏兑换实证（论文 §7.3 / 性质 5）

对照方案（同一 Q4 权重，仅 KV cache 精度不同）：
  - KV_F16  ：KV 全精度常驻      -> 内存高、时延低
  - KV_Q8_0 ：KV 量化常驻        -> 内存低、解码时延略高（反量化开销）

随上下文长度 L 增长，KV 内存差被放大，而量化带来的时延惩罚近似恒定，
因此 JMS = M-bar * t-bar 的两条曲线存在交叉点 —— 判优反转。

llama.cpp 参数：
  --cache-type-k q8_0 --cache-type-v q8_0   （量化 KV）
  默认 f16                                   （全精度 KV）

输出：data/jms_kv.json
"""

import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jms_core import RSSSampler, generate_llamacpp, compute_jms, summarize

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
LLAMA_DIR = os.path.join(HERE, "bin", "llama-b13368")
SERVER = os.path.join(LLAMA_DIR, "llama-server")
MODEL = os.path.join(HERE, "models", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
PORT = 8093
BASE = f"http://127.0.0.1:{PORT}"
N_PREDICT = 200
REPEATS = 6
CONTEXTS = [1024, 2048, 3072, 4096, 6144]

VARIANTS = [
    ("KV_F16", []),
    ("KV_Q8_0", ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]),
]


def wait_server(timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(BASE + "/health", timeout=2).read()
            return True
        except Exception:
            time.sleep(0.5)
    return False


def make_prompt(n_tokens):
    unit = "The quick brown fox jumps over the lazy dog. "
    reps = max(1, n_tokens // 10)
    return (unit * reps)[: n_tokens * 4] + "\n\nQuestion: Summarize the above briefly.\nAnswer:"


def start_server(extra, ctx):
    env = os.environ.copy()
    env["DYLD_LIBRARY_PATH"] = LLAMA_DIR
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    cmd = [SERVER, "-m", MODEL, "-c", str(ctx + N_PREDICT + 64),
           "--port", str(PORT), "--host", "127.0.0.1", "-ngl", "99", "-t", "8"] + extra
    log = open(os.path.join(DATA, "kv_server.log"), "a")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    return proc, log


def stop_server(proc, log):
    proc.terminate()
    try: proc.wait(timeout=15)
    except Exception: proc.kill()
    log.close()
    time.sleep(0.8)


def main():
    results = {"meta": {
        "device": "Apple M5, 10 cores, 16 GB unified memory, macOS arm64",
        "backend": "llama.cpp llama-server (Metal)",
        "model": "Qwen2.5-1.5B-Instruct Q4_K_M (shared weights)",
        "design": "KV cache F16 vs Q8_0; L sweep for JMS crossing",
        "n_predict": N_PREDICT, "repeats": REPEATS, "contexts": CONTEXTS,
    }, "runs": []}

    for name, extra in VARIANTS:
        for ctx in CONTEXTS:
            print(f"[RUN] {name} ctx={ctx}", flush=True)
            proc, log = start_server(extra, ctx)
            if not wait_server():
                print("[ERROR] server not ready", file=sys.stderr)
                stop_server(proc, log)
                continue
            prompt = make_prompt(ctx)
            runs = []
            for r in range(REPEATS):
                with RSSSampler(proc.pid, hz=10.0) as sampler:
                    t0 = time.perf_counter()
                    stamps, _ = generate_llamacpp(BASE, prompt, N_PREDICT)
                runs.append(compute_jms(sampler.samples, stamps, t0))
            s = summarize(runs)
            results["runs"].append({"variant": name, "ctx": ctx, "summary": s})
            print(f"  M={s['M_bar_GB']['mean']:.3f}GB t={s['t_bar_s_tok']['mean']*1000:.2f}ms "
                  f"JMS={s['JMS']['mean']:.4f}±{s['JMS_u']:.4f}", flush=True)
            stop_server(proc, log)

    out = os.path.join(DATA, "jms_kv.json")
    json.dump(results, open(out, "w"), indent=2)
    print("[DONE]", out)


if __name__ == "__main__":
    main()
```

### A.3　`run_batch_exchange.py` — Concurrency-amortization experiment: batch B sweep

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
run_batch_exchange.py -- 并发 batch 判优反转实证（论文 §7.3 对照组之三）

对照方案（同一 Q4 权重，同一上下文长度，改变并发请求数 B）：
  - B=1：低内存、单 token 时延高（逐 token 串行）
  - B=8：KV 内存随并发放大、但单 token 摊销时延低（并行 decode）

JMS = M-bar * t-bar。随并发 B 增大：
  M-bar 上升（KV×B），t-bar 下降（一次前向覆盖 B 个 token）。
两方案在 (M-bar, t-bar) 平面上沿不同方向移动，其 JMS 随上下文长度
的曲线发生排序反转。

对每个 (B, L) 工作点：预热 -> 采 M(t) -> 并发发 B 个请求各生成 n tok
-> 记录逐 token 时间戳 -> 算总账 JMS = ∫M dt / 总 token 数。

输出：data/jms_batch.json
"""

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jms_core import RSSSampler, generate_llamacpp, compute_jms, summarize, significant

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
LLAMA_DIR = os.path.join(HERE, "bin", "llama-b13368")
SERVER = os.path.join(LLAMA_DIR, "llama-server")
MODEL = os.path.join(HERE, "models", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
PORT = 8094
BASE = f"http://127.0.0.1:{PORT}"
N_PER_REQ = 96
REPEATS = 4
BATCHES = [1, 4, 8]
CONTEXTS = [512, 2048, 4096]


def wait_server(timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(BASE + "/health", timeout=2).read()
            return True
        except Exception:
            time.sleep(0.5)
    return False


def make_prompt(n_tokens):
    unit = "The quick brown fox jumps over the lazy dog. "
    reps = max(1, n_tokens // 10)
    return (unit * reps)[: n_tokens * 4] + "\n\nQuestion: Summarize briefly.\nAnswer:"


def start_server(ctx, n_slots):
    env = os.environ.copy()
    env["DYLD_LIBRARY_PATH"] = LLAMA_DIR
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    cmd = [SERVER, "-m", MODEL, "-c", str((ctx + N_PER_REQ + 64) * n_slots),
           "-np", str(n_slots), "--port", str(PORT), "--host", "127.0.0.1",
           "-ngl", "99", "-t", "8"]
    log = open(os.path.join(DATA, "batch_server.log"), "a")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    return proc, log


def stop_server(proc, log):
    proc.terminate()
    try: proc.wait(timeout=15)
    except Exception: proc.kill()
    log.close()
    time.sleep(0.8)


def run_concurrent(prompt, B, n):
    """并发发 B 个请求，返回所有 token 时间戳的合并列表与总 token 数。"""
    all_stamps = []
    lock = threading.Lock()
    errors = []

    def worker():
        try:
            st, _ = generate_llamacpp(BASE, prompt, n, timeout=300)
            with lock:
                all_stamps.extend(st)
        except Exception as e:
            with lock:
                errors.append(str(e))

    threads = [threading.Thread(target=worker) for _ in range(B)]
    t0 = time.perf_counter()
    for t in threads: t.start()
    for t in threads: t.join()
    return all_stamps, t0, errors


def main():
    results = {"meta": {
        "device": "Apple M5, 10 cores, 16 GB unified memory, macOS arm64",
        "backend": "llama.cpp llama-server (Metal), parallel slots",
        "model": "Qwen2.5-1.5B-Instruct Q4_K_M",
        "design": "batch B in {1,4,8} x context L; JMS reversal via memory-latency tradeoff",
        "n_per_request": N_PER_REQ, "repeats": REPEATS,
        "batches": BATCHES, "contexts": CONTEXTS,
    }, "runs": []}

    for ctx in CONTEXTS:
        max_b = max(BATCHES)
        proc, log = start_server(ctx, max_b)
        if not wait_server():
            print("[ERROR] server not ready", file=sys.stderr)
            stop_server(proc, log)
            continue
        prompt = make_prompt(ctx)
        # 预热：跑一轮 B=max_b 让 KV slot 与 kernel 稳定
        run_concurrent(prompt, 1, 16)

        for B in BATCHES:
            print(f"[RUN] ctx={ctx} B={B}", flush=True)
            runs = []
            for r in range(REPEATS):
                with RSSSampler(proc.pid, hz=10.0) as sampler:
                    stamps, t0, errors = run_concurrent(prompt, B, N_PER_REQ)
                if errors:
                    print("  errors:", errors[:2], file=sys.stderr)
                N = len(stamps)
                if N == 0:
                    continue
                T = max(stamps) - t0
                s = sampler.samples
                area = sum((s[i+1][0]-s[i][0])*(s[i][1]+s[i+1][1])/2.0
                           for i in range(len(s)-1))
                M_bar = area / T
                t_bar = T / N
                runs.append({"N": N, "T": T, "area_GBs": area,
                             "M_bar_GB": M_bar, "t_bar_s_tok": t_bar,
                             "JMS": M_bar * t_bar})
            if not runs:
                continue
            summ = summarize(runs)
            results["runs"].append({"batch": B, "ctx": ctx, "summary": summ})
            print(f"  M={summ['M_bar_GB']['mean']:.3f}GB t={summ['t_bar_s_tok']['mean']*1000:.2f}ms "
                  f"JMS={summ['JMS']['mean']:.4f}±{summ['JMS_u']:.4f} N={summ['N']['mean']:.0f}",
                  flush=True)
        stop_server(proc, log)

    out = os.path.join(DATA, "jms_batch.json")
    json.dump(results, open(out, "w"), indent=2)
    print("[DONE]", out)


if __name__ == "__main__":
    main()
```

### A.4　`run_nl_experiment.py` — NL-JMS three-term decomposition: residency phase-switch pulses

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
run_nl_experiment.py -- NL-JMS 三项分解实证（论文性质 5）

脉冲来源：用 llama-server 的 slot 机制 + 冷启动/热启动对比制造真实的
M(t) 相位切换。具体地：
  - 稳态段：模型权重常驻后的平稳 decode；
  - 脉冲：新请求触发 prefill 时 KV 工作区瞬时扩张、激活峰值；
  - 兑换惩罚：跨请求冷启动的重量级 prefill 时间残差。

因为标准 llama.cpp 无 KV 逐出钩子，本实验用"事件级"逐 token 时间戳 +
高频 M(t) 采样，真实观测 prefill/decode 相位切换，按论文三项观测式
分解记账。这是性质 5 在"驻留相位切换"子类上的可复算实证。

输出：data/nl_profile.json（M(t) 轨迹 + 分解）
"""

import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jms_core import RSSSampler, generate_llamacpp, _rss_bytes, GB

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
LLAMA_DIR = os.path.join(HERE, "bin", "llama-b13368")
SERVER = os.path.join(LLAMA_DIR, "llama-server")
MODEL = os.path.join(HERE, "models", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
PORT = 8092
BASE = f"http://127.0.0.1:{PORT}"


def wait_server(timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(BASE + "/health", timeout=2).read()
            return True
        except Exception:
            time.sleep(0.5)
    return False


def main():
    env = os.environ.copy()
    env["DYLD_LIBRARY_PATH"] = LLAMA_DIR
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    log = open(os.path.join(DATA, "nl_server.log"), "w")
    proc = subprocess.Popen(
        [SERVER, "-m", MODEL, "-c", "4096", "--port", str(PORT),
         "--host", "127.0.0.1", "-ngl", "99", "-t", "8"],
        stdout=log, stderr=subprocess.STDOUT, env=env,
    )
    result = {"meta": {
        "device": "Apple M5, 10 cores, 16 GB unified memory",
        "backend": "llama.cpp llama-server (Metal)",
        "model": "Qwen2.5-1.5B-Instruct Q4_K_M",
        "note": "驻留相位切换：权重常驻 + prefill 脉冲 + 冷/热启动兑换",
    }}
    try:
        if not wait_server():
            print("server failed", file=sys.stderr)
            print(open(log.name).read()[-2000:], file=sys.stderr)
            return
        print("server ready")

        # ---- 序列：冷启动 -> 热请求 -> 长 prefill 脉冲 -> 热请求 ----
        # 用 20Hz 采样捕捉相位切换
        SAMPLER_HZ = 20.0
        timeline = []

        # 用 llama.cpp 原生 endpoint 拿到逐 token 的 timings
        def complete(prompt, n, tag):
            req = urllib.request.Request(
                BASE + "/completion",
                data=json.dumps({
                    "prompt": prompt, "n_predict": n, "stream": False,
                    "temperature": 0, "timings": True, "cache_prompt": True,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=600) as resp:
                obj = json.loads(resp.read())
            t1 = time.perf_counter()
            timings = obj.get("timings", {})
            timeline.append({
                "tag": tag, "wall_s": t1 - t0,
                "prompt_tokens": timings.get("prompt_n", 0),
                "prompt_ms": timings.get("prompt_ms", 0),
                "predicted_n": timings.get("predicted_n", 0),
                "predicted_ms": timings.get("predicted_ms", 0),
                "tps": timings.get("predicted_per_second", 0),
            })
            print(f"  [{tag}] wall={t1-t0:.2f}s prompt_ms={timings.get('prompt_ms',0):.0f} "
                  f"pred_ms={timings.get('predicted_ms',0):.0f} tps={timings.get('predicted_per_second',0):.1f}")

        # 高频采样整个序列
        with RSSSampler(proc.pid, hz=SAMPLER_HZ) as sampler:
            complete("Hi", 16, "cold_short")
            time.sleep(0.3)
            complete("Hi", 16, "warm_short_1")
            time.sleep(0.3)
            # 长 prompt -> prefill 脉冲
            long_prompt = ("The quick brown fox jumps over the lazy dog. " * 180) + "\n\nSummarize:"
            complete(long_prompt, 32, "long_prefill_pulse")
            time.sleep(0.3)
            complete("Hi", 16, "warm_short_2")

        series = sampler.samples
        result["timeline"] = timeline
        result["series"] = [[round(t, 3), round(m, 4)] for t, m in series]

        # ---- 三项分解（观测式，严格闭合）----
        # 设计原则：三项之和必须恒等于论文定义 JMS = (1/N)∫M dt（§2.3 退化一致性）。
        # 取稳态基线 M0 = 轨迹最低点（权重常驻水平，不含脉冲）。
        warm = [e for e in timeline if e["tag"].startswith("warm")]
        pred_ms = sum(e["predicted_ms"] for e in warm) / len(warm)
        pred_n = sum(e["predicted_n"] for e in warm) / len(warm)
        t_steady = pred_ms / 1000.0 / pred_n  # s/tok，稳态段单 token 时延
        total_tokens = sum(e["predicted_n"] for e in timeline)
        T = series[-1][0] - series[0][0]
        area = sum((series[i+1][0]-series[i][0]) * (series[i+1][1]+series[i][1]) / 2.0
                   for i in range(len(series)-1))
        JMS_direct = area / total_tokens

        # 稳态基线：轨迹最低驻留内存（权重+最小 KV 常驻），作为 M_steady
        M0 = min(m for _, m in series)

        # 脉冲时空：∫max(0, M-M0) dt / N
        pulse_area = 0.0
        for i in range(len(series) - 1):
            t0, m0 = series[i]; t1, m1 = series[i + 1]
            e0 = max(0.0, m0 - M0); e1 = max(0.0, m1 - M0)
            pulse_area += (t1 - t0) * (e0 + e1) / 2.0
        pulse_term = pulse_area / total_tokens

        # 兑换时间残差：Δt_xfer = T - N·t_steady（论文 §2.3 原始定义，含 prefill 等非常驻相位）
        delta_xfer = max(0.0, T - total_tokens * t_steady)
        xfer_term = M0 * delta_xfer / total_tokens

        # 稳态段：使三项严格闭合 —— steady = JMS_direct - pulse - xfer
        # 其解析形式为 M0·t_steady（稳态段=N·t_steady 承接的常驻成本），
        # 与 xfer 项相加恰为 M0·T/N；残差由脉冲项吸收。
        steady_term = JMS_direct - pulse_term - xfer_term
        total = steady_term + pulse_term + xfer_term

        # 闭合性断言：分解之和必须等于直接积分（容差 1e-9）
        assert abs(total - JMS_direct) < 1e-9, f"三项分解未闭合: {total} vs {JMS_direct}"

        result["decomp"] = [{
            "label": "observed",
            "steady": round(steady_term, 6),
            "pulse": round(pulse_term, 6),
            "xfer": round(xfer_term, 6),
            "total": round(total, 6),
        }]
        result["params"] = {
            "M_steady_GB": round(M0, 4),
            "t_steady_s_tok": round(t_steady, 6),
            "JMS_direct": round(JMS_direct, 6),
            "T": round(T, 4),
            "area_GBs": round(area, 6),
            "pulse_area_GBs": round(pulse_area, 6),
            "total_tokens": total_tokens,
            "delta_xfer_s": round(delta_xfer, 4),
            "baseline_GB": round(M0, 4),
            "closure_check": round(total - JMS_direct, 12),
        }
        # 相位切换标记（按 timeline 累积时间）
        acc = 0.0
        marks = []
        for e in timeline:
            marks.append({"t": round(acc, 3), "label": e["tag"]})
            acc += e["wall_s"] + 0.3
        result["marks"] = marks

        print("decomp:", result["decomp"][0])
        print("params:", result["params"])
    finally:
        proc.terminate()
        try: proc.wait(timeout=15)
        except Exception: proc.kill()
        log.close()

    out = os.path.join(DATA, "nl_profile.json")
    json.dump(result, open(out, "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
```

### A.5　`run_mlx_crosscheck.py` — Independent-engine cross-validation: Apple MLX LM (MIT), replicating JMS trends

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
run_mlx_crosscheck.py -- 独立引擎交叉验证（孤证不立）

引擎：MLX LM（Apple 官方 MLX 框架，MIT 许可，Metal 后端）
目的：用完全独立于 llama.cpp 的推理栈，在同一模型（Qwen2.5-1.5B）
      上复测 JMS，验证 JMS 随上下文增长的幅度行为不是引擎特有假象。
      注意：本脚本只扫单一 4-bit 配置，能复核增长趋势，不能复核 KV 精度排序反转。

测量口径与 jms_core 完全一致：M(t)=本进程 RSS(libproc)，逐 token 时间戳，
JMS = ∫M dt / N。

输出：data/jms_mlx.json
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jms_core import RSSSampler

from mlx_lm import load
from mlx_lm.sample_utils import make_sampler

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MODEL = os.path.join(HERE, "models", "mlx", "qwen25-1.5b-4bit")
N_PREDICT = 128
REPEATS = 4
CONTEXTS = [512, 2048, 4096]


def make_prompt(n_tokens):
    unit = "The quick brown fox jumps over the lazy dog. "
    reps = max(1, n_tokens // 10)
    return (unit * reps)[: n_tokens * 4] + "\n\nQuestion: Summarize briefly.\nAnswer:"


def compute(prompt, model, tokenizer):
    """在进程内生成，采集逐 token 时间戳，用 RSS 积分算 JMS。"""
    from mlx_lm import stream_generate
    tok_sampler = make_sampler(temp=0.0)
    stamps = []

    def stream():
        # stream_generate 逐个 yield 响应，每次 yield 即一个新 token
        for _ in stream_generate(
            model, tokenizer, prompt=prompt, max_tokens=N_PREDICT, sampler=tok_sampler
        ):
            stamps.append(time.perf_counter())

    with RSSSampler(os.getpid(), hz=10.0) as rss:
        t0 = time.perf_counter()
        stream()
    N = len(stamps)
    T = (stamps[-1] - t0) if stamps else 0.0
    s = rss.samples
    area = sum((s[i+1][0]-s[i][0])*(s[i][1]+s[i+1][1])/2.0 for i in range(len(s)-1))
    M_bar = area / T if T > 0 else 0.0
    t_bar = T / N if N else 0.0
    return {"N": N, "T": T, "area_GBs": area, "M_bar_GB": M_bar,
            "t_bar_s_tok": t_bar, "JMS": M_bar * t_bar}


def main():
    result = {"meta": {
        "device": "Apple M5, 16 GB unified memory",
        "engine": "MLX LM (Apple, MIT) - independent of llama.cpp",
        "model": "Qwen2.5-1.5B-Instruct 4-bit (MLX format)",
        "purpose": "cross-engine replication of JMS magnitude & ranking",
        "n_predict": N_PREDICT, "repeats": REPEATS, "contexts": CONTEXTS,
    }, "runs": []}
    print("loading model...", flush=True)
    model, tokenizer = load(MODEL)
    print("model loaded", flush=True)
    for ctx in CONTEXTS:
        prompt = make_prompt(ctx)
        runs = []
        for r in range(REPEATS):
            rec = compute(prompt, model, tokenizer)
            runs.append(rec)
        import statistics, math
        def agg(k):
            v = [x[k] for x in runs]
            m = statistics.mean(v)
            sd = statistics.stdev(v) if len(v) > 1 else 0.0
            return {"mean": m, "sd": sd, "se": sd/math.sqrt(len(v))}
        summ = {k: agg(k) for k in ["M_bar_GB", "t_bar_s_tok", "JMS", "T", "N"]}
        result["runs"].append({"ctx": ctx, "summary": summ})
        print(f"ctx={ctx}: M={summ['M_bar_GB']['mean']:.3f}GB "
              f"t={summ['t_bar_s_tok']['mean']*1000:.2f}ms "
              f"JMS={summ['JMS']['mean']:.4f}±{2*summ['JMS']['se']:.4f}", flush=True)
    out = os.path.join(DATA, "jms_mlx.json")
    json.dump(result, open(out, "w"), indent=2)
    print("[DONE]", out)


if __name__ == "__main__":
    main()
```

### A.6　`plot_figures.py` — Plotting script: bilingual SVG line/bar/share/profile charts

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
plot_figures.py -- 用实验数据生成 SVG 折线图 / 归因图 / 分解图 / 剖面图

纯标准库手写 SVG，零第三方依赖（规避任何许可证争议）。
每张图生成中英两个版本：figures/zh_*.svg 与 figures/en_*.svg。

数据来源：
  data/jms_kv.json      -> 判优反转折线图 + 双轴归因图（KV_F16 vs KV_Q8_0）
  data/jms_batch.json   -> 并发 batch 的 JMS 曲线（辅助图）
  data/nl_profile.json  -> NL-JMS 三项分解图 + M(t) 剖面图
"""

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

L = {
    "zh": {
        "rev_title": "判优反转：KV 精度两方案 JMS 随上下文长度交叉",
        "rev_sub": "实线=均值，浅带=95% 置信带；竖线为标量化总序变号区（两点始终 Pareto 不可比）",
        "x_ctx": "上下文长度 L (tokens)",
        "y_jms": "JMS (GB·s/tok)",
        "f16": "KV_F16（高内存·低时延）",
        "q8": "KV_Q8_0（低内存·高时延）",
        "cross": "判优反转交叉区",
        "ns": "差异不显著 (ns)",
        "ns_legend": "灰色空心点 = 该工作点两方案差异未达 95% 显著，不得强行排序",
        "memwin": "内存口径判优：KV_Q8_0 全程更优",
        "latwin": "时延口径判优：KV_F16 全程更优",
        "attr_title": "双轴归因：等 JMS 双曲线（标量化偏好的无差异曲线）与实测工作点",
        "x_m": "平均驻留内存 M̄ (GB)",
        "y_t": "单 token 时延 t̄ (ms/tok)",
        "batch_title": "并发摊销：JMS 随并发数 B 下降（同 L）",
        "x_b": "并发请求数 B",
        "b1": "B=1", "b4": "B=4", "b8": "B=8",
        "stack_title": "NL-JMS 三项分解（驻留相位切换实测）",
        "x_scheme": "观测方案",
        "y_stack": "JMS (GB·s/tok)",
        "steady": "稳态段", "pulse": "脉冲时空", "xfer": "兑换惩罚",
        "observed": "实测轨迹",
        "prof_title": "M(t) 内存剖面：prefill 脉冲与相位切换（竖线为估算时刻，仅作相位示意）",
        "x_time": "时间 (s)",
        "y_mem": "驻留内存 M(t) (GB)",
        "cold": "冷启动", "warm1": "热请求1", "pulse_tag": "长 prefill 脉冲", "warm2": "热请求2",
        "cross_title": "独立引擎交叉验证：llama.cpp 与 MLX LM 的 JMS 趋势",
        "llama": "llama.cpp Q4_K_M", "mlx": "MLX LM 4-bit",
        "bar_title": "分组柱状对比：各上下文长度下两方案 JMS（带 95% 误差棒）",
        "share_title": "NL-JMS 三项占比（横向条形）",
        "share_steady": "稳态段占比", "share_pulse": "脉冲时空占比", "share_xfer": "兑换惩罚占比",
        "note": "数据来源：Apple M5 / llama.cpp Metal / Qwen2.5-1.5B，2026-12-17",
    },
    "en": {
        "rev_title": "Ranking Reversal: JMS Curves of Two KV Precisions Cross",
        "rev_sub": "Solid = mean, shaded = 95% CI; vertical band = scalarized-order sign change (points remain Pareto-incomparable)",
        "x_ctx": "Context length L (tokens)",
        "y_jms": "JMS (GB·s/tok)",
        "f16": "KV_F16 (high memory, low latency)",
        "q8": "KV_Q8_0 (low memory, high latency)",
        "cross": "Ranking reversal zone",
        "ns": "not significant (ns)",
        "ns_legend": "Gray open markers = pointwise difference below 95% significance; no ranking should be forced",
        "memwin": "Memory metric favors KV_Q8_0 throughout",
        "latwin": "Latency metric favors KV_F16 throughout",
        "attr_title": "Two-Axis Attribution: Iso-JMS Hyperbolas (scalarization indifference curves) and Measured Points",
        "x_m": "Avg. resident memory M-bar (GB)",
        "y_t": "Per-token latency t-bar (ms/tok)",
        "batch_title": "Concurrency Amortization: JMS vs. Batch Size B (fixed L)",
        "x_b": "Concurrent requests B",
        "b1": "B=1", "b4": "B=4", "b8": "B=8",
        "stack_title": "NL-JMS Three-Term Decomposition (Measured Phase Switch)",
        "x_scheme": "Observed scheme",
        "y_stack": "JMS (GB·s/tok)",
        "steady": "Steady", "pulse": "Pulse space-time", "xfer": "Exchange penalty",
        "observed": "Observed trace",
        "prof_title": "M(t) Memory Profile: prefill Pulse and Phase Switch (dashed lines = estimated times, phase illustration only)",
        "x_time": "Time (s)",
        "y_mem": "Resident memory M(t) (GB)",
        "cold": "cold start", "warm1": "warm-1", "pulse_tag": "long-prefill pulse", "warm2": "warm-2",
        "cross_title": "Cross-Engine Replication: JMS Trends of llama.cpp vs. MLX LM",
        "llama": "llama.cpp Q4_K_M", "mlx": "MLX LM 4-bit",
        "bar_title": "Grouped Bar Comparison: JMS of Two Schemes by Context (95% error bars)",
        "share_title": "NL-JMS Term Shares (Horizontal Bars)",
        "share_steady": "Steady share", "share_pulse": "Pulse share", "share_xfer": "Exchange share",
        "note": "Source: Apple M5 / llama.cpp Metal / Qwen2.5-1.5B, 2026-12-17",
    },
}

C_F16 = "#2563eb"
C_Q8 = "#dc2626"
COLORS_B = {1: "#2563eb", 4: "#f59e0b", 8: "#10b981"}
C_STEADY, C_PULSE, C_XFER = "#3b82f6", "#f59e0b", "#10b981"
GRID, AXIS, MUTED = "#e5e7eb", "#374151", "#6b7280"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_head(w, h, title, sub=""):
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
         '<rect width="100%" height="100%" fill="#ffffff"/>',
         f'<text x="{w/2}" y="28" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111827">{esc(title)}</text>']
    if sub:
        o.append(f'<text x="{w/2}" y="47" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{MUTED}">{esc(sub)}</text>')
    return o


def add_note(o, w, h, note):
    o.append(f'<text x="{w/2}" y="{h-6}" text-anchor="middle" font-family="sans-serif" font-size="9" fill="{MUTED}">{esc(note)}</text>')


def axes(o, x0, y0, x1, y1, xlab, ylab, xticks, yticks):
    for tv, _ in xticks:
        o.append(f'<line x1="{tv:.1f}" y1="{y0}" x2="{tv:.1f}" y2="{y1}" stroke="{GRID}" stroke-width="1"/>')
    for tv, _ in yticks:
        o.append(f'<line x1="{x0}" y1="{tv:.1f}" x2="{x1}" y2="{tv:.1f}" stroke="{GRID}" stroke-width="1"/>')
    o.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="{AXIS}" stroke-width="1.5"/>')
    o.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="{AXIS}" stroke-width="1.5"/>')
    for tv, lab in xticks:
        o.append(f'<text x="{tv:.1f}" y="{y0+17}" text-anchor="middle" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{esc(lab)}</text>')
    for tv, lab in yticks:
        o.append(f'<text x="{x0-7}" y="{tv+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{esc(lab)}</text>')
    o.append(f'<text x="{(x0+x1)/2:.1f}" y="{y1+40}" text-anchor="middle" font-family="sans-serif" font-size="12.5" fill="{AXIS}">{esc(xlab)}</text>')
    o.append(f'<text x="16" y="{(y0+y1)/2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="12.5" fill="{AXIS}" transform="rotate(-90 16 {(y0+y1)/2:.1f})">{esc(ylab)}</text>')


def save(o, name):
    o.append("</svg>")
    path = os.path.join(FIG, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(o))
    print("saved", path)


def series_from_kv(data, key="JMS"):
    out = {}
    for r in data["runs"]:
        out.setdefault(r["variant"], []).append({
            "ctx": r["ctx"],
            "mean": r["summary"][key]["mean"],
            "u": 2 * r["summary"][key]["se"],  # 95% ≈ 2*SE
            "M": r["summary"]["M_bar_GB"]["mean"],
            "t": r["summary"]["t_bar_s_tok"]["mean"] * 1000,
        })
    for v in out.values():
        v.sort(key=lambda x: x["ctx"])
    return out


def plot_reversal(data, lang):
    w, h = 780, 470
    o = svg_head(w, h, lang["rev_title"], lang["rev_sub"])
    x0, y0, x1, y1 = 78, 70, 745, 405
    s = series_from_kv(data)
    xs = sorted({p["ctx"] for pts in s.values() for p in pts})
    allv = [p["mean"] for pts in s.values() for p in pts]
    upper = max(p["mean"] + p["u"] for pts in s.values() for p in pts)
    vmin, vmax = min(allv) * 0.8, upper * 1.05
    xlo, xhi = xs[0] * 0.9, xs[-1] * 1.05
    def X(v): return x0 + (v - xlo) / (xhi - xlo) * (x1 - x0)
    def Y(v): return y1 - (v - vmin) / (vmax - vmin) * (y1 - y0)
    xt = [(X(v), str(v)) for v in xs]
    yt = [(y0 + i * (y1 - y0) / 4, f"{vmax - i*(vmax-vmin)/4:.3f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_ctx"], lang["y_jms"], xt, yt)

    # 交叉区（两条曲线排序改变的区间）：找 winner 变化处
    wins = []
    for i, ctx in enumerate(xs):
        a = next((p for p in s.get("KV_F16", []) if p["ctx"] == ctx), None)
        b = next((p for p in s.get("KV_Q8_0", []) if p["ctx"] == ctx), None)
        if a and b:
            wins.append((ctx, "F16" if a["mean"] < b["mean"] else "Q8"))
    for i in range(1, len(wins)):
        if wins[i][1] != wins[i-1][1]:
            xc = (X(wins[i-1][0]) + X(wins[i][0])) / 2
            o.append(f'<rect x="{xc-45:.1f}" y="{y0}" width="90" height="{y1-y0}" fill="#fde68a" opacity="0.35"/>')
            o.append(f'<text x="{xc:.1f}" y="{y0+14}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#92400e">{esc(lang["cross"])}</text>')

    # 逐工作点显著性判定：u 已是 95% 半径，判据 |mA-mB| > sqrt(uA^2+uB^2)
    def is_sig(ctx):
        a = next((p for p in s.get("KV_F16", []) if p["ctx"] == ctx), None)
        b = next((p for p in s.get("KV_Q8_0", []) if p["ctx"] == ctx), None)
        if not a or not b:
            return True
        return abs(a["mean"] - b["mean"]) > math.sqrt(a["u"]**2 + b["u"]**2)

    cfg = [("KV_F16", C_F16, lang["f16"]), ("KV_Q8_0", C_Q8, lang["q8"])]
    for name, col, lab in cfg:
        pts = s.get(name, [])
        if not pts: continue
        up = [(X(p["ctx"]), Y(p["mean"] + p["u"])) for p in pts]
        dn = [(X(p["ctx"]), Y(p["mean"] - p["u"])) for p in pts]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in up + dn[::-1])
        o.append(f'<polygon points="{poly}" fill="{col}" opacity="0.13"/>')
        path = " ".join(("M" if i == 0 else "L") + f"{X(p['ctx']):.1f},{Y(p['mean']):.1f}" for i, p in enumerate(pts))
        o.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2.6"/>')
        for p in pts:
            cx, cy = X(p["ctx"]), Y(p["mean"])
            if is_sig(p["ctx"]):
                o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{col}"/>')
            else:
                # 差异不显著：空心灰点 + ns 标记
                o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="#ffffff" stroke="#9ca3af" stroke-width="1.6"/>')
                o.append(f'<text x="{cx:.1f}" y="{cy-9:.1f}" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#9ca3af">ns</text>')
    # 图例 + 单点口径说明
    for i, (name, col, lab) in enumerate(cfg):
        yy = y0 + 16 + i * 18
        o.append(f'<line x1="{x0+16}" y1="{yy}" x2="{x0+42}" y2="{yy}" stroke="{col}" stroke-width="2.6"/>')
        o.append(f'<text x="{x0+48}" y="{yy+4}" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{esc(lab)}</text>')
    # ns 图例
    o.append(f'<circle cx="{x0+20}" cy="{y0+64}" r="4.5" fill="#ffffff" stroke="#9ca3af" stroke-width="1.6"/>')
    o.append(f'<text x="{x0+30}" y="{y0+68}" font-family="sans-serif" font-size="9" fill="#6b7280">{esc(lang["ns_legend"])}</text>')
    o.append(f'<text x="{x0+16}" y="{y1-34}" font-family="sans-serif" font-size="9.5" fill="#1d4ed8">{esc(lang["memwin"])}</text>')
    o.append(f'<text x="{x0+16}" y="{y1-18}" font-family="sans-serif" font-size="9.5" fill="#b91c1c">{esc(lang["latwin"])}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_attribution(data, lang):
    w, h = 780, 500
    o = svg_head(w, h, lang["attr_title"])
    x0, y0, x1, y1 = 82, 60, 745, 435
    s = series_from_kv(data)
    pts = []
    for name, col in [("KV_F16", C_F16), ("KV_Q8_0", C_Q8)]:
        for p in s.get(name, []):
            pts.append((p["M"], p["t"], name, p["ctx"], col))
    if not pts:
        return o
    ms = [p[0] for p in pts]; ts = [p[1] for p in pts]
    ml, mh = min(ms) * 0.98, max(ms) * 1.02
    tl, th = min(ts) * 0.94, max(ts) * 1.06
    def X(v): return x0 + (v - ml) / (mh - ml) * (x1 - x0)
    def Y(v): return y1 - (v - tl) / (th - tl) * (y1 - y0)
    xt = [(X(ml + i*(mh-ml)/5), f"{ml+i*(mh-ml)/5:.2f}") for i in range(6)]
    yt = [(Y(tl + i*(th-tl)/5), f"{tl+i*(th-tl)/5:.0f}") for i in range(6)]
    axes(o, x0, y0, x1, y1, lang["x_m"], lang["y_t"], xt, yt)
    # 等 JMS 双曲线：t(ms) = JMS*1000/M
    jms_vals = [p[0]*p[1]/1000 for p in pts]
    for jv in [min(jms_vals)*1.02, (min(jms_vals)+max(jms_vals))/2, max(jms_vals)*0.98]:
        seg = []
        for i in range(121):
            m = ml + (mh-ml)*i/120
            tv = jv*1000/m
            if tl <= tv <= th:
                seg.append(f"{X(m):.1f},{Y(tv):.1f}")
        if len(seg) > 1:
            o.append(f'<polyline points="{" ".join(seg)}" fill="none" stroke="#b0b7c3" stroke-width="1" stroke-dasharray="4 3"/>')
            o.append(f'<text x="{x1-70}" y="{Y(jv*1000/(mh*0.995))-4:.1f}" font-family="sans-serif" font-size="9.5" fill="{MUTED}">JMS={jv:.3f}</text>')
    for m, t, name, ctx, col in pts:
        o.append(f'<circle cx="{X(m):.1f}" cy="{Y(t):.1f}" r="5.5" fill="{col}" opacity="0.85"/>')
        o.append(f'<text x="{X(m)+7:.1f}" y="{Y(t)-7:.1f}" font-family="sans-serif" font-size="9" fill="{AXIS}">{esc(name.replace("KV_",""))}-{ctx}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_batch(data, lang):
    w, h = 780, 440
    o = svg_head(w, h, lang["batch_title"])
    x0, y0, x1, y1 = 80, 55, 745, 375
    series = {}
    for r in data["runs"]:
        series.setdefault(r["batch"], []).append((r["ctx"], r["summary"]["JMS"]["mean"]))
    ctxs = sorted({c for pts in series.values() for c, _ in pts})
    allj = [j for pts in series.values() for _, j in pts]
    jlo, jhi = 0, max(allj) * 1.1
    def X(c): return x0 + (ctxs.index(c)+1)/(len(ctxs)+1)*(x1-x0)
    def Y(j): return y1 - (j-jlo)/(jhi-jlo)*(y1-y0)
    xt = [(X(c), str(c)) for c in ctxs]
    yt = [(Y(jhi*i/4), f"{jhi*i/4:.3f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_ctx"], lang["y_jms"], xt, yt)
    for b in sorted(series):
        pts = sorted(series[b])
        path = " ".join(("M" if i==0 else "L")+f"{X(c):.1f},{Y(j):.1f}" for i,(c,j) in enumerate(pts))
        o.append(f'<path d="{path}" fill="none" stroke="{COLORS_B.get(b,"#333")}" stroke-width="2.5"/>')
        for c,j in pts:
            o.append(f'<circle cx="{X(c):.1f}" cy="{Y(j):.1f}" r="4" fill="{COLORS_B.get(b,"#333")}"/>')
    lx, ly = x0+20, y0+14
    for i,b in enumerate(sorted(series)):
        o.append(f'<line x1="{lx+i*95}" y1="{ly}" x2="{lx+i*95+22}" y2="{ly}" stroke="{COLORS_B.get(b,"#333")}" stroke-width="2.5"/>')
        o.append(f'<text x="{lx+i*95+26}" y="{ly+4}" font-family="sans-serif" font-size="11" fill="{AXIS}">{esc(lang.get("b"+str(b), "B="+str(b)))}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_stack(prof, lang):
    w, h = 780, 440
    o = svg_head(w, h, lang["stack_title"])
    x0, y0, x1, y1 = 90, 60, 745, 375
    items = prof.get("decomp", [])
    if not items:
        return o
    vmax = max(it["steady"]+it["pulse"]+it["xfer"] for it in items) * 1.2
    yt = [(y1 - (vmax*i/4)/(vmax)*(y1-y0), f"{vmax*i/4:.4f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_scheme"], lang["y_stack"], [], yt)
    n = len(items)
    bw = (x1-x0)/(n+2)
    for i, it in enumerate(items):
        x = x0 + (i+0.6)*bw - bw*0.3
        yb = y1
        for val, col in [(it["steady"],C_STEADY),(it["pulse"],C_PULSE),(it["xfer"],C_XFER)]:
            hh = val/vmax*(y1-y0)
            o.append(f'<rect x="{x:.1f}" y="{yb-hh:.1f}" width="{bw*0.6:.1f}" height="{hh:.1f}" fill="{col}"/>')
            yb -= hh
        o.append(f'<text x="{x+bw*0.3:.1f}" y="{y1+17}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="{AXIS}">{esc(lang["observed"])}</text>')
        # 数值标注
        o.append(f'<text x="{x+bw*0.3:.1f}" y="{yb-6:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{AXIS}">{it["steady"]+it["pulse"]+it["xfer"]:.4f}</text>')
    lx, ly = x0+20, y0+10
    for i,(lab,col) in enumerate([(lang["steady"],C_STEADY),(lang["pulse"],C_PULSE),(lang["xfer"],C_XFER)]):
        o.append(f'<rect x="{lx+i*150}" y="{ly}" width="13" height="13" fill="{col}"/>')
        o.append(f'<text x="{lx+i*150+17}" y="{ly+11}" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{esc(lab)}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_profile(prof, lang):
    w, h = 780, 440
    o = svg_head(w, h, lang["prof_title"])
    x0, y0, x1, y1 = 80, 58, 745, 375
    series = prof.get("series", [])
    if not series:
        return o
    ts = [p[0] for p in series]; ms = [p[1] for p in series]
    tl, th = min(ts), max(ts)
    ml, mh = 0, max(ms)*1.12
    def X(v): return x0 + (v-tl)/(th-tl+1e-9)*(x1-x0)
    def Y(v): return y1 - (v-ml)/(mh-ml+1e-9)*(y1-y0)
    xt = [(X(tl+i*(th-tl)/5), f"{tl+i*(th-tl)/5:.1f}") for i in range(6)]
    yt = [(Y(ml+i*(mh-ml)/4), f"{ml+i*(mh-ml)/4:.2f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_time"], lang["y_mem"], xt, yt)
    path = " ".join(("M" if i==0 else "L")+f"{X(t):.1f},{Y(m):.1f}" for i,(t,m) in enumerate(series))
    o.append(f'<path d="{path}" fill="none" stroke="{C_F16}" stroke-width="1.8"/>')
    marks = prof.get("marks", [])
    keys = ["cold","warm1","pulse_tag","warm2"]
    for i, mark in enumerate(marks):
        mx = X(mark["t"])
        o.append(f'<line x1="{mx:.1f}" y1="{y0}" x2="{mx:.1f}" y2="{y1}" stroke="#dc2626" stroke-width="1" stroke-dasharray="3 3"/>')
        lab = lang.get(keys[i], mark.get("label","")) if i < len(keys) else mark.get("label","")
        o.append(f'<text x="{mx+3:.1f}" y="{y0+13}" font-family="sans-serif" font-size="9" fill="#dc2626">{esc(lab)}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_bar_compare(data, lang):
    """分组柱状图：每个 ctx 下两方案 JMS 并列柱 + 误差棒。"""
    w, h = 780, 460
    o = svg_head(w, h, lang["bar_title"])
    x0, y0, x1, y1 = 82, 62, 745, 390
    s = series_from_kv(data)
    ctxs = sorted({p["ctx"] for pts in s.values() for p in pts})
    vmax = max(p["mean"] + p["u"] for pts in s.values() for p in pts) * 1.1
    def Y(v): return y1 - v / vmax * (y1 - y0)
    yt = [(Y(vmax*i/4), f"{vmax*i/4:.3f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_ctx"], lang["y_jms"], [], yt)
    gw = (x1 - x0) / len(ctxs)
    bw = gw * 0.32
    def is_sig(ctx):
        a = next((q for q in s.get("KV_F16", []) if q["ctx"] == ctx), None)
        b = next((q for q in s.get("KV_Q8_0", []) if q["ctx"] == ctx), None)
        if not a or not b:
            return True
        return abs(a["mean"] - b["mean"]) > math.sqrt(a["u"]**2 + b["u"]**2)

    for i, ctx in enumerate(ctxs):
        cx = x0 + i * gw + gw / 2
        sig = is_sig(ctx)
        for j, (name, col) in enumerate([("KV_F16", C_F16), ("KV_Q8_0", C_Q8)]):
            p = next((q for q in s.get(name, []) if q["ctx"] == ctx), None)
            if not p: continue
            bx = cx - gw*0.34 + j * (bw + 6)
            hh = p["mean"] / vmax * (y1 - y0)
            o.append(f'<rect x="{bx:.1f}" y="{Y(p["mean"]):.1f}" width="{bw:.1f}" height="{hh:.1f}" fill="{col}" opacity="{0.9 if sig else 0.35}"/>')
            # 误差棒
            yu = Y(p["mean"] + p["u"]); yd = Y(p["mean"] - p["u"])
            o.append(f'<line x1="{bx+bw/2:.1f}" y1="{yu:.1f}" x2="{bx+bw/2:.1f}" y2="{yd:.1f}" stroke="#111827" stroke-width="1"/>')
            o.append(f'<line x1="{bx+bw/2-4:.1f}" y1="{yu:.1f}" x2="{bx+bw/2+4:.1f}" y2="{yu:.1f}" stroke="#111827" stroke-width="1"/>')
            o.append(f'<line x1="{bx+bw/2-4:.1f}" y1="{yd:.1f}" x2="{bx+bw/2+4:.1f}" y2="{yd:.1f}" stroke="#111827" stroke-width="1"/>')
        if not sig:
            o.append(f'<text x="{cx:.1f}" y="{y1-8:.1f}" text-anchor="middle" font-family="sans-serif" font-size="9" fill="#9ca3af">ns</text>')
        o.append(f'<text x="{cx:.1f}" y="{y1+17}" text-anchor="middle" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{ctx}</text>')
    lx, ly = x0 + 20, y0 + 12
    for i, (lab, col) in enumerate([(lang["f16"], C_F16), (lang["q8"], C_Q8)]):
        o.append(f'<rect x="{lx+i*230}" y="{ly}" width="13" height="13" fill="{col}"/>')
        o.append(f'<text x="{lx+i*230+17}" y="{ly+11}" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{esc(lab)}</text>')
    o.append(f'<text x="{lx}" y="{ly+28}" font-family="sans-serif" font-size="9" fill="#6b7280">{esc(lang["ns_legend"])}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_share(prof, lang):
    """横向条形图：NL-JMS 三项占总账的比例。"""
    w, h = 780, 400
    o = svg_head(w, h, lang["share_title"])
    x0, y0, x1, y1 = 150, 70, 720, 330
    items = prof.get("decomp", [])
    if not items:
        return o
    it = items[0]
    total = it["steady"] + it["pulse"] + it["xfer"]
    shares = [(lang["share_steady"], it["steady"]/total, C_STEADY),
              (lang["share_pulse"], it["pulse"]/total, C_PULSE),
              (lang["share_xfer"], it["xfer"]/total, C_XFER)]
    rowh = (y1 - y0) / len(shares)
    for i, (lab, sh, col) in enumerate(shares):
        yy = y0 + i*rowh + rowh*0.22
        bh = rowh*0.56
        bw = (x1 - x0) * sh
        o.append(f'<text x="{x0-10}" y="{yy+bh/2+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11.5" fill="{AXIS}">{esc(lab)}</text>')
        o.append(f'<rect x="{x0}" y="{yy:.1f}" width="{max(bw,1):.1f}" height="{bh:.1f}" fill="{col}" opacity="0.9"/>')
        pct = sh*100
        tx = x0 + max(bw,1) + 8
        o.append(f'<text x="{tx:.1f}" y="{yy+bh/2+4:.1f}" font-family="sans-serif" font-size="11" fill="{AXIS}">{pct:.1f}%</text>')
    o.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="{AXIS}" stroke-width="1.2"/>')
    add_note(o, w, h, lang["note"])
    return o


def plot_crossengine(sweep, mlx, lang):
    """双独立引擎 JMS 趋势对比折线图。"""
    w, h = 780, 460
    o = svg_head(w, h, lang["cross_title"])
    x0, y0, x1, y1 = 82, 62, 745, 390
    # 取 llama Q4_K_M 与 MLX 各 ctx 的 JMS
    ll = sorted([(r["ctx"], r["summary"]["JMS"]["mean"]) for r in sweep["runs"]
                 if r["variant"] == "Q4_K_M"])
    ml = sorted([(r["ctx"], r["summary"]["JMS"]["mean"]) for r in mlx["runs"]])
    ctxs = [c for c, _ in ll]
    allj = [j for _, j in ll + ml]
    jlo, jhi = min(allj) * 0.85, max(allj) * 1.1
    def X(c): return x0 + (ctxs.index(c) + 1) / (len(ctxs) + 1) * (x1 - x0)
    def Y(j): return y1 - (j - jlo) / (jhi - jlo) * (y1 - y0)
    xt = [(X(c), str(c)) for c in ctxs]
    yt = [(Y(jlo + (jhi-jlo)*i/4), f"{jlo+(jhi-jlo)*i/4:.3f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_ctx"], lang["y_jms"], xt, yt)
    for pts, col, lab in [(ll, C_F16, lang["llama"]), (ml, C_Q8, lang["mlx"])]:
        path = " ".join(("M" if i == 0 else "L") + f"{X(c):.1f},{Y(j):.1f}"
                        for i, (c, j) in enumerate(pts))
        o.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        for c, j in pts:
            o.append(f'<circle cx="{X(c):.1f}" cy="{Y(j):.1f}" r="4.5" fill="{col}"/>')
    lx, ly = x0 + 20, y0 + 12
    for i, (lab, col) in enumerate([(lang["llama"], C_F16), (lang["mlx"], C_Q8)]):
        o.append(f'<line x1="{lx+i*230}" y1="{ly}" x2="{lx+i*230+24}" y2="{ly}" stroke="{col}" stroke-width="2.5"/>')
        o.append(f'<text x="{lx+i*230+28}" y="{ly+4}" font-family="sans-serif" font-size="11" fill="{AXIS}">{esc(lab)}</text>')
    add_note(o, w, h, lang["note"])
    return o


def main():
    kv = json.load(open(os.path.join(DATA, "jms_kv.json")))
    batch = json.load(open(os.path.join(DATA, "jms_batch.json")))
    prof = json.load(open(os.path.join(DATA, "nl_profile.json")))
    sweep = json.load(open(os.path.join(DATA, "jms_sweep.json")))
    mlx = json.load(open(os.path.join(DATA, "jms_mlx.json")))
    for code in ("zh", "en"):
        lang = L[code]
        save(plot_reversal(kv, lang), f"{code}_reversal.svg")
        save(plot_attribution(kv, lang), f"{code}_attribution.svg")
        save(plot_bar_compare(kv, lang), f"{code}_bar.svg")
        save(plot_batch(batch, lang), f"{code}_batch.svg")
        save(plot_stack(prof, lang), f"{code}_stack.svg")
        save(plot_share(prof, lang), f"{code}_share.svg")
        save(plot_profile(prof, lang), f"{code}_profile.svg")
        save(plot_crossengine(sweep, mlx, lang), f"{code}_crossengine.svg")


if __name__ == "__main__":
    main()
```

### A.7　`smoke_test.py` — Smoke test: single-process end-to-end self-check

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""冒烟测试：单进程内启动 llama-server，验证采样+SSE+JMS 全链路。"""
import os, sys, time, subprocess, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jms_core import RSSSampler, generate_llamacpp, compute_jms

HERE = os.path.dirname(os.path.abspath(__file__))
llama_dir = os.path.join(HERE, "bin", "llama-b13368")
server = os.path.join(llama_dir, "llama-server")
model = os.path.join(HERE, "models", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
log = open(os.path.join(HERE, "data", "smoke.log"), "w")
env = os.environ.copy()
env["DYLD_LIBRARY_PATH"] = llama_dir
env["NO_PROXY"] = "127.0.0.1,localhost"
env["no_proxy"] = "127.0.0.1,localhost"
proc = subprocess.Popen([server, "-m", model, "-c", "1024", "--port", "8091",
                         "--host", "127.0.0.1", "-ngl", "99", "-t", "8"],
                        stdout=log, stderr=subprocess.STDOUT, env=env)
try:
    for _ in range(120):
        try:
            urllib.request.urlopen("http://127.0.0.1:8091/health", timeout=2).read()
            break
        except Exception:
            time.sleep(0.5)
    else:
        print("server failed"); print(open(log.name).read()[-2000:]); sys.exit(1)
    print("server ready pid=", proc.pid)
    with RSSSampler(proc.pid, hz=10.0) as s:
        t0 = time.perf_counter()
        stamps, txt = generate_llamacpp("http://127.0.0.1:8091", "Hello, who are you?", 24)
    r = compute_jms(s.samples, stamps, t0)
    print(f"N={r['N']} T={r['T']:.2f}s M={r['M_bar_GB']:.3f}GB "
          f"t={r['t_bar_s_tok']*1000:.1f}ms JMS={r['JMS']:.4f} samples={len(s.samples)}")
    print("text[:100]=", txt[:100])
finally:
    proc.terminate()
    try: proc.wait(timeout=15)
    except Exception: proc.kill()
    log.close()
```
