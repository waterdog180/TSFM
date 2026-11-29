# TODO — 未来实验与待办事项（2026-11-28 自 NOTE 清理移入）

> 本文件暂存"尚未开始/待执行"的实验与工程事项；完成一项划除一项。
> 已实现内容的细节以代码文件头注释为准（见 NOTE.md §5 决断索引）。

## A. 复现收尾（当前工作流的直接后续）

1. **m 行换 tiny 重跑（行键决断 2026-11-28，见 NOTE §6.6）**：
   `run_baseline_comparison.py` 的 `MODELS` 扩为三模型同地位选项
   （amazon/chronos-t5-tiny / -mini / -base）；`run_paper_repro.py` 的
   `_model_key` 显式映射 **tiny→"t"**、mini→"m"、base→"b"（tiny 不借用
   论文行键 "m"，避免与真实 mini 混淆）；论文对照经显式别名 t ↔ 论文行
   "m"（论文 Table 行键 "m-RAF"/"m-Base" 为作者命名，保持原样）。
   本轮重跑 tiny：B1 144 + B2 120 单元（b 行判重跳过）。顺序：ETTh /
   FRED-MD / NN5 / Covid 小库先行，traffic / weather 大库放最后（多卡
   并行）。**后续实验无特别指定一律用 tiny**（已同步 NOTE §6.6）。
2. **masked 口径重跑范围（2026-11-29 迁移逐记录判据收窄）**：实际不可救
   仅 **nn5**（48 单元 × 2 代历史记录；b/m 行均含）——`--datasets nn5
   --force-rerun`；Weather 的 inf 已由迁移精确复算修复（92 条 recomputed
   桶）、Covid 存储指标与切片标量全有限（V3 等价，无需重跑）——较此前
   "NN5/Covid/Weather 72 单元"预估收窄；Traffic 同 Weather。无 NaN 数据集
   （ETTh1 / FRED-MD）既有 b 行记录保留；nn5 双代旧记录由 last-wins
   自然压掉，无需手工清理。
3. 重跑后重出 B1/B2 逐格对照 + Average gmean 列，验收 t 行（论文行 m）
   收敛（预期 tiny 后 dev 收敛至 ±5% 级，与 b 行同水平）。
4. **结果文件迁移脚本（已执行 ✓ 2026-11-29）**：
   `scripts/analysis/migrate_result_records.py`（临时代码，纯标准库）——
   默认 dry-run 只分析，`--apply` 落盘；逐记录：① `config.retrieval` 补
   `"time_filter": null`（缺键才补，已有值不动）；② 存储指标非有限但
   切片标量全有限 → 按 V3 masked 语义精确复算 MASE/WQL（den=0 剔除，
   summary 同步——weather C=100 的 inf 也属此类，自动修复）；③ 任一切
   片标量含 NaN/±inf（位置级信息丢失）→ 写 `<result>.rerun_list.csv`
   需重跑清单（分组打印，--force-rerun 范围）。安全：备份
   `<result>.bak-<UTC>`、伴生锁 LOCK_EX + 原子写、幂等（重复执行
   backfilled=0）、迁移审计报告 `<result>.migration_report.json`。
   迁移后仍需重跑：tiny 全部（264）+ 清单所列单元（NN5/Covid/Weather
   b 行 72 起）；mini 行保留为审计对照（行键 "m"，与 tiny "t" 不冲突）。
5. **"复现总体略优于论文"偏差排查（2026-11-29 提出）**：复现值贴合论文
   但逐格 dev 噪声中总体偏负。候选来源与排查实验（按成本排序）：
   a. **切片数分层判别（零成本先行）**：按 n_slices 分层看 dev——大格
      （weather/traffic 数千切片）dev ≈ 0 → 小样本格噪声主导（ETTh/
      FRED-MD 每格仅 4 切片）；大格亦系统性偏负 → 转向 b/c；
   b. **采样种子单侧性**：同单元 sampling_seed ∈ {42..46} ×5 重跑，
      看 dev 分布带是否跨过论文值（跨过 → 噪声带解释成立；全偏负 →
      系统性来源坐实）；
   c. **HF revision 对照**（NOTE §6.7 风险）：同单元指定 revision=
      论文时点快照 vs 当前 main 重跑对照（先从原仓库环境/requirements
      取论文时期 revision hash）；
   d. **gluonts 版本 pin**：原仓库 requirements 的 gluonts 版本与
      0.15.1 对比（masked 语义跨版本差异）。
   判据：大格趋零 + 种子带宽覆盖论文值 → 现状可接受（结论记录 NOTE）；
   系统性偏负 → revision 锁定进 ChronosConfig 并重跑受影响格。
6. **分级布局迁移（工具就绪，待真机执行，NOTE §6.8）**：
   `scripts/code_tool/migrate_result_layout.py`（dry-run 默认，--apply
   落盘）——平面 zeroshot.json → `<root>/<数据集>/<模型>/<算法>/
   units.json`（三级 + 自描述文件头 + result_path 改写为根目录）。**顺序
   = 先迁移再跑 tiny 全量**（tiny 直接写新树，避免跑完二次搬动）；前置
   = 无在跑实验进程；运行时（manager/入口脚本/可视化）与读取方聚合
   已适配分级树，迁移后判重跨脚本继续生效。

## B. 可学习检索器（下一阶段实验，立项书 2026-11-28 + 差距分析）

**核心想法**：固定检索优化"过去形状相似"，本实验训练检索器优化"对未来
预测有帮助"——对比学习 dense retriever：正样本 = candidate future 与
真实 future 各自标准化后 MSE 最小的候选；InfoNCE（温度 τ）；编码器阶梯
CNN → 小 Transformer → frozen Chronos encoder + projection head → LoRA
（起步做第 1 或第 3 档）。推理仍走 RAF 拼接 [k; v; q] → Chronos。

**最小实验**：ETTh1 + Tourism、固定 C/H、k=1、固定 Chronos 不训预测模型、
四方法对比——No Retrieval / Random Retrieval / Fixed Retrieval（现有
naive_raf）/ Learned Retrieval（前两者工厂已注册，现成）；检索质量指标
Recall@1 / Recall@5 + 命中 candidate future 与真实 future 的平均距离；
预测指标 MAE（待补）+ MASE + WQL。最重要看最终预测误差（检索准 ≠ 对
Chronos 有帮助）。

**泄漏防线（立项书 §8，硬规范）**：query encoder 不见真实 future、key
encoder 不编 candidate future；同序列候选与 query 高度重叠的窗口排除
（gap 约束——**现有代码无此机制，训练样本生成器必须内建**）；库不含测试
预测窗信息；candidate future 只在检索完成后交给预测模型。

**工程缺口与准备顺序**（估 4-6 个工作日）：
1. 训练子包：样本生成器（含泄漏防线）→ CNN / frozen-Chronos+projection
   编码器（encoder 冻结 → 库嵌入可离线预计算，训练期无需 GPU 常驻
   Chronos）→ InfoNCE 训练循环 + checkpoint 与训练超参身份牌；
2. `learned_raf` 算法注册（工厂 `_REGISTRY` 加一项 + 子包）：低维库预
   编码驻留（d=64 时 260 万窗 ≈ 660MB——当年 403GB 零驻留痛点在低维
   投影下反转，预编码驻留重新可行）+ 点积 top-k（需 k>1；naive_raf 的
   k=1 快路径不通用）；
3. 评估扩展：metrics 补 MAE（gluonts masked 语义 `MAE[0.5]`）；检索质量
   分析脚本（消费 resolve_hits 的 top-k 输出）；
4. 扩展项二期：预测效果标签（每候选真跑一次 Chronos，计算量大）、
   no-retrieval gate（相似度阈值 → 低于阈值返回空命中，**现有 assemble
   空命中自动退化机制现成**）、召回 + 重排序、跨数据集检索。

**架构红利**：算法协议 / 工厂注册表 / 空命中退化（gate 落点）/ assemble
通道全部现成，run_unit 零改动。embedding 骨干选 **base**（b 行验证最优；
tiny 的 encoder 不作检索骨干）。

**口径决断**：沿用 series 划分与论文可比（Fixed Retrieval 同口径）；
检索器训练在 70% 训练池**内部**按时间切 train/val；立项书 §8 的 temporal
划分作为后续敏感性实验。

## C. 段间标记消融实验（2026-11-23 决断的实验面，代码已就绪）

- zero + len{1,4} 为温和首选；float_max/min 为对抗性极端，单独 arm；
- 标记使 context 变长：大 C + 大 top_n 时留意 Chronos 512 上限
  （当前口径最远 ~320+，安全）。

## D. 注入侧时刻通道（考察决断 2026-11-28，前置闸：复现口径全量落盘）

- 结论：v1（chronos-t5 冻结底本）**不可行**（无通道概念 + 量化词表错配 +
  接续语义混乱），仅可作反例消融（失败即论文的负对照证据）；正路 =
  **Chronos-2**（arXiv 2510.15821）协变量通道：检索窗 + 其真实未来作为
  组内附加序列（cross-learning）+ 日历特征协变量列——group attention
  明确拒绝拼接注入，构成 RAF 拼接机制在 v2 上的重构点（TS-RAG 走表示层
  融合、TimeRAG 走文本 prompt，均未占此缝；Chronos-2 内建 time index
  仅为相对位置，日历语义空隙仍在，新颖性未被上游吃掉）。
- 实施注意：时刻相位按 freq 规则生成（复用 get_seasonality 查表），不
  直接读不规则 timestamp 列（monash 部分序列时间戳不规则）；消融顺序：
  仅日历协变量 → 检索窗组内注入 → 两者组合。
- 文献锚点：RAF（arXiv 2411.08249）/ RAFT 同名异文（2505.04163）/
  TimeRAG（2412.16643）/ TS-RAG（2503.07649）——检索与注入均无时刻信息；
  日历特征在传统预测链路（AutoML / skforecast）为成熟增益。

## E. 论文其余不可一比一核验项（run_paper_repro 范围外，暂缓）

- Table 3（Moirai / TimesFM / Lag-Llama 四架构对比）；
- Table 17（Advanced RAF 微调）——依赖训练编排层与 weights_registry
  （NOTE §7.1/§7.2）；
- Figure 1-2（合成实验）、附录 G（腐蚀鲁棒性）。

## F. 质疑性研究：series 划分的隐性时间泄漏（2026-11-28 提出）

**质疑核心**：series 划分（70/10/20 按序列随机切）只隔离"序列身份"，不
隔离"时间轴"——同一数据集的训练库序列与测试序列覆盖同一段历史时期。
RAF 的检索命中（来自训练库）可能与查询测试窗处于**同一时段**：命中片段
的 future 携带同时段平行序列的共同冲击/事件信息，检索增强的收益可能部分
来自"同时段平行信息"而非"历史模式重演"。这是对原研究实验设计有效性的
质疑（论文自身即用 series 划分，属协议层面问题而非复现偏差）；若成立，
论文的收益解释需修正，本身可构成独立研究贡献，并与 TODO B 互补（可学习
检索器学到的可能恰是"跨序列同时段关联"——两实验可互为证据）。

**三个验证实验**（由弱到强）：

1. **检索命中时刻重合检验（诊断性，先做）**：统计 naive_raf 命中窗口的
   时间戳区间与查询测试窗时间戳的重合率（按数据集给分布）。前置小改：
   命中引用 (series_idx, start) 未进 slice_results——补记录或在诊断脚本
   中重放检索；时间戳 = 序列起点 Period + 索引×freq（HF 数据集含
   timestamp 列；freq 换算可复用 data_loader 的 infer_freq 机制）。
2. **config 开关：剔除同时刻候选后的增强效果对比（干预性）**：加一个
   划分/建库开关——候选窗时间区间与测试查询窗时间区间重合者从检索库
   剔除（形态二选一或都做：建库期全局过滤 / 检索期逐查询过滤），对比
   开/关两 arm 的 RAF−Base 增益差。增益大幅缩水 → "同时段平行信息"
   的泄漏贡献成立。
   **开关已预留（2026-11-28，逻辑后置开发）**：
   `RetrievalConfig.time_filter: Optional[str] = None`——None = 不过滤
   （现状口径，随身份牌 asdict 走）；预留值 "global"（建库期全局剔除）/
   "per_query"（检索期逐查询剔除），非 None 一律工厂构建期 fail-loud
   拦截（`factory.build_retrieval_pipeline`），实现落地后移除拦截即可。
3. **series vs temporal 划分全矩阵对比（口径对照）**：同一矩阵分别以
   split_method=series 与 split_method=temporal 跑（temporal 已实现：
   每序列前/中/后三段，库 = 前段、测试 = 末段——命中时间天然早于查询
   时间，时间隔离口径）。对比 Fixed Retrieval 增益与 Base 水平随划分
   方式的变化：temporal 下增益显著缩水 → 质疑成立。

**判据与产出**：三个实验的结论互为支撑；若 series 划分下检索增强收益
主要来自同时段平行信息 → 论文评估协议的有效性问题坐实（新贡献点），
并直接影响 TODO B 的实验设计（learned retriever 的标签生成必须内建
时间隔离，避免把"同时段关联"学成检索目标）。
