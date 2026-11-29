# NOTE — 重构开发要求记录（协作协议文件）

> 协议：每次收到用户的新要求、指令时，**必须先阅读本 NOTE** 再开始开发。
> 本 NOTE 内容由用户的指令建立与更新，开发者不得擅自修改其中记录的要求。
> 2026-11-28 清理：已实现条目的技术细节以对应代码文件头部注释为准，NOTE
> 只保留要求、决断与有效约束；未来实验与待办统一移步 TODO.md。

## 1. 项目定位

正在开发重构的是**时序预测领域的检索增强算法实验项目**
（Retrieval-Augmented Forecasting, RAF：把训练库中相似历史片段（含真实未来）
检索出来拼接进上下文，增强时序基础模型如 Chronos 的预测）。

## 2. 参考代码来源

| 来源 | 地址 | 用途 |
|---|---|---|
| 原文献代码仓库 | https://github.com/kutaytire/Retrieval-Augmented-Time-Series-Forecasting | 论文原始实现，可部分参考 |
| 待重构代码 | https://github.com/waterdog180/TSFM.git | 重构对象，可部分参考其实现 |

环境备注：待重构代码已在本地克隆于工作区 `tmp/TSFM/`，可直接阅读对照。

## 3. 开发流程要求（硬性约束）

1. **严格遵指示**：项目的重构、开发过程必须严格按照用户给出的具体要求来；
2. **冲突即中断**：遇到需要冲突的内容，或需要额外补充信息与决策的，
   **中断开发过程，直接告诉用户**，不得自行猜测决策后继续；
3. **纯文字开发**：不需要在重构环境中构建完整运行环境，更不需要实际运行任何
   代码（不装依赖、不执行验证）；只做纯文字的代码开发。
4. **交付验收**：每次重构、修改完成后，**必须把代码发送给用户验证验收**；
   验收与验证由用户手动进行。
5. **NOTE 同步清理**：具体注释只要在代码文件中有即可，NOTE 不做细节重复；
   内容实现后，其细节以代码文件头部注释为准，NOTE 中对应的已实现条目随之
   清理，保持 NOTE 只记录**尚未实现**的要求与决策。后续重构开发过程同样执行。

## 4. 编码规范

1. **写好注释**，注释不关注单个函数的输入输出格式，而是描述：
   - 每一段代码的**逻辑与功能**；
2. **文件头部注释**：每个代码文件头部描述该文件的
   - 功能边界
   - 核心函数
   - 接口
   - 简洁的要点提示
3. **残余清理**：所有的 TODO 与滞后实现内容，在完成实现、或者迁移完成后，
   需要清理残余代码与注释，保持代码文件干净。

## 5. 已实现决断索引（技术细节以对应代码文件头部注释为准）

| 决断 | 日期 | 落点 |
|---|---|---|
| Config 二分：UnitConfig 身份牌 / SystemConfig 执行资源（代码内构造，不进 yaml） | 2026-11-21 | src/rag_tsfm/config |
| 检索算法范式：工厂注册表 + 协议分离（build_library / resolve_hits），run_unit 对算法零感知 | 2026-11-21 | retrieval 子包 |
| UnitConfig：C/H ↔ Cr/Hr 解耦（当前算法 Cr==C 硬校验，不等长机制预留） | 2026-11-21 | config/unit_config.py |
| 检索边界迁移 + 测试引擎三段式（prepare / resolve_hits / iter_test_samples） | 2026-11-21 | run_unit + retrieval/pipeline |
| 性能三优化 MR1/MR2/MR3：资源统一加载 / 检索库外环翻转 / 预测批化（口径切换点 predict_batch_size=64 进身份牌，旧结果报废） | 2026-11-21 | manager / naive_raf / run_unit |
| 零驻留改造：建库只存引用，检索期现嵌现销（monash_weather 800GB 边界定案） | 2026-11-21 | naive_raf/algorithm.py |
| 评估子包：gluonts 0.15.1 ev 镜像（masked 语义修正见 §6.5） | 2026-11-26 | evaluation 子包 |
| 段间标记 marker_head/tail 四字段（默认无标记与历史逐位等价） | 2026-11-23 | assemble / factory |
| 测试切片滚动口径 num_rolls / distance 进身份牌 | 2026-11-23 | config / windows |
| 多卡执行拓扑（见 §6.3） | 2026-11-27 | manager / loader / vendor |

## 6. 有效约束与口径（红线）

1. **vendored 冻结**：chronos 底本 amazon-science/chronos-forecasting
   v1.1~v1.2 **禁止升级**（上游 v2.x 结构断裂，升级即破坏论文复现口径）；
   两份形态缺一不可（chronos_local.py 推理管线 + chronos_training/ 训练
   引擎）。数值语义冻结、设备管道已适配（实例设备化，验收 = 单卡同单元
   逐位一致），细节见 vendor/chronos/README.md。
2. **禁硬盘暂存**任何中间数据（库嵌入/数据缓存/命中列表一律内存/显存
   驻留，HF datasets 自带下载缓存除外）；库超内存直接 raise，不设降级/
   回退路径；bf16 降精度、池化向量、FAISS 近似索引均不做。
3. **设备是执行资源不进身份牌**（devices 增减不触碰判重与历史结果）；
   单元内 RNG 消耗顺序 = 身份口径（微批不拆卡）；并行 ≡ 串行逐位一致
   （构造性保证）；**spawn 为硬约束**（CUDA 初始化后 fork 损坏上下文）。
4. **论文复现口径锁死**：series 划分 [0.7, 0.1, 0.2] seed=42、
   num_rolls=1（>1 为诊断扩展口径，身份牌天然隔离）、distance=20（单窗
   惰性）、step_size=1、top_n=1、bf16、num_samples=20 / temperature=1.0 /
   top_k=50 / top_p=1.0、max_history=C。
5. **评估口径 = gluonts 0.15.1 ev masked 语义**（2026-11-28 B1 审计修正，
   修正此前"朴素 NaN 毒化"的错误镜像）：标签/历史 NaN 位置级剔除、
   den=0（常数历史）切片剔除、预测 NaN→0 于反归一化之后；细节见
   evaluation 包内文件头。
6. **模型口径与行键映射**（2026-11-28 tiny 验证 + 行键决断）：论文 Table
   行 "m"（作者称 Mini）实为 chronos-t5-tiny（验证：FRED-MD/ETTh wQL
   偏差 -2.2%/-0.4% vs mini 的 -26.9%/-9.4%；原仓库 README 微调节明示
   "Chronos Mini" → amazon/chronos-t5-tiny）。复现/核验层行键：**tiny→"t"、
   mini→"m"、base→"b" 三模型同地位**（_model_key 显式映射，tiny 不借用
   "m" 行键避免混淆）；论文对照经显式别名 t ↔ 论文行 "m"（论文行键
   "m-RAF"/"m-Base" 为作者命名，保持原样）。**后续实验无特别指定一律用
   chronos-t5-tiny**；base / mini 保留为同地位可选。
7. **检索 encoder 口径**（2026-11-29 排查）：检索嵌入与预测**共用同一
   Chronos 管线**——manager 经 load_pipeline(chronos_config.model_id)
   构造单实例，同时注入 naive_raf（embed）与 forecasting（predict）；
   naive_raf 无自有权重（镜像原仓库 build_library_embed_cache）。
   encoder 版本**随单元 model_id 走**：tiny 纠正后 tiny 单元检索嵌入 =
   chronos-t5-tiny 的 T5 encoder（m=mini、b=base 各自跟随），与论文
   m/b 行协议一致。**风险记录：HF revision 未锁定**——from_pretrained
   默认拉 main 最新修订，与原仓库/论文下载时点的权重快照可能不同
   （"复现总体略优于论文"的候选系统性来源，见 TODO A.5）。另注：
   TODO B 的 learned retriever 已决断 embedding 骨干选 base（tiny
   encoder 不作检索骨干）——新实验设计，不改本复现口径。
8. **result 分级存储布局**（2026-11-29 用户拍板）：三级目录 + 全同文件
   `<root>/<数据集>/<模型>/<算法>/units.json`——数据集级 = 原始数据集
   来源（划分等细节参数不进路径，共文件堆积、identity 区分）；模型级 =
   最终推理模型型号 + 代际标注 **chronos1-***（二代扩展留位；检索
   encoder 身份**不进路径**——异模型 encoder 实验的变体记录共文件，
   身份牌区分）；算法级 = 检索算法种类（与 factory 注册表同构；
   **learned retriever checkpoint 变体必须进 AlgorithmConfig，不得开
   新目录**）。result_path 字段保留、语义变更 = **分级根目录地址**
   （执行存储资源，随身份牌走——同一实验族内必须恒定；更换 root 不
   搬移已有记录）。路径解算单一来源 = result/layout.py（纯函数，
   运行时/迁移/读取方共用）；叶子文件首元素 = 自描述头（保存分级
   路径），append 落位一致性校验 fail-loud（记录落错文件不可能静默
   发生）；判重聚合跳过文件头。分区纪律：分区轴只选稳定、全交叉、
   低基数的空间轴（数据集/模型/算法），变异轴（C/H/种子/markers/
   划分方法/encoder/checkpoint）一律留身份牌共文件；单叶 >50MB 且
   持续增长 → 升级 JSONL 追加格式（而非加分区层）。迁移工具 =
   scripts/code_tool/migrate_result_layout.py（一次性：result_path
   改写 + 三级落位 + 源归档；**执行前置 = 无在跑实验进程**）。

## 7. 待开发备忘（未实现）

1. **训练与实验的关系**（滞后）：训练/微调算法单独运行获取 checkpoint，
   实验运行时只消费训练结果；微调产物经 weights_registry 登记，评估侧
   以 model_id: "registry:..." 引用。
2. **子进程边界**（训练编排层 run.py 迁移时落实）：vendored train.py 以
   子进程调用，定位路径 root/vendor/chronos/chronos_training/train.py
   （迁移中唯一必须修改的调用点，其余调用链零改动）。
3. **result 后处理**（滞后）：实验完成后由独立数据处理程序读取 result
   重新格式化；结果写入与身份判重工具已迁入 src/rag_tsfm/result。
4. **数据校验**（滞后，config 模块）：数值正性、no_retrieval 的 None
   规则、quantiles 范围、yaml schema 统一补齐；现有下游 fail-loud 兜底
   （工厂 isinstance/name 校验、naive_raf 的 top_k 与 Cr==C 长度校验）。
5. **Cr ≠ C 不等长适配机制**（为未来检索算法预留）：池化/投影/分段比较
   待设计。
