# NOTE — 重构开发要求记录（协作协议文件）

> 协议：每次收到用户的新要求、指令时，**必须先阅读本 NOTE** 再开始开发。
> 本 NOTE 内容由用户的指令建立与更新，开发者不得擅自修改其中记录的要求。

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

## 5. 待开发备忘录（架构决策记录；已实现条目的细节以代码文件头部注释为准，随实现清理）

1. **训练与实验的关系**（滞后）：需要训练或微调的算法单独运行获取
   checkpoint，运行实验时只消费训练结果。
2. **result 后处理**（滞后，将落在 src/result 子包）：实验完成后由单独的
   数据处理程序读取 result 并重新格式化；实验代码只负责生产数据（结果
   写入与身份判重工具已迁入 src/result）。
3. **Config 二分**（已实现于 src/config，细节见各文件头部注释）：UnitConfig
   实验身份牌全量定义（含 yaml 加载 load_experiment_configs）；SystemConfig
   滞后开发——现仅含已消费字段 chronos_device（Chronos_Device 专属设备
   字段，按消费方分设、与种子分离同哲学）/ lib_build_batch_size，**与 unit
   不走同一加载管线**（代码内构造，不进 yaml），其余资源口径按需增补。
4. **检索算法范式**（已实现于 retrieval 子包）：向量映射比对为主流范式；
   random_retrieval / no_retrieval 非向量策略并列，同一管线框架，run_unit
   对算法零分支。
5. **UnitConfig 结构**（已实现于 src/config/unit_config.py；含 C/H ↔ Cr/Hr
   解耦拆分：RetrievalConfig.context_length / prediction_length 即行文的
   Cr/Hr，与 DataConfig 的 C/H 解耦；当前算法要求 Cr == C，长度不匹配直接
   报错——拆分为适配未来算法预留，不等长处理机制 TODO）。
6. **retrieval 边界迁移**（已实现于 retrieval 子包与 run_unit 测试引擎）。
7. **评估子包**（滞后，2026-11-20 MASE 决断）：
   - MASE/WQL 内联实现（run_unit）将来被评估子包吸收；
   - **seasonality 随数据频率推导**（gluonts 口径查表：D→1、H→24、M→12、
     B→5、T→1440、S→3600；倍频整除取商如 "2h"→12；不整除或未收录回落 1
     并告警），**EvaluationConfig 不设 seasonality 字段**（原口径中它不是
     用户可配参数，显式字段方案已否决）；数据频率来自 DataConfig.freq，
     频率别名归一化由 data 子包负责（滞后）；实现方式二选一届时再定：
     镜像 get_seasonality 映射表，或安装 gluonts 后直接委托
     evaluate_forecasts（以原仓库 requirements.txt 锁定的 gluonts 版本为准）；
   - 对拍清单：① run_unit MASE 分母现为一阶差分口径（原硬编码
     MASE_SEASONALITY 常量已弃用移除），仅与日度数据恰好一致（待对拍）；
     ② MASE 点预测 median（0.5 分位）——已证实一致；③ WQL
     分位 0.1~0.9 与 EvaluationConfig.quantiles 默认——已证实一致；④ 原仓库
     MASE 分母受 max_history 截断影响，与本重构"全历史 insample"口径有
     差异（待对拍）。
8. **数据校验**（滞后，config 模块 TODO）：数值正性、no_retrieval 的 None
   规则、quantiles 范围、yaml schema 等统一补齐；现有下游 fail-loud 兜底
   （工厂 isinstance/name 校验、naive_raf 的 top_k 与 Cr==C 长度校验）。

## 6. Chronos 代码管理（分支溯源结论 2026-11-20；已实现部分的细节以
## vendor/chronos/README.md 与 src/models/loader.py 文件头为准）

- **冻结身份**：chronos 相关代码均为冻结的第三方 vendored 代码（底本
  amazon-science/chronos-forecasting v1.1~v1.2，含 embed()、无
  predict_quantiles()），**禁止升级**（上游 v2.x 结构断裂，升级即破坏论文
  复现口径）；两份形态都保留、缺一不可（chronos_local.py 推理管线 +
  chronos_training/ 训练引擎）。
- **已实现**：vendor/chronos/ 整目录平移（cmp 字节级校验零改动）+ README；
  单一消费面 src/models/loader.py（仅 from_pretrained / predict / embed
  三方法，禁 import vendored 内部类）；vendor 层不感知 config（设备经
  loader 从 SystemConfig 下发，采样参数属 ChronosConfig 经方法参数传入）。
- **设备管理决断**（方案 A：Chronos_Device 单设备注入 + fail-loud 守卫，
  2026-11-20）：SystemConfig.chronos_device 专属字段（按消费方分设字段，
  与种子分离同哲学）+ 加载段传参、运算段全局注入（SYS_DEVICE 兼容垫片 +
  幂等重绑）+ 同进程多设备 fail-loud 守卫；不支持一次运行多设备，未来
  升级为"每设备独立模块实例"方案——细节见 loader 文件头要点提示。
- **子进程边界**（滞后，训练编排层 run.py 迁移时落实）：以子进程调用
  vendored train.py，定位路径 = root/"vendor"/"chronos"/"chronos_training"/
  train.py——这是迁移中唯一必须修改的调用点，其余调用链零改动。
- **weights_registry 衔接**（滞后）：微调产物 checkpoint 经 weights_registry
  登记，评估侧仅以 model_id: "registry:..." 引用消费，实验运行时不训练
  （备忘录 §5.1）。
