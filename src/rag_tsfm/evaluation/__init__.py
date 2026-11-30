# src/evaluation/__init__.py
"""
evaluation 子包 —— 评估口径的唯一实现点（MASE / WQL / MAE）
============================================================

【定位与来历】（决断 2026-11-26，"评估口径对齐"波次）
  复现 vs 论文的逐格对照定位出两大系统性偏差，全部源于评估口径与
  gluonts（论文仓库经 gluonts 0.15.1 ev API 出数）不一致；本波把
  MASE/WQL 从 run_unit 内联实现迁出，按 gluonts 0.15.1 源码语义
  一比一镜像，run_unit 只做消费。修复项与证据：
    1. WQL 聚合语义：旧"逐切片比值的无权均值"（含 max(Σ|y|,1e-10)
       兜底）→ gluonts WeightedSum 口径（Σ分子/Σ分母跨全切片池化，
       幅值加权）。旧口径下单个全零真值切片经 1e-10 兜底被乘成
       ~1e10，是 Traffic/Weather 格均值 1e7~1e10 的直接机制；
    2. WQL 损失形：旧对称 2·|y−q̂| → pinball 2·|(y−q̂)·(1{q̂≥y}−q)|
       （分位不对称加权）；
    3. MASE 缩放项：旧"全历史一阶差分"→ seasonality 查表（按 freq）
       作用在**最后 C 点**的截断历史上（原仓库 benchmark yaml 的
       max_history=C 经 gluonts splitter 截断实例 past，评估器看到的
       历史即模型上下文；seasonality ≥ len(past) 时回落 lag=1）；
    4. NaN 语义：预测端 nan→0（镜像原仓库 denormalize_predictions
       尾部的 torch.nan_to_num）；池化分子 nansum（NaN 计 0，镜像
       ev Sum 聚合）——NN5 恢复有限值；
    5. freq 口径：DataConfig.freq 加载期与数据真实频率
       （pd.infer_freq 镜像）fail-loud 校验（data_loader 落地）。

【对外接口】
  slice_metric_terms(...)       单切片充分统计量（分子/分母标量组，
                                进 result 的 slice_results——任何聚合
                                变体都可由它后计算，B1 决断 2026-11-26；
                                2026-11-29 追加 MAE 两字段 mae_num_sum /
                                mae_n_valid，追加式扩展、旧记录空缺容忍）
  aggregate_unit_metrics(...)   单元级聚合（论文口径 metrics MASE/wQL +
                                MAE 扩展（决断 2026-11-29，绝对量纲读数，
                                服务"检索准 ≠ 对 Chronos 有帮助"的最终
                                误差读数）+ 诊断 summary：逐切片比值的
                                mean/std/n）
  get_seasonality(...)          freq → 季节性滞后查表（0.15.1 镜像，
                                经用户环境实测 [H,D,M,Q,10min]→
                                [24,1,12,4,144] 校验）

【不做】
  - 预测生成与反归一化（run_unit/vendored 职责）；
  - 结果存储与判重（src/result）；
  - 任何"更好看"的口径偏离——本包的唯一定义来源是 gluonts 0.15.1
    源码语义与原仓库调用方式，逐位可对拍优先。
"""

from .metrics import aggregate_unit_metrics, slice_metric_terms
from .seasonality import get_seasonality

__all__ = ["aggregate_unit_metrics", "slice_metric_terms", "get_seasonality"]
