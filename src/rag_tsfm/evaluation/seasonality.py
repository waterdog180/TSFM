# src/rag_tsfm/evaluation/seasonality.py
"""
seasonality.py —— freq → 季节性滞后查表（gluonts 0.15.1 镜像口径）
====================================================================

【镜像来源】gluonts 0.15.1 time_feature.get_seasonality + evaluation
  指标层的 seasonal_error 调用方式（论文仓库经 gluonts ev API 出数，
  requirements 锁定 gluonts==0.15.1 / pandas==2.2.3）。

【镜像语义】
  1. get_seasonality(freq)：
       to_offset(freq) 解析 → 查映射表（offset.name 优先，base.name
       兜底，均未命中取默认 1）→ offset.n > 1 时"整除取商、不整除
       回落默认"；
     映射表带 pandas 2.x 规范别名（h/min/ME/QE/YE/s，2.2 起旧别名
     H/T/M/Q/Y 触发 FutureWarning 但仍可解析）——经用户环境实测
     gluonts 0.15.1 + pandas 2.2.3：[H,D,M,Q,10min] → [24,1,12,4,144]，
     本实现必须逐值复现该结果（沙箱断言见开发记录）。
  2. seasonal_error(past, seasonality)（2026-11-28 B1 审计修正为
     **masked 语义**）：镜像 gluonts/ev/ts_stats.py 的 seasonal_error——
     evaluate_forecasts 默认 mask_invalid_label=True，past 经
     np.ma.masked_invalid 后进入本函数，**含 NaN/±inf 端点的差分对被
     剔除**（masked 数组均值自动排除），不再被单个 NaN 毒化（旧实现
     朴素 mean 是 NN5/Covid/Weather MASE=nan 的根源）。
     lag = seasonality，seasonality >= len(past) 时回落 lag = 1（源码
     原样）；常数历史 → 0.0（合法输出，聚合层对 den=0 切片做 np.ma
     除零自动 mask 的等价剔除——见 metrics.aggregate_unit_metrics）；
     全无效过去 → nan（下游剔除该切片）。无 eps 兜底（镜像原样）。

【B1/B2 各数据集的有效 lag】（C 截断下，freq=数据真实频率）
  ETTh/Traffic: m=24（24<C 恒成立）；FRED-MD: m=12；Covid/NN5/Weather:
  m=1（三者均为日度数据——weather 的 freq 以 fail-loud 守卫实测为准
  pd.infer_freq='D'，Monash weather 为 3010 条日序列，不是 10-min 数据）；
  B2 monthly: C=10 回落 m=1，C=15/18/21 → m=12。
"""

import numpy as np
import pandas as pd

# freq → 季节性滞后（gluonts 0.15.1 DEFAULT_SEASONALITIES 的等价镜像；
# 键集覆盖 pandas 2.2 的规范别名（h/min/ME/QE-DEC/YE-DEC...，实测
# to_offset("Q").name == 'QE-DEC' 带锚月后缀）与旧别名——以用户环境
# 实测输出为准：[H,D,M,Q,10min] → [24,1,12,4,144]）
DEFAULT_SEASONALITIES = {
    "Y": 1, "YE": 1, "YE-DEC": 1, "YE-JAN": 1, "YE-FEB": 1, "YE-MAR": 1,
    "YE-APR": 1, "YE-MAY": 1, "YE-JUN": 1, "YE-JUL": 1, "YE-AUG": 1,
    "YE-SEP": 1, "YE-OCT": 1, "YE-NOV": 1, "A-DEC": 1,
    "Q": 4, "QE": 4, "QE-DEC": 4, "QE-JAN": 4, "QE-FEB": 4, "QE-MAR": 4,
    "QE-APR": 4, "QE-MAY": 4, "QE-JUN": 4, "QE-JUL": 4, "QE-AUG": 4,
    "QE-SEP": 4, "QE-OCT": 4, "QE-NOV": 4,
    "M": 12, "ME": 12,
    "W": 1, "W-SUN": 1, "W-MON": 1, "W-TUE": 1, "W-WED": 1, "W-THU": 1,
    "W-FRI": 1, "W-SAT": 1,
    "D": 1,
    "B": 5,
    "H": 24, "h": 24,
    "T": 1440, "min": 1440,
    "S": 3600, "s": 3600,
}


def get_seasonality(freq: str, seasonality_default: int = 1) -> int:
    """freq → 季节性滞后（gluonts 0.15.1 get_seasonality 镜像）。

    解析链：to_offset(freq) → offset.name 查表 → base.name 兜底 →
    默认值；offset.n > 1 时整除取商、不整除回落默认。与用户环境
    gluonts 0.15.1 + pandas 2.2.3 的实测输出逐值一致：
    [H,D,M,Q,10min] → [24,1,12,4,144]。
    """
    offset = pd.tseries.frequencies.to_offset(freq)
    if offset.name in DEFAULT_SEASONALITIES:
        seasonality = DEFAULT_SEASONALITIES[offset.name]
    else:
        seasonality = DEFAULT_SEASONALITIES.get(
            offset.base.name, seasonality_default)

    if offset.n > 1:
        if seasonality % offset.n == 0:
            seasonality = seasonality // offset.n
        else:
            seasonality = seasonality_default
    return seasonality


def seasonal_error(past: np.ndarray, seasonality: int) -> float:
    """截断历史的季节性缩放项（gluonts ev ts_stats masked 镜像，无 eps）。

    lag = seasonality；seasonality >= len(past) 时回落 lag = 1（源码原样）。
    差分对 |x[t] − x[t−lag]| 中含 NaN/±inf 端点的对剔除（masked 语义，
    2026-11-28 审计修正——旧实现被单个 NaN 毒化为 nan）。常数历史 → 0.0
    （聚合层剔除 den=0 切片）；全无效过去 → nan（聚合层剔除该切片）。
    """
    lag = seasonality if seasonality < len(past) else 1
    y_t = past[:-lag]
    y_tm = past[lag:]
    diffs = np.abs(y_t - y_tm)
    valid = np.isfinite(diffs)
    if valid.any():
        return float(diffs[valid].mean())
    return float("nan")
