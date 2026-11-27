# src/evaluation/metrics.py
"""
metrics.py —— MASE / WQL 的 gluonts 0.15.1 ev API 镜像口径
============================================================

【镜像来源】论文仓库评估 = gluonts ev API：
    evaluate_forecasts(forecasts, metrics=[MASE(),
                       MeanWeightedSumQuantileLoss(0.1..0.9)], ...)
  逐指标镜像：
  - MASE = mean_instances( |label − q̂₀.₅| / seasonal_error(past, freq) )
      （ev MASE 的 Mean 聚合：逐实例求值后跨实例取均值）；
  - WQL = mean_q[ Σ_instances·quantile_loss(q) / Σ_instances·|label| ]
      （WeightedSum：分子分母跨全实例池化后求比值，幅值加权——大
      体量序列主导分母池，是论文 WQL 数值的定义性口径）；
  - quantile_loss(q) = Σ_t 2·|(y−q̂_t)·(1{q̂_t≥y} − q)|（pinball α
      加权；分位预测 q̂_t = np.quantile(samples, q, axis=0)，与
      SampleForecast.quantile 逐位一致）；
  - Sum 聚合 = nansum（NaN 计 0）；Mean 聚合 = 朴素均值（NaN 会
      毒化——镜像原样，不替换 nanmean）。

【充分统计量设计】（B1 决断 2026-11-26）
  逐切片只存 {series_idx, roll, mase_num, mase_den, wql_num[], abs_y_sum}
  五组标量——单元级论文口径、逐切片比值口径、均值/方差摘要等一切
  聚合变体都可由它后计算；不再保存全量明细，也不再只存最终标量。

【已废除的旧口径】
  - max(Σ|y|, 1e-10) 除零兜底（全零真值切片被乘成 ~1e10，爆炸根源）；
  - 对称 2·|y−q̂| 损失形；
  - 全历史一阶差分 MASE 缩放项。
  池化分母在极端情形可为 0（全体真值零）→ WQL = 0/0 = nan（或
  num>0 时 inf），与 gluonts 原样一致，不设保护。
"""

from typing import Dict, List

import numpy as np


def _pinball_sum(y: np.ndarray, q_hat: np.ndarray, q: float) -> float:
    """单切片单分位的 pinball 分子：Σ_t 2·|(y−q̂)·(1{q̂≥y} − q)|。"""
    return float(np.sum(2.0 * np.abs((y - q_hat) * ((q_hat >= y) - q))))


def slice_metric_terms(prediction_samples: np.ndarray, ground_truth: np.ndarray,
                       quantiles: List[float], insample: np.ndarray,
                       seasonality: int) -> Dict:
    """单切片充分统计量（进 result.slice_results 的最小充分记录）。

    prediction_samples (num_samples, H) 已反归一化至真实尺度且已
    nan_to_num（消费点职责，镜像原仓库 denormalize 尾部）；insample
    为最后 C 点截断历史（真实尺度）；seasonality 为该单元的查表值。

    返回 {
      "mase_num":  mean_H|y − q̂₀.₅|（MASE 分子）
      "mase_den":  seasonal_error(insample, seasonality)（MASE 分母）
      "wql_num":   [Σ_t pinball_q(y, q̂_t) for q in quantiles]
      "abs_y_sum": Σ_t|y|（WQL 池化分母的分片）
    }
    """
    y = np.asarray(ground_truth, dtype=np.float64)
    samples = np.asarray(prediction_samples, dtype=np.float64)

    point = np.quantile(samples, 0.5, axis=0)
    mase_num = float(np.mean(np.abs(y - point)))

    from .seasonality import seasonal_error
    mase_den = seasonal_error(np.asarray(insample, dtype=np.float64), seasonality)

    wql_num = [
        _pinball_sum(y, np.quantile(samples, q, axis=0), q) for q in quantiles
    ]
    abs_y_sum = float(np.sum(np.abs(y)))

    return {"mase_num": mase_num, "mase_den": mase_den,
            "wql_num": wql_num, "abs_y_sum": abs_y_sum}


def aggregate_unit_metrics(slice_terms: List[Dict]) -> tuple:
    """单元级聚合（论文口径 metrics + 诊断 summary）。

    metrics（论文口径，逐位镜像 ev API）：
      MASE = mean_slices(mase_num / mase_den)——Mean 聚合，NaN 毒化
             镜像原样（不换 nanmean）；
      wQL  = mean_q( nansum_slices(wql_num_q) / nansum_slices(abs_y_sum) )
             ——WeightedSum 池化；分母为 0 时按 gluonts 原样产生
             nan/inf（errstate 压制除零告警，数值行为不变）。
    summary（诊断，本重构新增；逐切片比值分布）：
      {"MASE": {mean,std,n}, "wQL": {mean,std,n}}——wQL 的逐切片值 =
      mean_q(wql_num_q / abs_y_sum)（即旧逐切片口径），仅供对照分析。
    """
    if not slice_terms:
        raise ValueError("无任何测试切片产出聚合指标（测试流为空或全部被截断）")

    with np.errstate(divide="ignore", invalid="ignore"):
        # numpy 域除法（float64 向量除零 → inf，非 Python ZeroDivisionError）——
        # 镜像 gluonts：常数历史切片的 MASE = inf 是原仓库的合法输出
        num = np.array([t["mase_num"] for t in slice_terms], dtype=float)
        den = np.array([t["mase_den"] for t in slice_terms], dtype=float)
        mases = num / den

        wql_num = np.array([t["wql_num"] for t in slice_terms], dtype=float)
        abs_y_sum = np.array([t["abs_y_sum"] for t in slice_terms], dtype=float)

        mase = float(np.mean(mases))
        pooled_num = np.nansum(wql_num, axis=0)
        pooled_den = np.nansum(abs_y_sum)
        wql_pooled = pooled_num / pooled_den if pooled_den else \
            np.full(pooled_num.shape, np.nan)
        wql = float(np.mean(wql_pooled))

        # 诊断摘要：逐切片比值分布（含旧口径形态，供分析层对照）
        slice_wql = np.mean(wql_num / abs_y_sum[:, None], axis=1)
        summary = {
            "MASE": {"mean": float(np.mean(mases)),
                     "std": float(np.std(mases)), "n": int(len(mases))},
            "wQL": {"mean": float(np.mean(slice_wql)),
                    "std": float(np.std(slice_wql)), "n": int(len(slice_wql))},
        }

    return {"MASE": mase, "wQL": wql}, summary
