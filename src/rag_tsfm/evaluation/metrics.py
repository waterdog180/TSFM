# src/rag_tsfm/evaluation/metrics.py
"""
metrics.py —— MASE / WQL / MAE 的 gluonts 0.15.1 ev API 镜像口径（masked 语义修正版）
====================================================================================

【镜像来源】论文仓库评估 = gluonts ev API（run_chronos.py: evaluate_forecasts(
    forecasts, test_data, metrics=[MASE(), MeanWeightedSumQuantileLoss(0.1..0.9)])）：

  **masked 语义（2026-11-28 B1 审计修正）**：evaluate_forecasts 默认
  mask_invalid_label=True（gluonts/model/evaluation.py）——标签与过去
  （insample）的 NaN/±inf 经 np.ma.masked_invalid 逐**位置**剔除；且 np.ma
  除法对分母 0 自动 mask（该位置/实例被剔除而非 inf）。本模块此前误按
  "朴素 numpy + NaN 毒化聚合"镜像（那是 gluonts.evaluation 旧 Evaluator 的
  行为，不是本仓库实际调用的 ev API），导致 NN5/Covid 的 MASE=nan、
  Traffic 常数窗 MASE=inf、NN5 的 WQL 随 C 单调被压低——B1 审计定案。

  逐指标镜像（masked 语义下）：
  - MASE = Mean(|label − q̂₀.₅| / seasonal_error)（跨 全实例×全位置 的未
      掩码项取均值；H 恒定时等价于有效切片比值的均值）：
      分子  逐位置 |y − q̂₀.₅|，标签 NaN/±inf 位置剔除；
      分母  seasonal_error(past, freq)——past 的 NaN 位置剔除（见
            seasonality.seasonal_error 的 masked 版）；den=0（常数历史）
            或任一侧非有限 → 该切片整体剔除（np.ma 除零自动 mask 镜像）；
  - WQL = mean_q[ Σ有效位置 pinball_q / Σ有效位置 |y| ]（WeightedSum 池化；
      标签无效位置从分子分母**同位置**剔除——非切片级整片剔除）；
  - quantile_loss(q) = Σ_t 2·|(y−q̂_t)·(1{q̂_t≥y} − q)|（pinball α 加权；
      分位预测 q̂_t = np.quantile(samples, q, axis=0)，与
      SampleForecast.quantile 逐位一致）；
  - MAE = Σ有效位置 |y − q̂₀.₅| / Σ有效位置数（决断 2026-11-29，用户采纳；
      gluonts ev MAE()[0.5] 的 masked Mean 口径镜像 = 跨全实例×全位置的
      未掩码绝对误差池化均值，与 MASE 分子同源但取**和**而非均值+分母）。
      定位：绝对量纲读数（原始单位、无基线、无归一），与 MASE（季节基线
      相对量）/ wQL（分布质量、|y| 归一相对量）互补——TODO B 核心命题
      "检索准 ≠ 对 Chronos 有帮助"的最终误差读数：MASE 的改善会被分母
      （季节基线强度）稀释或放大，wQL 评的是分布形状，MAE 的臂间差
      直接就是"检索增强把绝对误差降了多少"；
  - 预测侧 NaN→0 在消费点（run_unit._denormalize_predictions 尾部，镜像
    原仓库 denormalize_predictions）——进本模块的 samples 恒有限。

【充分统计量设计】（B1 决断 2026-11-26 + masked 修正 2026-11-28
  + MAE 两字段扩展 2026-11-29）
  逐切片存 {series_idx, roll, mase_num, mase_den, wql_num[], abs_y_sum,
  mae_num_sum, mae_n_valid}：
  - mase_num  有效标签位置的 mean|y − q̂₀.₅|（标签全无效 → nan）
  - mase_den  有效差分对的 seasonal_error（过去全无效 → nan；常数历史 → 0）
  - wql_num   有效标签位置的逐分位 pinball 和（全无效 → 0.0，masked 求和）
  - abs_y_sum 有效标签位置的 Σ|y|（全无效 → 0.0）
  - mae_num_sum 有效标签位置的 Σ|y − q̂₀.₅|（MAE 分子；全无效 → 0.0，
    masked 求和语义，与 mase_num 同源不同聚）
  - mae_n_valid  有效标签位置数（MAE 分母；聚合层池化 Σ/Σ）
  聚合层按 masked 语义剔除/池化。**旧记录的充分统计量是 NaN 毒化口径，
  不可与新口径混算**：NaN 受影响数据集（NN5/Covid/Weather）需 --force-rerun
  重跑后统一口径（无 NaN 数据集的新旧差异仅 denorm eps 项，<1e-6 相对量级）。
  MAE 两字段为**追加式扩展**：旧记录缺这两字段 → 空缺容忍（聚合层跳过，
  不作 0 贡献以免偏置；部分覆盖时警告备案），MASE/wQL 不受影响。

【已废除的旧口径】
  - max(Σ|y|, 1e-10) 除零兜底（全零真值切片被乘成 ~1e10，爆炸根源）；
  - 对称 2·|y−q̂| 损失形；
  - 全历史一阶差分 MASE 缩放项；
  - **朴素 NaN 毒化聚合（"Mean 不换 nanmean / nansum 切片级"）——2026-11-28
    审计定案为镜像对象错误**：gluonts ev 的真实行为是 masked 位置级剔除。
"""

import logging
from typing import Dict, List

import numpy as np

logger = logging.getLogger(__name__)


def _pinball_sum(y: np.ndarray, q_hat: np.ndarray, q: float) -> float:
    """单切片单分位的 pinball 分子：Σ_t 2·|(y−q̂)·(1{q̂≥y} − q)|（有效位置）。"""
    return float(np.sum(2.0 * np.abs((y - q_hat) * ((q_hat >= y) - q))))


def slice_metric_terms(prediction_samples: np.ndarray, ground_truth: np.ndarray,
                       quantiles: List[float], insample: np.ndarray,
                       seasonality: int) -> Dict:
    """单切片充分统计量（进 result.slice_results 的最小充分记录）。

    prediction_samples (num_samples, H) 已反归一化至真实尺度且已
    nan_to_num（消费点职责，镜像原仓库 denormalize 尾部）；insample
    为最后 C 点截断历史（真实尺度）；seasonality 为该单元的查表值。

    标签无效位置（NaN/±inf，gluonts mask_invalid_label 镜像）从 MASE
    分子、WQL 分子分母中同位置剔除；insample 的无效位置由 masked 版
    seasonal_error 剔除。

    返回 {
      "mase_num":    有效位置的 mean|y − q̂₀.₅|（MASE 分子；全无效 → nan）
      "mase_den":    seasonal_error(insample, seasonality)（MASE 分母；
                     全无效过去 → nan，常数历史 → 0）
      "wql_num":     [Σ有效位置 pinball_q(y, q̂_t) for q in quantiles]
                     （全无效 → 0.0，masked 求和语义）
      "abs_y_sum":   Σ有效位置 |y|（WQL 池化分母的分片；全无效 → 0.0）
      "mae_num_sum": Σ有效位置 |y − q̂₀.₅|（MAE 分子；全无效 → 0.0，
                     masked 求和语义；2026-11-29 MAE 扩展追加字段）
      "mae_n_valid": 有效标签位置数（MAE 分母；聚合层池化 Σ/Σ）
    }
    """
    y = np.asarray(ground_truth, dtype=np.float64)
    samples = np.asarray(prediction_samples, dtype=np.float64)

    # gluonts mask_invalid_label 镜像：标签无效位置逐位置剔除
    valid = np.isfinite(y)
    point = np.quantile(samples, 0.5, axis=0)

    if valid.any():
        abs_err = np.abs(y[valid] - point[valid])
        mase_num = float(np.mean(abs_err))
        mae_num_sum = float(np.sum(abs_err))       # 与 mase_num 同源，取和
    else:
        mase_num = float("nan")        # 全无效标签 → 实例整体 masked
        mae_num_sum = 0.0              # masked 求和语义：全无效 → 0 贡献

    from .seasonality import seasonal_error
    mase_den = seasonal_error(np.asarray(insample, dtype=np.float64), seasonality)

    wql_num = []
    for q in quantiles:
        q_hat = np.quantile(samples, q, axis=0)
        if valid.any():
            wql_num.append(_pinball_sum(y[valid], q_hat[valid], q))
        else:
            wql_num.append(0.0)        # masked 求和语义：全无效 → 0 贡献
    abs_y_sum = float(np.sum(np.abs(y[valid]))) if valid.any() else 0.0

    return {"mase_num": mase_num, "mase_den": mase_den,
            "wql_num": wql_num, "abs_y_sum": abs_y_sum,
            "mae_num_sum": mae_num_sum, "mae_n_valid": int(valid.sum())}


def aggregate_unit_metrics(slice_terms: List[Dict]) -> tuple:
    """单元级聚合（论文口径 metrics + MAE 扩展 + 诊断 summary）。

    metrics：
      MASE = 有效切片（den>0 且两侧有限）的 num/den 均值——np.ma 除零
             自动 mask 的等价剔除；全无效 → nan（与 gluonts 全掩码一致）；
      wQL  = mean_q( nansum_slices(wql_num_q) / nansum_slices(abs_y_sum) )
             ——WeightedSum 池化（无效切片以 0 贡献进出两侧，等价于
             位置级 masked 求和）；分母 0 → nan（gluonts 掩码除法镜像）；
      MAE  = Σ切片 mae_num_sum / Σ切片 mae_n_valid（决断 2026-11-29：
             gluonts ev MAE[0.5] masked Mean 口径镜像——位置池化均值）。
             **旧记录空缺容忍**：缺 mae 字段的记录不参与分子分母（不作
             0 贡献以免偏置）；部分覆盖 → 警告备案；全空缺 → nan
             （metrics 形状不变，下游 .get 消费）。
    summary（诊断，非论文口径）：有效切片的逐切片比值分布 mean/std/n。
    """
    if not slice_terms:
        raise ValueError("无任何测试切片产出聚合指标（测试流为空或全部被截断）")

    with np.errstate(divide="ignore", invalid="ignore"):
        num = np.array([t["mase_num"] for t in slice_terms], dtype=float)
        den = np.array([t["mase_den"] for t in slice_terms], dtype=float)
        ratios = num / den
        # np.ma 除零自动 mask 的等价镜像：den=0（常数历史）或任一侧非有限
        # （全 NaN 标签 / 全 NaN 过去）的切片整体剔除
        valid = np.isfinite(ratios) & (den > 0)
        mase = float(np.mean(ratios[valid])) if valid.any() else float("nan")

        wql_num = np.array([t["wql_num"] for t in slice_terms], dtype=float)
        abs_y_sum = np.array([t["abs_y_sum"] for t in slice_terms], dtype=float)
        pooled_num = np.nansum(wql_num, axis=0)
        pooled_den = float(np.nansum(abs_y_sum))
        wql_pooled = pooled_num / pooled_den if pooled_den > 0 else \
            np.full(pooled_num.shape, np.nan)
        wql = float(np.mean(wql_pooled))

        # MAE 池化（决断 2026-11-29；旧记录空缺容忍见 docstring）
        have_mae = [("mae_num_sum" in t) and ("mae_n_valid" in t)
                    for t in slice_terms]
        if any(have_mae):
            if not all(have_mae):
                logger.warning(
                    f"MAE 充分统计量部分覆盖: {sum(have_mae)}/{len(slice_terms)} "
                    "切片含 mae 字段（旧记录空缺容忍——缺字段切片不参与 "
                    "MAE 分子分母；MASE/wQL 不受影响）")
            mae_num = np.array([t["mae_num_sum"] for t, ok in zip(slice_terms, have_mae) if ok])
            mae_cnt = np.array([t["mae_n_valid"] for t, ok in zip(slice_terms, have_mae) if ok])
            total = float(mae_cnt.sum())
            mae = float(mae_num.sum() / total) if total > 0 else float("nan")
        else:
            mae = float("nan")

        # 诊断摘要：有效切片的逐切片比值分布（供分析层对照，非论文口径）
        fin = np.isfinite(ratios) & (den > 0)
        slice_wql = np.full(len(slice_terms), np.nan)
        pos = abs_y_sum > 0
        if pos.any():
            slice_wql[pos] = np.mean(
                wql_num[pos] / abs_y_sum[pos, None], axis=1)
        summary = {
            "MASE": {"mean": float(np.mean(ratios[fin])) if fin.any() else float("nan"),
                     "std": float(np.std(ratios[fin])) if fin.any() else float("nan"),
                     "n": int(fin.sum())},
            "wQL": {"mean": float(np.nanmean(slice_wql)) if np.isfinite(slice_wql).any()
                    else float("nan"),
                    "std": float(np.nanstd(slice_wql)) if np.isfinite(slice_wql).any()
                    else float("nan"),
                    "n": int(np.isfinite(slice_wql).sum())},
        }

    return {"MASE": mase, "wQL": wql, "MAE": mae}, summary
