"""
compute_scores.py
=================
对 Naive RAF 与 Baseline 的评测 CSV（由 run_chronos.py 输出）计算聚合相对分数。

本文件提供两套口径：
1. 主流程（agg_relative_score）：全数据集聚合口径——对全部 (数据集, 上下文长度 C)
   条目的比值取几何平均，输出一个全局相对分（默认运行路径）。
2. 工具函数（per_dataset_relative_scores）：按数据集内部计算相对比值——论文 F.5 口径，
   逐数据集对 C 取几何平均，得到每个数据集的聚合相对分。当前保留备用、未接入主流程，
   供后续按数据集粒度分析时调用。

指标方向约定（论文 Appendix F.5）：
    r_d,C = s_RAF(d,C) / s_base(d,C)，值低于 1 表示检索增强（RAF）优于基线（Base）。
本文件所有输出均遵循该方向。
"""
import pandas as pd
from scipy.stats import gmean
import sys


def agg_relative_score(model_df: pd.DataFrame, baseline_df: pd.DataFrame) -> pd.Series:
    """全数据集聚合的相对分数（主流程口径）。

    对两份 CSV 中按行对齐的全部 (数据集, 上下文长度 C) 条目，逐指标
    （MASE / WQL）计算 model_df 相对 baseline_df 的比值，再取几何平均。

    返回 Series[WQL, MASE]，值 < 1 表示 model（RAF）整体优于 baseline。

    注意：
    - 比值按行计算，要求两份 CSV 来自同一批配置、行序一致；
    - dataset 索引允许重复（每个数据集对应多个 C），重复索引下 pandas
      按位置对齐，已用合成数据验证逐行对应无误；
    - 本函数语义为 model/baseline，调用方需保证实参顺序（见主流程）。
    """
    relative_score = model_df.drop("model", axis="columns") / baseline_df.drop(
        "model", axis="columns"
    )
    return relative_score.agg(gmean)


def per_dataset_relative_scores(
    model_df: pd.DataFrame, baseline_df: pd.DataFrame
) -> pd.DataFrame:
    """按数据集内部计算相对比值（论文 F.5 口径）——工具函数，暂未接入主流程。

    论文 F.5：r_d,C = s_RAF(d,C) / s_base(d,C)，值 < 1 表示改进；
    同一数据集内对多个上下文长度 C 取几何平均，得到该数据集的聚合相对分。

    返回 DataFrame：index = 数据集名（唯一），columns = [MASE, WQL]，
    每个单元格 = 该数据集在全部 C 上的几何平均相对比值。

    使用示例（后续按数据集粒度分析时）：
        per_ds = per_dataset_relative_scores(raf_df, base_df)
        print(per_ds)            # 每个数据集一个 <1 的改进系数
        print(per_ds.mean())     # 跨数据集平均（对应论文 §5.2 的 overall averages）
    """
    relative_score = model_df.drop("model", axis="columns") / baseline_df.drop(
        "model", axis="columns"
    )
    # 先对每个数据集分组，组内逐指标取几何平均（即对该数据集的全部 C 聚合）
    per_dataset = relative_score.groupby(level=0).apply(
        lambda g: pd.Series({c: gmean(g[c]) for c in g.columns})
    )
    return per_dataset


# 命令行用法：python compute_scores.py path/to/baseline/scores path/to/RAF/scores
if len(sys.argv) != 3:
    print("Usage: python compute_scores.py path/to/baseline/scores path/to/RAF/scores")
    sys.exit(1)

baseline_scores_path = sys.argv[1]
raf_scores_path = sys.argv[2]

# 读入两份 CSV（run_chronos.py 输出，列：dataset / model / MASE / WQL）
# 注意命名：base_df 装 baseline 分数、raf_df 装 RAF 分数。
# （原版此处变量名与实际内容相反，是"参数反传"bug 的根源，已修正。）
base_df = pd.read_csv(baseline_scores_path).set_index("dataset")
raf_df = pd.read_csv(raf_scores_path).set_index("dataset")

# 主流程（修复后）：agg_relative_score(model, baseline) 的语义是 model/baseline，
# 此处实参传 (raf_df, base_df) → 计算 RAF/Base，与论文 F.5 的 r_d,C 方向一致（<1 为改进）。
# 聚合口径保持原样：对全部 (数据集 × C) 行取几何平均（全数据集聚合）。
agg_score_df = agg_relative_score(raf_df, base_df)

print(agg_score_df)
