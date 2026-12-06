# src/rag_tsfm/data/data_loader.py
"""
data_loader.py —— 数据集加载与划分（data 子包）
================================================

【核心函数】
  load_data(config)                      对外唯一接口：加载 + 划分
                                         （config = UnitConfig | DataConfig，
                                         isinstance 分派——TODO F 决断 8 修订）
  _extract_sequences(hf_dataset[, with_timestamps])
                                         HF 数据集 → 序列数组（展开序列列；
                                         可选同序返回 asi8 时间层）
  _split_by_series(seqs, ratios, seed)   按序列划分（镜像原仓库）
  _split_by_temporal(seqs, data_config)  按时间划分（序列内前中后）
  _split_by_series_excl(seqs, asi8s, data_config, evaluation)
                                         series_excl 划分薄封装（TODO F P2）：
                                         对齐守卫 + time_index 纯函数 + 量级日志
  load_sequences_with_time(data_config)   公开：加载 → (seqs, asi8s) 不划分
                                         （F.1 诊断等需要原始时间戳映射的场合）

【接口】
  1. DataConfig（src.config）：dataset_name / hf_repo / context_length (C) /
     prediction_length (H) / split_method / split_ratios / split_seed；
     split_method 合法值：series / series_excl（宽松，主用）/
     series_excl_strict（严格）/ temporal——未知值 fail-loud；
  2. series_excl* 必须传完整 UnitConfig（排除集消费 evaluation.num_rolls /
     distance 与 data 的 C/H——与 windows.iter_test_windows 同源的测试查询
     几何）；仅传 DataConfig 时 fail-loud；其余划分两种入参均可；
  3. 消费方：run_unit（train/test 传入检索管线；valid 供训练侧，实验不消费）。

【要点提示】
  - 依赖：datasets（HF 数据集）、scikit-learn（series 划分，镜像原仓库
    train_test_split 口径）；
  - series 划分：train 先按 train_ratio 拆出；剩余池再按
    test_ratio / (1 - train_ratio) 拆出 valid/test（比例归一到剩余池）；
    random_state = split_seed，同 config 重跑复现同一划分；
  - temporal 划分（序列内前中后，三段无重叠、并集恰为整条序列）：
    **不直接按比例切原比例**——先保证 train / valid / test 各有至少一个
    C+H 的最小配额（只用测试侧 C+H = context_length + prediction_length，
    不用 Cr/Hr；valid 比例为 0 时不分配最小配额），剩余长度再按比例分配；
    序列放不下最小配额 → fail-loud 聚合报错（列出 offenders 与换算公式）；
  - 边界用 round 而非 int 截断：0.7 的二进制浮点略小于精确值，截断会把
    整百边界系统性少切一个点（镜像原仓库的 round 口径）；
  - 本重构不构造 gluonts 记录（窗口枚举在 retrieval 自研实现），直接交付
    原始尺度数组；频率口径：加载期 pd.infer_freq 推断与 DataConfig.freq
    fail-loud 校验（决断 2026-11-26，镜像原仓库，见 _validate_freq）。

【依赖】
  TODO：数据校验滞后（NOTE 备忘录 §5.8）——split_method 取值合法性、
  split_ratios 取值范围（和为 1、非负）等统一补齐。
"""

import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from rag_tsfm.config import DataConfig, UnitConfig
from .time_index import normalize_freq   # freq 别名归一（to_offset 弃用警告消除）
from .time_index import (                 # TODO F P2：划分溯源时间层
    assert_aligned, split_by_series_excl, timestamps_to_asi8,
)

logger = logging.getLogger(__name__)

# 划分方式取值（DataConfig.split_method 的合法值）
SPLIT_METHOD_SERIES = "series"      # 按序列：整条序列为单位随机拆分
SPLIT_METHOD_TEMPORAL = "temporal"  # 按时间：每条序列内部前中后划分
# series_excl（TODO F，2026-12-04 决断）：列划分与 series 逐位一致，库侧
# （train+valid）按测试查询窗覆盖时间戳并集成员剔除——泄漏判定实验的
# 干预划分；语义/几何/并集口径见 time_index.split_by_series_excl。
SPLIT_METHOD_SERIES_EXCL = "series_excl"              # 宽松锚：future 段 [end−H, end)（主用）
SPLIT_METHOD_SERIES_EXCL_STRICT = "series_excl_strict"  # 严格锚：全窗 [end−H−C, end)
_SERIES_EXCL_METHODS = (SPLIT_METHOD_SERIES_EXCL, SPLIT_METHOD_SERIES_EXCL_STRICT)


def _validate_freq(hf_dataset, freq_config: str) -> None:
    """数据真实频率推断与 config 声明 fail-loud 比对（决断 2026-11-26）。

    镜像原仓库 to_gluonts_univariate 的 `pd.infer_freq(hf_dataset[0]
    ["timestamp"])` 口径——MASE seasonality 查表的 freq 输入必须是数据
    真实频率，而非脚本手设常量（实测案例：monash_weather 为日度数据，
    pd.infer_freq='D'，早前手设 "H"/"10min" 均被本守卫拦截）。比对用
    to_offset 对象等价（"H"≡"h" 这类 pandas 2.2 弃用别名视为一致；
    MonthEnd 与 Minute 等不同对象即拦截）。
    """
    inferred = pd.infer_freq(hf_dataset[0]["timestamp"])
    if inferred is None:
        raise ValueError(
            "无法从数据时间戳推断频率（pd.infer_freq 返回 None）——"
            "数据时间戳缺失或非等间隔")
    # 别名归一后比对（pandas 2.2 弃用 "H"/"M" 等旧名——to_offset 亦警告；
    # normalize_freq 语义不变：同一 offset 对象）
    if pd.tseries.frequencies.to_offset(normalize_freq(inferred)) != \
            pd.tseries.frequencies.to_offset(normalize_freq(freq_config)):
        raise ValueError(
            f"DataConfig.freq='{freq_config}' 与数据真实频率 '{inferred}' 不一致"
            f"（MASE seasonality 查表依赖该值）——请更正 config 的 freq 常量")


def load_data(config) -> Tuple[list, list, list]:
    """数据管线入口：加载 HF 数据集 → 展开序列数组 → 划分。

    入参 config = UnitConfig（实验侧，推荐）或 DataConfig（训练侧既有调用
    点零改动）——isinstance 分派（TODO F 决断 8 修订 2026-12-05：全仓 4 个
    调用点审计后定案）。series_excl* 划分**只接受 UnitConfig**：排除集
    消费 evaluation.num_rolls/distance 与 data 的 C/H（测试查询几何，与
    windows.iter_test_windows 同源），缺几何 fail-loud（先于 HF 加载）。

    返回 (train_seqs, valid_seqs, test_seqs)——均为"序列数组"：数组内每条
    元素是一条不重合的长序列（一维 ndarray，原始尺度）；series_excl* 下
    train/valid 为按保留区间切出的**碎片**列表（决断 6 碎片化语义：窗口
    不跨碎片，任何库窗天然不含被除数据）。实验测试闭环只消费 train/
    test；valid 段供训练侧（微调）使用。
    """
    import datasets

    unit_config, data_config = (
        (config, config.data) if isinstance(config, UnitConfig) else (None, config))
    method = data_config.split_method
    if method in _SERIES_EXCL_METHODS and unit_config is None:
        raise ValueError(
            f"split_method='{method}' 需要完整 UnitConfig（排除集依赖 "
            f"evaluation.num_rolls/distance 与 data 的 C/H）——仅传 DataConfig "
            f"不可用；series/temporal 划分两种入参均可")

    # autogluon/chronos_datasets_extra 的数据集因许可限制须在线生成
    trust_remote_code = data_config.hf_repo == "autogluon/chronos_datasets_extra"
    hf_dataset = datasets.load_dataset(
        data_config.hf_repo, data_config.dataset_name,
        split="train", trust_remote_code=trust_remote_code,
    )
    hf_dataset.set_format("numpy")

    # 频率口径校验（决断 2026-11-26）：镜像原仓库 pd.infer_freq(timestamp)
    # 的数据真实频率推断，与 DataConfig.freq（身份牌字段、MASE seasonality
    # 查表输入）fail-loud 比对；别名等价（to_offset 同一对象，如 "H"≡"h"）
    # 视为一致——monash_weather 真实频率为 10min，手设 "H" 在此被拦截。
    _validate_freq(hf_dataset, data_config.freq)

    need_time = method in _SERIES_EXCL_METHODS
    if need_time:
        seqs, asi8s = _extract_sequences(hf_dataset, with_timestamps=True)
    else:
        seqs = _extract_sequences(hf_dataset)
    logger.info(
        f"数据集加载完成: {data_config.hf_repo}/{data_config.dataset_name} "
        f"共 {len(seqs)} 条长序列 (split_method={method})"
    )

    if method == SPLIT_METHOD_TEMPORAL:
        return _split_by_temporal(seqs, data_config)
    if need_time:
        return _split_by_series_excl(seqs, asi8s, data_config,
                                     unit_config.evaluation)
    if method != SPLIT_METHOD_SERIES:
        raise ValueError(
            f"未知 split_method={method!r}（合法值：{SPLIT_METHOD_SERIES} / "
            f"{SPLIT_METHOD_SERIES_EXCL} / {SPLIT_METHOD_SERIES_EXCL_STRICT} / "
            f"{SPLIT_METHOD_TEMPORAL}）")
    return _split_by_series(seqs, data_config.split_ratios, data_config.split_seed)


def load_sequences_with_time(data_config: DataConfig):
    """诊断/训练侧公开入口：加载 HF 数据集 → (seqs, asi8s) **不划分**——
    asi8 与 seqs 同序（timestamps_to_asi8 单位归一）。F.1 命中重合诊断
    （scripts/experiment_scripts/run_hit_overlap_diagnostic.py）消费：
    诊断需要自行按 mode 复放划分并保留碎片 → 原始时间戳映射（provenance），
    load_data 的三段返回不携带该信息。频率校验与 load_data 同口径。
    """
    import datasets

    trust_remote_code = data_config.hf_repo == "autogluon/chronos_datasets_extra"
    hf_dataset = datasets.load_dataset(
        data_config.hf_repo, data_config.dataset_name,
        split="train", trust_remote_code=trust_remote_code,
    )
    hf_dataset.set_format("numpy")
    _validate_freq(hf_dataset, data_config.freq)
    return _extract_sequences(hf_dataset, with_timestamps=True)


def _extract_sequences(hf_dataset, with_timestamps: bool = False):
    """HF 数据集 → 序列数组：每个时间序列列展开为一条长序列。

    序列字段 = features 中的 Sequence 列（timestamp 除外），与原仓库
    to_gluonts_univariate 的字段识别口径一致；行数用
    info.splits["train"].num_examples × 序列列数校验（个别数据集可能缺
    splits 信息，届时按需放宽——镜像原仓库 assert 口径）。
    with_timestamps=True 时同序返回 (seqs, asi8s)——asi8 为真纳秒
    （timestamps_to_asi8 单位归一；同 entry 的各序列字段共享同一时间戳
    列，按 entry 转换一次），series_excl 划分消费（TODO F P2）。
    """
    import datasets

    series_fields = [
        col for col in hf_dataset.features
        if isinstance(hf_dataset.features[col], datasets.Sequence)
    ]
    series_fields.remove("timestamp")
    expected_length = hf_dataset.info.splits["train"].num_examples * len(series_fields)

    seqs, asi8s = [], []
    for entry in hf_dataset:
        asi8 = timestamps_to_asi8(entry["timestamp"]) if with_timestamps else None
        for field in series_fields:
            seqs.append(np.asarray(entry[field], dtype=np.float64))
            if with_timestamps:
                asi8s.append(asi8)
    assert len(seqs) == expected_length, (
        f"序列展开数量异常: {len(seqs)} != {expected_length}"
    )
    return (seqs, asi8s) if with_timestamps else seqs


def _split_by_series(seqs: List[np.ndarray], ratios: List[float], seed: int):
    """按序列划分：整条序列为单位随机拆分（镜像原仓库 train_test_split 口径）。"""
    train_ratio, _, test_ratio = ratios
    train_seqs, remaining = train_test_split(
        seqs, train_size=train_ratio, random_state=seed,
    )
    valid_seqs, test_seqs = train_test_split(
        remaining, test_size=test_ratio / (1 - train_ratio), random_state=seed,
    )
    return train_seqs, valid_seqs, test_seqs


def _split_by_series_excl(seqs, asi8s, data_config: DataConfig, evaluation):
    """series_excl 划分薄封装（TODO F P2）：配置解析 + 对齐守卫 + 纯函数
    （time_index.split_by_series_excl——划分语义单一来源）+ 量级日志 +
    残留重合自检（应恒 0；非 0 属内部错误 fail-loud）。

    排除几何 = data 的 C/H + evaluation.num_rolls/distance——与
    windows.iter_test_windows 消费的测试查询几何逐字同源（pipeline 数据域
    C/H 即 DataConfig），保证"排除的正是测试要预测的时段"。
    """
    assert_aligned(seqs, asi8s)   # asi8 数组直接作时间层（带 len）
    anchor = ("strict" if data_config.split_method == SPLIT_METHOD_SERIES_EXCL_STRICT
              else "loose")
    train_frags, valid_frags, test_seqs, stats = split_by_series_excl(
        seqs, asi8s, data_config.split_ratios, data_config.split_seed, anchor,
        data_config.context_length, data_config.prediction_length,
        evaluation.num_rolls, evaluation.distance)
    logger.info(
        f"series_excl[{anchor}] 划分完成: {data_config.dataset_name} | "
        f"覆盖并集 {stats['covered_stamps']} 点 | train {stats['train_cols']} 列 → "
        f"{stats['train_frags']} 碎片（剔 {stats['train_removed']} 点）| "
        f"valid 同切（剔 {stats['valid_removed']} 点）| test {stats['test_cols']} "
        f"列原样 | 非单调整列 {stats['train_excluded_cols'] + stats['valid_excluded_cols']}"
        f" | 残留重合 {stats['residual_overlap_points']}（应 0）")
    if stats["residual_overlap_points"] != 0:
        raise ValueError(
            "series_excl 自检失败：保留区间仍命中测试覆盖集（内部错误，"
            f"residual={stats['residual_overlap_points']}）")
    return train_frags, valid_frags, test_seqs


def _temporal_segment_bounds(
    n: int, ratios: List[float], min_seg: int,
) -> Optional[Tuple[int, int]]:
    """长度 n 的序列切前中后的两道边界 (a, b)：train [0, a) / valid [a, b) /
    test [b, n)——三段无重叠、并集恰为整条序列；返回 None 表示放不下
    最小配额（不可行，由上层聚合报错）。

    分配口径：先保证各段 ≥ C+H 最小配额（valid 比例为 0 时不分配），剩余
    长度（surplus）再按比例分配。钳位保证最小配额在比例取整噪声下仍成立：
    b 钳到 n - test_min（保 test 段），a 钳到 b - valid_min（保 valid 段）；
    n ≥ 总配额时三段最小值由构造保证成立。
    """
    r_train, r_valid, r_test = ratios
    train_min = min_seg
    valid_min = min_seg if r_valid > 0 else 0   # valid 比例为 0：不分配最小配额
    test_min = min_seg
    total_min = train_min + valid_min + test_min
    if n < total_min:
        return None

    surplus = n - total_min
    a = train_min + round(surplus * r_train)
    b = a + valid_min + round(surplus * r_valid)
    b = min(b, n - test_min)        # 保 test 段最小配额
    a = min(a, b - valid_min)       # 保 valid 段最小配额（train ≥ train_min
                                    #   由 n ≥ total_min 构造保证）
    return a, b


def _split_by_temporal(seqs: List[np.ndarray], data_config: DataConfig):
    """按时间划分：每条序列内部前中后切分，三段互不重叠 → 无跨段时间泄漏。

    可行性 fail-loud（聚合报错）：一条序列要能同时贡献三种角色，段长必须
    放下各自最小配额——放不下的序列一次性列出（镜像原仓库 offenders
    风格），而不是产生空段后让下游报出难懂的错。
    """
    ratios = data_config.split_ratios
    min_seg = data_config.context_length + data_config.prediction_length   # C+H
    r_train, r_valid, _ = ratios
    valid_min = min_seg if r_valid > 0 else 0
    total_min = min_seg + valid_min + min_seg

    bounds = []
    offenders = []
    for idx, seq in enumerate(seqs):
        ab = _temporal_segment_bounds(len(seq), ratios, min_seg)
        bounds.append(ab)
        if ab is None:
            offenders.append((idx, len(seq)))
    if offenders:
        head = "; ".join(f"序列{idx}(长{n})" for idx, n in offenders[:5])
        raise ValueError(
            f"temporal 划分不可行：数据集 {data_config.dataset_name} 共 "
            f"{len(offenders)}/{len(seqs)} 条序列放不下最小配额。示例：{head}"
            f"\n要求：train/valid/test 段各 ≥ C+H = {min_seg}"
            f"（valid 比例为 0 时不分配），即序列全长 ≥ {total_min}；"
            f"或调整 split_ratios / context_length / prediction_length，"
            f"或该数据集改用 split_method='{SPLIT_METHOD_SERIES}'"
        )

    train_seqs, valid_seqs, test_seqs = [], [], []
    for seq, ab in zip(seqs, bounds):
        a, b = ab
        train_seqs.append(seq[:a])
        valid_seqs.append(seq[a:b])
        test_seqs.append(seq[b:])
    if r_valid == 0:
        valid_seqs = []   # 无验证集：明确返回空列表，而非逐序列空段
    return train_seqs, valid_seqs, test_seqs
