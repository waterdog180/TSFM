# src/rag_tsfm/data/time_index.py
"""
time_index.py —— 划分溯源时间层（TODO F 决断 10；P1 共享部件）
================================================================

【定位】series_excl 划分（TODO F）与 F.1 诊断共用的"序列 ↔ 绝对时间"层：
  load_data 交付的序列数组是裸尺度数组（时间戳在 _extract_sequences 展开
  时被丢弃），本模块按**同一枚举顺序**重建每条序列的时间戳（asi8 =
  int64 纳秒）与规则性标记，供划分期排除集计算（P2）与诊断重放（F.1）
  消费。检索期（建库/检索/组装）不需要本模块——去泄漏在数据层一次完成
  （决断 1：全局切除，下游零侵入）。

【覆盖判据（与 scripts/code_tool/scan_split_feasibility.py P0 先行件逐字
一致——单一来源，任一侧改动须人工对照另一侧）】时间戳成员离散点语义：
  测试查询窗覆盖的时间戳集合（并集）× train 列时间戳 → 命中即剔除。
  无区间边界歧义；不规则 train 列不参与成员比对（整列出库——混合策略，
  决断 11：泄漏判定不允许运行时近似）。

【接口】
  timestamps_to_asi8(raw)                       原始 timestamp 列 → asi8
      （真纳秒；单位归一单一来源——data_loader / build_time_index 共用）；
  covered_stamps(asi8, C, H, num_rolls, anchor)  单条测试序列查询窗覆盖
      时间戳并集（anchor="loose" 仅 future 段 [end−H, end)——主用；
      "strict" 全窗 [end−H−C, end)）；
  exclusion_keep_ranges(asi8, covered)           成员剔除后的保留区间列表
      （半开索引对，P2 按此切碎片）；
  split_by_series_excl(...)                      series_excl 划分纯函数
      （P2 落地：列划分与 series 逐位一致 + 并集成员剔除 + 碎片化；
      data_loader 薄封装消费——划分语义单一来源）；
  is_monotonic_unique(asi8)                      时间戳严格递增（成员比对
      硬前提；非单调列整列出库）；
  is_regular_grid(ts, freq)                      理想网格逐点一致校验
      （比 data_loader 头部 infer_freq 校验更严：覆盖全序列）；
  SeriesTime / time_index_from_series            纯构造（单测与 P2 注入）；
  build_time_index(data_config)                  HF 路径（枚举顺序镜像
      data_loader._extract_sequences：逐 entry × 逐 series 字段）；
  assert_aligned(seqs, time_index)               对齐守卫（P2 划分期调用，
      数量与逐序列长度不一致 → fail-loud）。

【依赖】窗口几何 = retrieval.windows.test_window_positions（单一来源，
决断 9；data → retrieval.windows 为协议模块轻依赖——retrieval 包不
import data，无环）。HF 加载仅 build 路径内联 import datasets。
"""

import logging
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import pandas as pd

from rag_tsfm.retrieval import windows

logger = logging.getLogger(__name__)


# freq 别名归一表：pandas 2.2 起弃用旧名 offset 别名（"H"/"T"/"M"/"Q" 等
# 大写旧名），date_range / to_offset 调用须用新名（"h"/"min"/"ME"/"QE"…）
# ——语义不变（同一 offset 对象），仅消除 FutureWarning。主线 DataConfig.freq
# 声明串沿用旧名（论文口径可读性），调用侧统一经 normalize_freq 归一。
_FREQ_ALIAS_MAP = {
    "H": "h", "T": "min", "S": "s", "L": "ms", "U": "us", "N": "ns",
    "M": "ME", "Q": "QE", "Y": "YE", "A": "YE",
    "BM": "BME", "BQ": "BQE", "BA": "BYE", "BY": "BYE",
}


def timestamps_to_asi8(raw) -> np.ndarray:
    """原始 timestamp 列 → asi8（int64 **纳秒**一维数组；单位归一单一来源）。

    【单位陷阱（2026-12-05 真机探针定位）】HF/Arrow parquet 时间戳常为
    datetime64[ms]——`DatetimeIndex.asi8` 返回**索引自身单位**的整数（毫秒！）
    非纳秒；不归一则下游成员比对/探针全部错位（"monash 全系 100% 不规则"
    假象的根因）。data_loader._extract_sequences 与 build_time_index 共用
    本函数；scripts/code_tool/scan_split_feasibility.py 的 load 路径为
    镜像（任一侧改动须人工对照）。"""
    ts = pd.DatetimeIndex(pd.to_datetime(np.asarray(raw))).as_unit("ns")
    return ts.asi8


def is_monotonic_unique(asi8: np.ndarray) -> bool:
    """时间戳严格递增（含唯一性）——成员比对语义的硬前提：非单调/重复列
    无法安全参与 → 整列出库（TODO F 决断 11 修订，2026-12-05）。
    镜像 scripts/code_tool/scan_split_feasibility.py 同名函数。"""
    if len(asi8) < 2:
        return True             # 单点序列视为（平凡）单调——配额判据另行拦截
    return bool(np.all(np.diff(asi8) > 0))


def normalize_freq(freq: str) -> str:
    """freq 别名归一（见 _FREQ_ALIAS_MAP；data_loader._validate_freq 与
    scripts/code_tool/scan_split_feasibility.py 的同名函数为镜像——
    任一侧改动须人工对照其余两侧）。"""
    return _FREQ_ALIAS_MAP.get(freq, freq)


def is_regular_grid(ts, freq: str) -> bool:
    """序列时间戳与声明 freq 理想网格逐点一致（pd.date_range 重生成比对）
    ——与 data_loader._validate_freq 的头部 infer_freq 校验同一约定（主线
    数据集均已通过该校验），但覆盖全序列（更严：头规则尾不规则在此拦截）。
    ts = DatetimeIndex。"""
    if len(ts) < 2:
        return False
    # 单位归一（与 scan_split_feasibility.is_regular_grid 同源修复，
    # 2026-12-05：Arrow/parquet 毫秒时间戳的 asi8 是毫秒非纳秒）
    ts = ts.as_unit("ns")
    try:
        expected = pd.date_range(start=ts[0], end=ts[-1],
                                 freq=normalize_freq(freq), tz=ts.tz)
    except ValueError:          # freq 无法解析等 → 判不规则（fail-safe）
        return False
    return len(expected) == len(ts) and np.array_equal(ts.asi8, expected.asi8)


@dataclass
class SeriesTime:
    """单条序列的时间层：asi8 = 时间戳 int64 **纳秒**一维数组（契约——
    构造方必须保证单位归一，Arrow/parquet 毫秒时间戳的 asi8 是毫秒，
    见 build_time_index 的 as_unit 处理）；freq = 声明频率（DataConfig.freq
    口径）；is_regular = 理想网格逐点一致。"""
    asi8: np.ndarray
    freq: str
    is_regular: bool

    def __len__(self) -> int:
        return len(self.asi8)


def covered_stamps(asi8: np.ndarray, context_length: int, prediction_length: int,
                   num_rolls: int = 1, anchor: str = "loose",
                   distance: int | None = None) -> np.ndarray:
    """单条测试序列的查询窗覆盖时间戳并集（覆盖判据见模块头注）。

    窗口几何经 windows.test_window_positions（单一来源）：roll r 的
    end = n − r·distance（distance 缺省 = H）；
      anchor="loose"  → 覆盖 [end−H, end)（future 段，主用）；
      anchor="strict" → 覆盖 [end−H−C, end)（全窗）。
    放不下整窗的 roll 不产出；序列短于 C+H → 空数组。返回**逐 roll
    拼接的原始序列**（未排序去重——消费方按需 unique，与 P0 扫描件
    query_covered_stamps 同口径）。
    """
    if anchor not in ("loose", "strict"):
        raise ValueError(f"anchor 应为 'loose'/'strict'，实际 {anchor!r}")
    n = len(asi8)
    parts = []
    for _, end in windows.test_window_positions(
            n, context_length, prediction_length, num_rolls, distance):
        start = end - prediction_length if anchor == "loose" \
            else end - prediction_length - context_length
        parts.append(asi8[start:end])
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def exclusion_keep_ranges(asi8: np.ndarray,
                          covered: np.ndarray) -> List[tuple]:
    """train 列按时间戳成员剔除后的**保留**区间（半开索引对列表）。

    keep[i] = asi8[i] ∉ covered；连续 True 段 → (start, end)。
    全被覆盖 → 空列表（该列整列出库，P2 自行处理）；无覆盖 → [(0, n)]。
    """
    covered = np.unique(covered)
    keep = ~np.isin(asi8, covered)
    ranges: List[tuple] = []
    start = None
    for i, k in enumerate(keep):
        if k and start is None:
            start = i
        elif not k and start is not None:
            ranges.append((start, i))
            start = None
    if start is not None:
        ranges.append((start, len(keep)))
    return ranges


def time_index_from_series(asi8_list: Sequence, freq: str) -> List[SeriesTime]:
    """纯构造（单测 / P2 注入路径）：asi8 列表 → SeriesTime 列表，
    规则性按 freq 理想网格校验。"""
    out = []
    for asi8 in asi8_list:
        asi8 = np.asarray(asi8, dtype=np.int64)
        ts = pd.DatetimeIndex(asi8)          # asi8 契约 = 真纳秒（构造方保证）
        out.append(SeriesTime(asi8=asi8, freq=freq,
                              is_regular=is_regular_grid(ts, freq)))
    return out


def build_time_index(data_config) -> List[SeriesTime]:
    """HF 路径：按 data_loader._extract_sequences 的**同一枚举顺序**重建
    每条序列的时间层（逐 entry × 逐 series 字段，timestamp 除外；同 entry
    的各序列字段共享同一时间戳列——规则性按 entry 计算一次）。

    仅消费 DataConfig 的 hf_repo / dataset_name / freq 三字段（与
    chronos_adapt 的 DataConfig 消费口径一致）。离线环境由调用方
    setdefault（脚本入口职责）。
    """
    import datasets

    trust_remote_code = data_config.hf_repo == "autogluon/chronos_datasets_extra"
    hf_dataset = datasets.load_dataset(
        data_config.hf_repo, data_config.dataset_name,
        split="train", trust_remote_code=trust_remote_code,
    )
    hf_dataset.set_format("numpy")
    series_fields = [
        col for col in hf_dataset.features
        if isinstance(hf_dataset.features[col], datasets.Sequence)
        and col != "timestamp"
    ]
    out: List[SeriesTime] = []
    for entry in hf_dataset:
        asi8 = timestamps_to_asi8(entry["timestamp"])   # 单位归一单一来源
        regular = is_regular_grid(pd.DatetimeIndex(asi8), data_config.freq)
        for _field in series_fields:
            out.append(SeriesTime(asi8=asi8, freq=data_config.freq,
                                  is_regular=regular))
    logger.info(f"时间层重建完成: {data_config.dataset_name} 共 {len(out)} 条"
                f"（不规则 {sum(1 for s in out if not s.is_regular)} 条）")
    return out


def series_split_indices(n: int, ratios, seed: int):
    """series 划分索引复放（与 data_loader._split_by_series 的**列表**划分同
    排列——同 n 同 seed 的 train_test_split 与入参形态无关；F.1 诊断的
    mode1 侧消费）。返回 (train_idx, valid_idx, test_idx)。
    镜像 scripts/code_tool/scan_split_feasibility.py 同名函数。"""
    from sklearn.model_selection import train_test_split
    idx = np.arange(n)
    train_idx, remaining = train_test_split(
        idx, train_size=ratios[0], random_state=seed)
    valid_idx, test_idx = train_test_split(
        remaining, test_size=ratios[2] / (1 - ratios[0]), random_state=seed)
    return train_idx, valid_idx, test_idx


def split_by_series_excl(seqs: Sequence, asi8s: Sequence, ratios, seed: int,
                         anchor: str, context_length: int, prediction_length: int,
                         num_rolls: int = 1, distance: int | None = None):
    """series_excl 划分纯函数（TODO F 决断 1-7/11；P2 落地，划分语义单一
    来源——data_loader._split_by_series_excl 薄封装消费）。

    列划分与 _split_by_series **逐位一致**：同 n 同 seed 的 train_test_split
    排列（与传入列表还是索引数组无关）→ series_excl* 的 train/valid/test
    成员与 series 划分完全相同，仅库内容不同（决断：series 臂 vs excl 臂
    测试集逐位相同，比较才干净）。
    库侧（train + valid 列，决断 7 valid 同切）按测试查询窗覆盖时间戳并集
    （covered_stamps，anchor 选锚：loose=future 段主用 / strict=全窗）做
    成员剔除 → exclusion_keep_ranges 逐保留区间切碎片（决断 6：窗口不跨
    碎片 = 任何库窗天然不含被除数据）；非单调列整列出库（决断 11 修订）；
    test 列原样交付（只消费查询窗，决断 7）。
    返回 (train_frags, valid_frags, test_seqs, stats)。stats 含并集点数 /
    各角色列数、碎片数、剔除点数 / residual_overlap_points（构造自检：
    保留区间内仍命中覆盖集的点数——恒 0，TODO F"重放零重合自检"的划分侧
    落实）/ train_provenance 与 valid_provenance（碎片 → (原始序列下标,
    起止) 列表，与碎片顺序对齐——F.1 诊断把命中引用映射回绝对时间的
    唯一依据）。
    """
    if anchor not in ("loose", "strict"):
        raise ValueError(f"anchor 应为 'loose'/'strict'，实际 {anchor!r}")
    n = len(seqs)
    train_idx, valid_idx, test_idx = series_split_indices(n, ratios, seed)

    parts = [covered_stamps(asi8s[i], context_length, prediction_length,
                            num_rolls, anchor, distance)
             for i in test_idx if len(seqs[i]) >= context_length + prediction_length]
    covered = (np.unique(np.concatenate(parts)) if parts
               else np.empty(0, dtype=np.int64))

    def _cut(role_idx):
        frags, prov, removed, residual, excluded = [], [], 0, 0, 0
        for i in role_idx:
            seq, asi8 = seqs[i], asi8s[i]
            if not is_monotonic_unique(asi8):
                excluded += 1                   # 非单调列整列出库
                removed += len(seq)
                continue
            ranges = exclusion_keep_ranges(asi8, covered)
            removed += len(seq) - sum(b - a for a, b in ranges)
            for a, b in ranges:
                residual += int(np.isin(asi8[a:b], covered).sum())
                frags.append(seq[a:b])
                prov.append((int(i), int(a), int(b)))
        return frags, prov, removed, residual, excluded

    train_frags, tr_prov, tr_removed, tr_res, tr_exc = _cut(train_idx)
    valid_frags, va_prov, va_removed, va_res, va_exc = _cut(valid_idx)
    test_seqs = [seqs[i] for i in test_idx]
    stats = {
        "anchor": anchor,
        "covered_stamps": int(len(covered)),
        "train_cols": int(len(train_idx)), "train_frags": len(train_frags),
        "train_removed": int(tr_removed), "train_excluded_cols": int(tr_exc),
        "valid_cols": int(len(valid_idx)), "valid_frags": len(valid_frags),
        "valid_removed": int(va_removed), "valid_excluded_cols": int(va_exc),
        "test_cols": int(len(test_idx)),
        "residual_overlap_points": int(tr_res + va_res),
        "train_provenance": tr_prov,          # [(原始下标, a, b)] 与 train_frags 对齐
        "valid_provenance": va_prov,
        "train_idx": [int(i) for i in train_idx],
        "valid_idx": [int(i) for i in valid_idx],
        "test_idx": [int(i) for i in test_idx],
    }
    return train_frags, valid_frags, test_seqs, stats


def assert_aligned(seqs: Sequence, time_index: Sequence) -> None:
    """对齐守卫（P2 划分期调用）：load_data 输出与时间层的序列数量、
    逐序列长度必须一致——枚举顺序漂移在此 fail-loud（防"时间戳错位
    接到别的序列上"这类静默错误）。
    time_index 元素 = SeriesTime 或**带 len 的 asi8 数组**均可（data_loader
    封装直接传 _extract_sequences 同序返回的 asi8 列表）。dict 入参拦截：
    len(dict) = 键数，会把对齐检查变成无声的错误比较（2026-12-05 真机
    冒烟暴露的封装 bug——在此 fail-loud 防复发）。
    """
    if time_index and isinstance(time_index[0], dict):
        raise TypeError(
            "assert_aligned 的时间层元素应为 SeriesTime 或 asi8 数组——"
            "收到 dict（len(dict)=键数，对齐检查失真）")
    if len(seqs) != len(time_index):
        raise ValueError(
            f"时间层对齐失败：序列数 {len(seqs)} != 时间层 {len(time_index)}"
            f"（枚举顺序漂移？）")
    offenders = [(i, len(seqs[i]), len(time_index[i]))
                 for i in range(len(seqs)) if len(seqs[i]) != len(time_index[i])]
    if offenders:
        head = "; ".join(f"#{i}: seq={a} vs ts={b}" for i, a, b in offenders[:5])
        raise ValueError(f"时间层对齐失败：逐序列长度不一致（{len(offenders)}"
                         f" 条）——{head}")
