# scripts/code_tool/scan_split_feasibility.py
"""
scan_split_feasibility.py —— 数据划分良好性三合一扫描（TODO F P0，零 GPU）
============================================================================

【定位（TODO F 节 P0；用户决断 2026-12-04/05）】数据划分协议修正实验线的
第一步：对主线全部数据集（B1 6 集 + B2 5 集，各自 C/H 网格）产出准入报告。
三条硬判据：
  1. **temporal 配额可行性**：每条序列长 ≥ 3×(C+H)（镜像 data_loader
     _split_by_temporal 的 fail-loud 语义：任一序列放不下 → 该格不可用）；
  2. **时间戳可用性（2026-12-05 修订，待用户确认）**——双层报告：
     · 硬判据 = **单调唯一**（strictly increasing、无重复）：成员比对语义
       （见下）只要求每点时间戳有效且有序；非单调/重复列无法安全参与
       → 整列出库（占比上限 1%）；
     · 报告项 = **网格规则性**（与声明 freq 理想网格逐点一致）：首版扫描
       实测 monash 全系 100% "不规则"（内部缺口/DST 重复/混合节奏等），
       但这些数据集均通过 data_loader 头部 infer_freq 校验且支撑了主线
       实验——网格口径过严，不作为准入门（仅诊断报告 + 探针定位成因）；
  3. **覆盖时段对齐（2026-12-05 用户决断：良好数据集 = 时间戳均匀 +
     序列覆盖时段相同）**：全部序列同一起点、同一终点时间戳（唯一数均为
     1）——对齐库下测试查询窗 future 段在绝对时间上重合为**单段**，并集
     极小、切除自动干净；变长库（起止散布）不满足"良好"定义，不入准。
  **切除损失率降为描述性报告**（取消 5% 准入判断——用户决断）：num_rolls
  固定 1（原研究代码仓库恒 num_rolls=1，用户确认；多 rolls 口径仅保留
  CLI 能力不再作准入），宽松/严格锚并报。

【判据阈值（预登记；CLI 可覆盖；P0 固化后回写 TODO F）】
  配额倍数 3.0（temporal）/ 网格不规则占比（全体）= 0 / 覆盖时段对齐。
  准入 = 三者同时满足的格；损失率仅报告。

【覆盖判据（与 P1 time_index / P2 切除实现共享的语义，单一来源）】
  时间戳成员离散点语义：测试查询窗覆盖的时间戳集合（并集）× train 列
  时间戳 → 命中即剔除。无区间边界歧义；**缺口/DST 重复等"网格不规则"
  不影响正确性**（缺失时刻无点可剔、重复列按非单调整列处理）——这是
  判据 2 修订为"单调唯一"硬判据的正确性依据（无近似：成员比对逐点精确）。

【探针（--probe N，缺省 3）】对网格不规则列输出成因诊断：单调性/重复数/
  头部 infer_freq（loader 自己的口径，对照用）/理想网格长度 vs 实际/首个
  不匹配位置（实际 vs 期望）/相邻差分分布 Top3——一次重跑定位"为什么 100%"。

【纪律】自含脚本（code_tool 惯例）：不 import rag_tsfm——序列枚举顺序 /
series 划分复放 / 窗口几何三处镜像 data_loader 与 windows.iter_test_windows，
锚定注释逐处标明，改动须人工对照源模块；离线环境 setdefault（2026-12-04
性能教训先例 = run_chronos_finetune.py）。

【运行】
  python scripts/code_tool/scan_split_feasibility.py --self-test    # 合成数据自检
  python scripts/code_tool/scan_split_feasibility.py                 # 全数据集扫描
  # 可选：--datasets ETTh,monash_weather  --rolls 1,5  --probe 3  --out <json>
【产物】picture/split_feasibility/scan_report.json + 控制台准入表 + 探针诊断。
"""

import argparse
import json
import logging
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")        # 离线直用本地缓存（先例：
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")   # run_chronos_finetune.py）

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("scan_split_feasibility")

REPO_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# 数据集规格与网格（镜像 scripts/test_scripts/run_baseline_comparison.py
# B1_DATASETS/B2_DATASETS/B1网格/B2网格——scripts 独立纪律：内联复制，
# 改动须人工对照该表）
# ---------------------------------------------------------------------------
B1_DATASETS = {
    "ETTh":                {"hf_repo": "autogluon/chronos_datasets_extra", "freq": "H"},
    "monash_weather":      {"hf_repo": "autogluon/chronos_datasets", "freq": "D"},
    "monash_traffic":      {"hf_repo": "autogluon/chronos_datasets", "freq": "H"},
    "monash_fred_md":      {"hf_repo": "autogluon/chronos_datasets", "freq": "M"},
    "monash_covid_deaths": {"hf_repo": "autogluon/chronos_datasets", "freq": "D"},
    "nn5":                 {"hf_repo": "autogluon/chronos_datasets", "freq": "D"},
}
B1_C_GRID = [50, 75, 100, 150]
B1_H_GRID = [10, 15, 20]

B2_DATASETS = {
    "monash_tourism_monthly":    {"hf_repo": "autogluon/chronos_datasets", "freq": "M"},
    "monash_tourism_quarterly":  {"hf_repo": "autogluon/chronos_datasets", "freq": "Q"},
    "monash_m1_monthly":         {"hf_repo": "autogluon/chronos_datasets", "freq": "M"},
    "uber_tlc_daily":            {"hf_repo": "autogluon/chronos_datasets", "freq": "D"},
    "monash_cif_2016":           {"hf_repo": "autogluon/chronos_datasets", "freq": "M"},
}
B2_C_GRID = [10, 15, 18, 21]
B2_H_GRID = [3, 4, 5]

SPLIT_RATIOS = [0.7, 0.1, 0.2]        # 镜像主线口径
SPLIT_SEED = 42

DEFAULT_THRESHOLDS = {
    "quota_mult": 3.0,      # temporal：序列长 ≥ quota_mult × (C+H)
    # 网格不规则（全体）= 0 与覆盖时段对齐为硬门（用户决断 2026-12-05）；
    # 切除损失率取消准入判断（描述性报告）。
}

DEFAULT_OUT = REPO_ROOT / "picture" / "split_feasibility" / "scan_report.json"


# ---------------------------------------------------------------------------
# 纯函数（自检直接消费；P1/P2 实现须与此逐字一致——锚定注释标明镜像源）
# ---------------------------------------------------------------------------
def series_split_indices(n, ratios, seed):
    """series 划分索引复放——镜像 data_loader._split_by_series：先按
    train_ratio 切出 train，剩余池再按 test_ratio/(1-train_ratio) 切
    valid/test；random_state=seed（同 n 同 seed → 同排列，与传入的是数组
    还是序列列表无关）。返回 (train_idx, valid_idx, test_idx)。"""
    from sklearn.model_selection import train_test_split
    idx = np.arange(n)
    train_idx, remaining = train_test_split(
        idx, train_size=ratios[0], random_state=seed)
    valid_idx, test_idx = train_test_split(
        remaining, test_size=ratios[2] / (1 - ratios[0]), random_state=seed)
    return train_idx, valid_idx, test_idx


def _freq_alias(freq):
    """freq 别名归一（pandas 2.2 弃用 "H"/"M"/"Q"/"T" 等旧名——主线声明串
    沿用旧名，date_range 调用前归一到新名消除 FutureWarning，语义不变）。
    镜像 src/rag_tsfm/data/time_index.py:normalize_freq——任一侧改动须
    人工对照其余两侧。"""
    return {"H": "h", "T": "min", "S": "s", "L": "ms", "U": "us", "N": "ns",
            "M": "ME", "Q": "QE", "Y": "YE", "A": "YE",
            "BM": "BME", "BQ": "BQE", "BA": "BYE", "BY": "BYE"}.get(freq, freq)


def is_regular_grid(ts, freq):
    """序列时间戳与声明 freq 理想网格逐点一致（pd.date_range 重生成比对）
    ——与 data_loader._validate_freq 的头部 infer_freq 校验同一约定（主线
    数据集均已通过该校验），但覆盖全序列（更严）。ts = DatetimeIndex。
    2026-12-05 起为**报告项**（非准入硬判据）：成员比对语义不依赖网格
    规则性（见模块头注'覆盖判据'）。
    【单位陷阱（2026-12-05 真机探针定位）】HF/Arrow 时间戳常为
    datetime64[ms]——`DatetimeIndex.asi8` 返回**索引自身单位**的整数
    （毫秒！），非纳秒。比对前统一 as_unit("ns")，否则毫秒 asi8 对
    纳秒 asi8 永不相等（"monash 全系 100% 不规则"假象的根因）。"""
    if len(ts) < 2:
        return False
    ts = ts.as_unit("ns")
    try:
        expected = pd.date_range(start=ts[0], end=ts[-1],
                                 freq=_freq_alias(freq), tz=ts.tz)
    except ValueError:          # freq 无法解析等 → 判不规则（fail-safe）
        return False
    return len(expected) == len(ts) and np.array_equal(ts.asi8, expected.asi8)


def is_monotonic_unique(asi8):
    """时间戳严格递增（含唯一性）——成员比对语义的硬前提（判据 2 修订，
    2026-12-05：非单调/重复列无法安全参与 → 整列出库）。"""
    if len(asi8) < 2:
        return True             # 单点序列视为（平凡）单调——配额判据另行拦截
    return bool(np.all(np.diff(asi8) > 0))


def query_covered_stamps(asi8, c, h, num_rolls, anchor, distance=None):
    """单条测试序列的查询窗覆盖时间戳并集——镜像 windows.iter_test_windows
    几何：roll r 的 end = n − r·distance（distance 缺省 = H），future =
    [end−H, end)，context = [end−H−C, end−H)；放不下整窗即止。
    anchor="loose" 仅 future 段；"strict" 全窗（context+future）。
    返回覆盖点 asi8 一维数组（逐 roll 拼接未排序，消费方按需 unique；可空）。"""
    if distance is None:
        distance = h
    n = len(asi8)
    parts = []
    for roll in range(num_rolls):
        end = n - roll * distance
        if end - h - c < 0:
            break
        start = end - h if anchor == "loose" else end - h - c
        parts.append(asi8[start:end])
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def exclusion_loss(train_cols, covered_stamps):
    """train 列按时间戳成员剔除的损失统计（政策修订版 2026-12-05）。
    train_cols = [(asi8, keep)]：keep=True（单调唯一）列参与成员比对，
    removed = isin(asi8, covered)（逐点精确，缺口不影响正确性）；
    keep=False（非单调/重复）列整列出库（保守：无法安全比对）。
    返回 dict：点数 / 剔除数 / 两个损失分量与总损失率。"""
    covered = np.unique(covered_stamps)
    total = removed_excl = removed_whole = n_excluded = 0
    for asi8, keep in train_cols:
        total += len(asi8)
        if keep:
            removed_excl += int(np.isin(asi8, covered).sum())
        else:
            removed_whole += len(asi8)
            n_excluded += 1
    return {
        "train_cols": len(train_cols),
        "train_points": int(total),
        "excluded_cols": int(n_excluded),
        "removed_excl": int(removed_excl),
        "removed_excluded_whole": int(removed_whole),
        "loss_excl": removed_excl / total if total else 0.0,
        "loss_excluded": removed_whole / total if total else 0.0,
        "loss_total": (removed_excl + removed_whole) / total if total else 0.0,
    }


def probe_series(asi8, freq):
    """网格不规则列的成因诊断探针（判据 2 修订的证据链）：单调性/重复数/
    头部 infer_freq（loader 口径对照）/理想网格长度 vs 实际/首个不匹配位置/
    相邻差分分布 Top3。纯诊断，不影响准入判定。"""
    ts = pd.DatetimeIndex(asi8)
    out = {
        "len": int(len(ts)),
        "monotonic_increasing": bool(ts.is_monotonic_increasing),
        "n_duplicates": int(len(ts) - len(np.unique(asi8))),
        "first3": [str(x) for x in ts[:3]],
        "last3": [str(x) for x in ts[-3:]],
    }
    try:
        out["head_infer_freq"] = pd.infer_freq(ts)
    except Exception as e:                      # <3 点等 → 记录不中断
        out["head_infer_freq"] = f"ERR:{type(e).__name__}"
    diffs = np.diff(asi8)
    if diffs.size:
        vals, counts = np.unique(diffs, return_counts=True)
        order = np.argsort(-counts)[:3]
        out["diff_top"] = {str(pd.Timedelta(int(v))): int(c)
                           for v, c in zip(vals[order], counts[order])}
    try:
        expected = pd.date_range(start=ts[0], end=ts[-1],
                                 freq=_freq_alias(freq), tz=ts.tz)
        out["expected_len"] = int(len(expected))
        m = min(len(expected), len(ts))
        if m:
            neq = expected.asi8[:m] != asi8[:m]
            out["n_mismatch"] = int(neq.sum())
            if neq.any():
                i = int(np.argmax(neq))
                out["first_mismatch"] = {"idx": i, "actual": str(ts[i]),
                                         "expected": str(expected[i])}
    except Exception as e:
        out["expected_len"] = f"ERR:{type(e).__name__}"
    return out


def analyze_dataset(lengths, asi8s, regulars, c_grid, h_grid, rolls_grid,
                    ratios, seed, thresholds, freq, probe_n=0):
    """纯计算：三判据 + 准入判定 → 报告 dict（不触 HF）。
    lengths/asi8s/regulars = 逐序列并列数组（镜像 _extract_sequences 枚举
    顺序：逐 entry × 逐 series 字段）；regulars = 网格规则性（报告项），
    单调唯一在内部现算（硬判据）；freq = 声明频率（探针用）。"""
    lengths = np.asarray(lengths)
    regulars = np.asarray(regulars, dtype=bool)
    monos = np.array([is_monotonic_unique(a) for a in asi8s], dtype=bool)
    n_series = len(lengths)
    train_idx, valid_idx, test_idx = series_split_indices(n_series, ratios, seed)

    # 判据 1：temporal 配额（镜像 _split_by_temporal：任一序列放不下 → 整格不可用）
    temporal = {}
    for c in c_grid:
        for h in h_grid:
            need = int(thresholds["quota_mult"] * (c + h))
            fails = np.where(lengths < need)[0]
            temporal[f"C{c}H{h}"] = {
                "need": need, "n_fail": int(len(fails)),
                "min_len": int(lengths.min()) if n_series else 0,
                "offenders": [int(i) for i in fails[:5]],
            }

    # 判据 2：时间戳均匀（全体网格不规则占比 = 0 为硬门）+ 单调性并报
    nonmono_train = float(1 - monos[train_idx].mean()) if len(train_idx) else 0.0
    grid_irr_train = float(1 - regulars[train_idx].mean()) if len(train_idx) else 0.0
    grid_irr_all = float(1 - regulars.mean()) if n_series else 0.0

    # 判据 3：覆盖时段对齐——全部序列同起点、同终点（用户决断 2026-12-05：
    # 良好数据集 = 序列覆盖时段相同 → 测试 future 并集收敛为单段）
    starts = {int(a[0]) for a in asi8s if len(a)}
    ends = {int(a[-1]) for a in asi8s if len(a)}
    aligned = len(starts) == 1 and len(ends) == 1

    # 判据 3：切除损失（cell × rolls × 锚）——keep = 单调唯一列
    train_cols = [(asi8s[i], monos[i]) for i in train_idx]
    exclusion = {}
    for c in c_grid:
        for h in h_grid:
            for nr in rolls_grid:
                for anchor in ("loose", "strict"):
                    parts = [query_covered_stamps(asi8s[i], c, h, nr, anchor)
                             for i in test_idx if lengths[i] >= c + h]
                    covered = (np.concatenate(parts) if parts
                               else np.empty(0, dtype=np.int64))
                    exclusion[f"C{c}H{h}_r{nr}_{anchor}"] = exclusion_loss(
                        train_cols, covered)

    # 探针：网格不规则 train 列的成因诊断（最多 probe_n 条）
    probe = []
    if probe_n > 0:
        cand = [int(i) for i in train_idx if not regulars[i]][:probe_n]
        if not cand:                             # 无网格不规则 → 探非单调列
            cand = [int(i) for i in train_idx if not monos[i]][:probe_n]
        for i in cand:
            rec = probe_series(asi8s[i], freq)
            rec["series_pos"] = i
            probe.append(rec)

    # 准入判定（用户决断 2026-12-05）：temporal 配额（逐格）+ 时间戳均匀
    # （全体网格不规则 = 0）+ 覆盖时段对齐；损失率不参与（描述性）。
    uniform_ok = (grid_irr_all == 0.0) and (float(1 - monos.mean()) if n_series else 0.0) == 0.0
    cells_all = []
    for cell in temporal:
        if temporal[cell]["n_fail"] == 0 and uniform_ok and aligned:
            cells_all.append(cell)

    return {
        "n_series": int(n_series),
        "len_min": int(lengths.min()) if n_series else 0,
        "len_median": float(np.median(lengths)) if n_series else 0.0,
        "len_max": int(lengths.max()) if n_series else 0,
        "split": {"train": int(len(train_idx)), "valid": int(len(valid_idx)),
                  "test": int(len(test_idx))},
        "temporal": temporal,
        "regularity": {
            "grid_irregular_ratio_train": grid_irr_train,
            "grid_irregular_ratio_all": grid_irr_all,
            "n_grid_irregular_train": int((~regulars[train_idx]).sum()),
            "nonmono_ratio_train": nonmono_train,
            "n_nonmono_train": int((~monos[train_idx]).sum()),
            "uniform_ok": bool(uniform_ok),          # 时间戳均匀（硬门）
        },
        "alignment": {                               # 覆盖时段对齐（硬门）
            "n_unique_starts": len(starts), "n_unique_ends": len(ends),
            "aligned": bool(aligned),
        },
        "exclusion": exclusion,                      # 描述性报告（不作准入）
        "probe": probe,
        "verdict": {
            "temporal_ok_cells": [k for k, v in temporal.items()
                                  if v["n_fail"] == 0],
            "cells_all_criteria": cells_all,
        },
    }


# ---------------------------------------------------------------------------
# HF 加载（真机路径；自检不走此函数）
# ---------------------------------------------------------------------------
def load_series(name, spec):
    """HF 数据集 → (lengths, asi8s, regulars)——镜像 data_loader._extract_sequences
    的序列枚举顺序（逐 entry × 逐 series 字段，timestamp 除外）；规则性按
    entry 计算（同 entry 的各序列字段共享同一时间戳列）。"""
    import datasets
    trust = spec["hf_repo"] == "autogluon/chronos_datasets_extra"
    ds = datasets.load_dataset(spec["hf_repo"], name, split="train",
                               trust_remote_code=trust)
    ds.set_format("numpy")
    series_fields = [col for col in ds.features
                     if isinstance(ds.features[col], datasets.Sequence)
                     and col != "timestamp"]
    lengths, asi8s, regulars = [], [], []
    for entry in ds:
        # 单位归一（毫秒精度 parquet 时间戳 → ns；asi8 才是真纳秒，
        # 探针显示/网格比对/后续 P2 切除全部依赖这一点）
        ts = pd.DatetimeIndex(
            pd.to_datetime(np.asarray(entry["timestamp"]))).as_unit("ns")
        asi8, regular = ts.asi8, is_regular_grid(ts, spec["freq"])
        for field in series_fields:
            arr = np.asarray(entry[field], dtype=np.float64)
            lengths.append(len(arr))
            asi8s.append(asi8)
            regulars.append(regular)
    logger.info(f"{name}: {len(lengths)} 条序列（{len(series_fields)} 字段 × "
                f"{ds.num_rows} 行）")
    return lengths, asi8s, regulars


# ---------------------------------------------------------------------------
# 自检（合成数据；与 analyze_dataset 共用同一套纯函数）
# ---------------------------------------------------------------------------
def _mk_col(start, n, freq="D"):
    ts = pd.date_range(start, periods=n, freq=_freq_alias(freq))
    return ts.asi8


def self_test():
    """合成夹具验证三判据算术 + 划分复放一致性（零 HF）。"""
    from sklearn.model_selection import train_test_split
    ratios, seed = SPLIT_RATIOS, SPLIT_SEED

    # T0：划分复放与直接调用一致（镜像 _split_by_series 的列表入参形态）
    n = 10
    tr, va, te = series_split_indices(n, ratios, seed)
    lst = list(range(n))
    tr_l, rem = train_test_split(lst, train_size=ratios[0], random_state=seed)
    va_l, te_l = train_test_split(rem, test_size=ratios[2] / (1 - ratios[0]),
                                  random_state=seed)
    assert set(tr) == set(tr_l) and set(va) == set(va_l) and set(te) == set(te_l)

    # T1：规则性/单调性判定（规则网格 / 缺一点 / 月频 / 单点 / 重复点）
    assert is_regular_grid(pd.DatetimeIndex(_mk_col("2020-01-01", 100)), "D")
    assert not is_regular_grid(pd.DatetimeIndex(np.delete(_mk_col("2020-01-01", 100), 50)), "D")
    assert is_regular_grid(pd.DatetimeIndex(_mk_col("2020-01-31", 24, "M")), "M")
    # 毫秒单位陷阱回归锁（2026-12-05 真机探针定位）：datetime64[ms] 索引
    # 的 asi8 是毫秒——归一后必须判规则；缺口仍判不规则
    ms_daily = pd.date_range("2020-01-01", periods=100, freq="D").as_unit("ms")
    assert is_regular_grid(ms_daily, "D")
    assert not is_regular_grid(
        pd.DatetimeIndex(np.delete(ms_daily.values, 50)), "D")
    assert is_monotonic_unique(_mk_col("2020-01-01", 100))
    assert is_monotonic_unique(np.delete(_mk_col("2020-01-01", 100), 50))    # 缺口仍单调
    dup = _mk_col("2020-01-01", 100)
    assert not is_monotonic_unique(np.insert(dup, 50, dup[49]))             # 重复 → 非单调

    # T2：对齐数据集的切除损失（手算期望；全列单调 → 全参与）
    cols = [_mk_col("2020-01-01", 1000) for _ in range(10)]
    lengths = [len(c) for c in cols]
    rep = analyze_dataset(lengths, cols, [True] * 10, [50], [10], [1, 5],
                          ratios, seed, DEFAULT_THRESHOLDS, freq="D")
    n_tr = rep["split"]["train"]
    assert rep["exclusion"]["C50H10_r1_loose"]["loss_excl"] == 10 * n_tr / (1000 * n_tr)
    assert rep["exclusion"]["C50H10_r1_strict"]["loss_excl"] == 60 * n_tr / (1000 * n_tr)
    assert rep["exclusion"]["C50H10_r5_loose"]["loss_excl"] == 50 * n_tr / (1000 * n_tr)
    assert rep["regularity"]["uniform_ok"] and rep["alignment"]["aligned"]
    assert rep["verdict"]["temporal_ok_cells"] == ["C50H10"]
    assert rep["verdict"]["cells_all_criteria"] == ["C50H10"]       # 均匀+对齐+配额

    # T3a：非单调 train 列（重复时间戳）→ 整列出库（硬判据）
    tr_idx, _, _ = series_split_indices(10, ratios, seed)
    bad_pos = int(tr_idx[0])
    base = _mk_col("2020-01-01", 1000)
    dup_col = np.insert(base, 500, base[499])                # 长度 1001，重复一点
    cols2 = list(cols)
    cols2[bad_pos] = dup_col
    reg2 = [is_regular_grid(pd.DatetimeIndex(c), "D") for c in cols2]
    rep2 = analyze_dataset([len(c) for c in cols2], cols2, reg2,
                           [50], [10], [1], ratios, seed,
                           DEFAULT_THRESHOLDS, freq="D")
    st2 = rep2["exclusion"]["C50H10_r1_loose"]
    assert st2["excluded_cols"] == 1 and st2["removed_excluded_whole"] == 1001
    assert rep2["regularity"]["nonmono_ratio_train"] > 0
    assert not rep2["regularity"]["uniform_ok"]              # 均匀硬门拦截
    assert rep2["verdict"]["cells_all_criteria"] == []

    # T3b：有缺口但单调唯一的列 → 成员比对仍正确（excluded_cols=0：缺口
    # 不整列剔除——缺失时刻无点可剔，无泄漏）；但**准入**按用户决断的
    # "时间戳均匀"严格门拦截（2026-12-05：良好数据集 = 均匀 + 覆盖对齐）
    gap_pos = int(tr_idx[1])
    gap_col = np.delete(base, 500)                          # 长度 999，严格递增
    cols3 = list(cols)
    cols3[gap_pos] = gap_col
    reg3 = [is_regular_grid(pd.DatetimeIndex(c), "D") for c in cols3]
    rep3 = analyze_dataset([len(c) for c in cols3], cols3, reg3,
                           [50], [10], [1], ratios, seed,
                           DEFAULT_THRESHOLDS, freq="D")
    st3 = rep3["exclusion"]["C50H10_r1_loose"]
    assert st3["excluded_cols"] == 0                         # 不整列剔除（正确性）
    assert rep3["regularity"]["grid_irregular_ratio_all"] > 0
    assert not rep3["regularity"]["uniform_ok"]              # 均匀门拦截（选择口径）
    assert rep3["alignment"]["aligned"]                      # 内部缺口不动起止点
    assert rep3["verdict"]["cells_all_criteria"] == []       # 拦截来自均匀门（非对齐门）

    # T4：temporal 配额失败 → 该格不可用
    cols4 = list(cols) + [_mk_col("2020-01-01", 100)]        # 一条短序列
    rep4 = analyze_dataset([len(c) for c in cols4], cols4, [True] * 11,
                           [50], [10], [1], ratios, seed,
                           DEFAULT_THRESHOLDS, freq="D")
    assert rep4["temporal"]["C50H10"]["n_fail"] == 1
    assert rep4["verdict"]["temporal_ok_cells"] == []

    # T5：变长数据集 → 并集跨度更大，损失不低于对齐情形
    cols5 = [_mk_col("2020-01-01", 1000 - 100 * i) for i in range(10)]
    rep5 = analyze_dataset([len(c) for c in cols5], cols5, [True] * 10,
                           [50], [10], [1], ratios, seed,
                           DEFAULT_THRESHOLDS, freq="D")
    assert (rep5["exclusion"]["C50H10_r1_loose"]["loss_excl"]
            >= rep["exclusion"]["C50H10_r1_loose"]["loss_excl"])
    assert not rep5["alignment"]["aligned"]                  # 变长 → 终点散布
    assert rep5["verdict"]["cells_all_criteria"] == []       # 对齐门拦截

    # T6：探针诊断字段。重要事实（2026-12-05 实测）：pd.infer_freq 是
    # **全索引校验**——缺口列返回 None（即 data_loader 的 _validate_freq
    # 对 entry0 缺口的数据集会直接拦截；"loader 过而扫描报不规则"只能
    # 发生在 entry0 恰好规则/落在 valid-test 的情形——探针定位真相）。
    pr = probe_series(gap_col, "D")
    assert pr["monotonic_increasing"] and pr["n_duplicates"] == 0
    assert pr["head_infer_freq"] is None                    # 全索引校验：缺口即 None
    assert pr["expected_len"] == 1000 and pr["n_mismatch"] == 499
    assert pr["first_mismatch"]["idx"] == 500
    pr_reg = probe_series(_mk_col("2020-01-01", 100), "D")
    assert pr_reg["head_infer_freq"] == "D" and pr_reg["n_mismatch"] == 0
    assert "first_mismatch" not in pr_reg                 # 无失配 → 无该字段

    print("自检通过：T0 划分复放 / T1 规则性+单调性 / T2 均匀对齐准入 / "
          "T3a 非单调（成员剔除+均匀门）/ T3b 缺口（正确性 vs 选择门）/ "
          "T4 配额 / T5 变长（对齐门）/ T6 探针 —— 8/8")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _fmt_pct(x):
    return f"{x * 100:.2f}%"


def main():
    parser = argparse.ArgumentParser(
        description="数据划分良好性三合一扫描（TODO F P0）")
    parser.add_argument("--datasets", default="",
                        help="逗号分隔子集（缺省 = B1+B2 全部）")
    parser.add_argument("--rolls", default="1",
                        help="滚动口径列表（缺省 1 = 原研究口径；用户决断 2026-12-05）")
    parser.add_argument("--quota-mult", type=float,
                        default=DEFAULT_THRESHOLDS["quota_mult"])
    parser.add_argument("--probe", type=int, default=3,
                        help="每数据集探针的诊断条数（0=关闭）")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    thresholds = {"quota_mult": args.quota_mult}
    rolls = [int(x) for x in args.rolls.split(",") if x.strip()]
    wanted = {x.strip() for x in args.datasets.split(",") if x.strip()}

    table = ([(name, spec, B1_C_GRID, B1_H_GRID, "B1")
              for name, spec in B1_DATASETS.items()]
             + [(name, spec, B2_C_GRID, B2_H_GRID, "B2")
                for name, spec in B2_DATASETS.items()])
    if wanted:
        table = [row for row in table if row[0] in wanted]

    report = {"thresholds": thresholds, "rolls": rolls,
              "split_ratios": SPLIT_RATIOS, "split_seed": SPLIT_SEED,
              "datasets": {}}
    print("\n==== 数据划分良好性扫描（TODO F P0）====")
    print(f"{'数据集':<22}{'序列':>6}{'长度min/med/max':>20}"
          f"{'网格不规则':>11}{'对齐(起/末)':>12}{'temporal格':>11}"
          f"{'loose损失':>10}{'准入格':>7}")
    for name, spec, c_grid, h_grid, tag in table:
        try:
            lengths, asi8s, regulars = load_series(name, spec)
        except Exception as e:                       # 缺缓存等 → 记录不中断
            logger.error(f"{name}: 加载失败 {type(e).__name__}: {e}")
            report["datasets"][name] = {"tag": tag, "error": str(e)}
            continue
        rep = analyze_dataset(lengths, asi8s, regulars, c_grid, h_grid,
                              rolls, SPLIT_RATIOS, SPLIT_SEED, thresholds,
                              freq=spec["freq"], probe_n=args.probe)
        rep["tag"] = tag
        report["datasets"][name] = rep
        # 描述性：仅取 loose 锚（主用）最大损失（不作准入）
        worst = max(v["loss_total"] for k, v in rep["exclusion"].items()
                    if k.endswith("_loose"))
        al = rep["alignment"]
        al_txt = ("✓" if al["aligned"]
                  else f"✗{al['n_unique_starts']}/{al['n_unique_ends']}")
        print(f"{name:<22}{rep['n_series']:>6}"
              f"{str(rep['len_min']) + '/' + str(int(rep['len_median'])) + '/' + str(rep['len_max']):>20}"
              f"{_fmt_pct(rep['regularity']['grid_irregular_ratio_all']):>11}"
              f"{al_txt:>12}"
              f"{str(len(rep['verdict']['temporal_ok_cells'])) + '/' + str(len(rep['temporal'])):>11}"
              f"{_fmt_pct(worst):>10}"
              f"{len(rep['verdict']['cells_all_criteria']):>7}")
        for pr in rep["probe"]:
            fm = pr.get("first_mismatch", {})
            print(f"    探针 train#{pr['series_pos']}: len={pr['len']} "
                  f"单调={pr['monotonic_increasing']} 重复={pr['n_duplicates']} "
                  f"头频={pr['head_infer_freq']} 期望长={pr.get('expected_len')} "
                  f"不匹配={pr.get('n_mismatch', 0)}"
                  + (f" 首@{fm['idx']}: 实际 {fm['actual']} vs 期望 {fm['expected']}"
                     if fm else ""))
            print(f"      diff分布: {pr.get('diff_top')} | "
                  f"首3: {pr['first3']} 末3: {pr['last3']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n报告已写入: {out}")


if __name__ == "__main__":
    main()
