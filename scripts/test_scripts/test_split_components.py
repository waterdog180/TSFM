# scripts/test_scripts/test_split_components.py
"""series_excl 划分共享部件单元测试（TODO F P1 闸门；CPU / 零 HF）
====================================================================

覆盖（自跑式，全过打印 PASS 计数；任一失败抛 AssertionError）：
  A. test_window_positions 位置算术 vs 旧内联逻辑逐项一致（抽取重构回归）；
  B. iter_test_windows 重构前后产出**逐位一致**（旧实现 oracle 内联复制
     ——对拍基准 = 重构前部署版本；随机数据电池：n/C/H/rolls/distance 组合）；
  C. is_regular_grid：规则网格 / 缺一点 / 月频日历 freq / 长度 1；
  D. covered_stamps：已知小例（loose/strict × rolls，distance 缺省与显式）；
  E. exclusion_keep_ranges：已知保留区间 / 全覆盖 / 无覆盖 / 多段；
  F. assert_aligned：一致通过 / 数量不符 raise / 长度不符 raise；
  G. time_index_from_series 纯构造往返（规则性标记 + 长度）；
  H. split_by_series_excl（P2）：排列与 series 划分逐位一致（oracle =
     sklearn 列表划分，碎片经 .base 溯源）/ 对齐库单碎片 [0, n−H) /
     valid 同切 / test 原样同序 / 残留重合 0 / strict 全窗 / rolls 并集；
  I. 边界：非单调 train 列整列出库 / 变长并集 / anchor 校验 fail-loud /
     timestamps_to_asi8 毫秒单位归一 / is_monotonic_unique。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from rag_tsfm.retrieval.windows import (  # noqa: E402
    iter_test_windows, test_window_positions,
)

# time_index 经文件路径直载：模块本身零 torch，但 rag_tsfm.data 包 __init__
# 牵出 config→factory→torch 链（真机正常；本测试环境无 torch）。直载后其
# 内部 `from rag_tsfm.retrieval import windows` 仍走常规导入（轻量无环）。
import importlib.util  # noqa: E402


def _load_time_index():
    path = REPO_ROOT / "src" / "rag_tsfm" / "data" / "time_index.py"
    spec = importlib.util.spec_from_file_location("_time_index_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_ti = _load_time_index()
assert_aligned = _ti.assert_aligned
covered_stamps = _ti.covered_stamps
exclusion_keep_ranges = _ti.exclusion_keep_ranges
is_regular_grid = _ti.is_regular_grid
time_index_from_series = _ti.time_index_from_series

PASSED = 0


def ok(name):
    global PASSED
    PASSED += 1
    print(f"  PASS {name}")


# ---------------------------------------------------------------- A/B 前置
def _old_positions(n, c, h, num_rolls, distance):
    """重构前 iter_test_windows 的位置算术（oracle，逐字复制）。"""
    if distance is None:
        distance = h
    out = []
    for roll in range(num_rolls):
        end = n - roll * distance
        if end - h - c < 0:
            break
        out.append((roll, end))
    return out


def _old_iter(test_seqs, c, h, num_rolls=1, distance=None):
    """重构前 iter_test_windows 全文（对拍基准 oracle）。"""
    if distance is None:
        distance = h
    for series_idx, seq in enumerate(test_seqs):
        n = len(seq)
        if n < c + h:
            continue
        for roll in range(num_rolls):
            end = n - roll * distance
            if end - h - c < 0:
                break
            yield (series_idx, roll,
                   seq[end - h - c: end - h], seq[end - h: end],
                   seq[end - h - c: end - h])


def test_a_positions():
    for n in (5, 30, 100, 257):
        for c in (3, 10):
            for h in (2, 5):
                for rolls in (1, 3, 10):
                    for d in (None, 2, 7, 100):
                        assert test_window_positions(n, c, h, rolls, d) == \
                            _old_positions(n, c, h, rolls, d), (n, c, h, rolls, d)
    # 参数校验 fail-loud
    for bad in ({"num_rolls": 0}, {"distance": 0}):
        try:
            test_window_positions(100, 10, 5, **bad)
            raise AssertionError(f"未拦截: {bad}")
        except ValueError:
            pass
    ok("A test_window_positions 与旧算术一致 + fail-loud")


def test_b_iter_equiv():
    rng = np.random.default_rng(42)
    for trial in range(40):
        seqs = [rng.normal(size=n) for n in rng.integers(5, 120, size=6)]
        c, h = int(rng.integers(3, 12)), int(rng.integers(2, 6))
        rolls = int(rng.integers(1, 6))
        d = None if trial % 2 else int(rng.integers(1, 10))
        old = list(_old_iter(seqs, c, h, rolls, d))
        new = list(iter_test_windows(seqs, c, h, rolls, d))
        assert len(old) == len(new), (trial, len(old), len(new))
        for (oi, orr, oc, og, oi2), (ni, nr, nc, ng, ni2) in zip(old, new):
            assert (oi, orr) == (ni, nr)
            for a, b in ((oc, nc), (og, ng), (oi2, ni2)):
                assert np.array_equal(a, b)
    ok("B iter_test_windows 重构前后逐位一致 ×40 随机电池")


def test_c_regular():
    daily = pd.date_range("2020-01-01", periods=100, freq="D")
    assert is_regular_grid(daily, "D")
    assert not is_regular_grid(pd.DatetimeIndex(np.delete(daily.asi8, 50)), "D")
    monthly = pd.date_range("2020-01-31", periods=24, freq="ME")
    assert is_regular_grid(monthly, "M")           # 别名归一生效
    # 小时频别名（"H"→"h"）：date_range 弃用警告必须被归一消除——
    # 用户真机扫描警告修复的回归锁（2026-12-05）
    hourly = pd.date_range("2020-01-01", periods=48, freq="h")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        assert is_regular_grid(hourly, "H")
    # 毫秒单位陷阱回归锁（2026-12-05 真机探针定位的 bug）：Arrow/parquet
    # datetime64[ms] 索引的 asi8 是毫秒——归一后必须判规则；缺口仍判不规则
    ms_daily = pd.date_range("2020-01-01", periods=100, freq="D").as_unit("ms")
    assert is_regular_grid(ms_daily, "D")
    ms_gap = pd.DatetimeIndex(np.delete(ms_daily.values, 50))   # ms 单位缺口
    assert not is_regular_grid(ms_gap, "D")
    assert not is_regular_grid(pd.DatetimeIndex([daily[0]]), "D")   # 长度 1
    ok("C is_regular_grid（规则/缺点/月频别名/单点）")


def test_d_covered():
    asi8 = pd.date_range("2020-01-01", periods=100, freq="D").asi8
    # rolls=1：末窗 end=100，loose=[end−H,end)=[95,100)；
    # strict=[end−H−C,end)=[85,100)（context+future = C+H = 15 点）
    assert np.array_equal(covered_stamps(asi8, 10, 5, 1, "loose"), asi8[95:100])
    assert np.array_equal(covered_stamps(asi8, 10, 5, 1, "strict"), asi8[85:100])
    # rolls=2, distance 缺省=H=5：ends=[100,95] → loose 并集 = [90,100)
    #（返回逐 roll 拼接未排序——按集合语义比对）
    assert np.array_equal(np.unique(covered_stamps(asi8, 10, 5, 2, "loose")),
                          asi8[90:100])
    # 显式 distance=3：ends=[100,97] → loose 并集 = [92,100)
    assert np.array_equal(
        np.unique(covered_stamps(asi8, 10, 5, 2, "loose", distance=3)),
        asi8[92:100])
    # 短序列 → 空
    assert covered_stamps(asi8[:12], 10, 5, 1, "loose").size == 0
    try:
        covered_stamps(asi8, 10, 5, 1, "bogus")
        raise AssertionError("anchor 未拦截")
    except ValueError:
        pass
    ok("D covered_stamps（loose/strict/rolls/distance/短序列/anchor 校验）")


def test_e_keep_ranges():
    asi8 = pd.date_range("2020-01-01", periods=100, freq="D").asi8
    covered = asi8[[10, 11, 12, 50]]
    assert exclusion_keep_ranges(asi8, covered) == [(0, 10), (13, 50), (51, 100)]
    assert exclusion_keep_ranges(asi8, asi8) == []          # 全覆盖
    assert exclusion_keep_ranges(asi8, np.empty(0, dtype=np.int64)) == [(0, 100)]
    assert exclusion_keep_ranges(asi8, asi8[[0, 99]]) == [(1, 99)]   # 首尾
    ok("E exclusion_keep_ranges（多段/全覆盖/无覆盖/首尾）")


def test_f_aligned():
    asi8 = pd.date_range("2020-01-01", periods=50, freq="D").asi8
    ti = time_index_from_series([asi8, asi8], "D")
    assert_aligned([np.zeros(50), np.zeros(50)], ti)        # 一致 → 通过
    for bad_seqs, name in (
        ([np.zeros(50)], "数量不符"),
        ([np.zeros(50), np.zeros(49)], "长度不符"),
    ):
        try:
            assert_aligned(bad_seqs, ti)
            raise AssertionError(f"未拦截: {name}")
        except ValueError:
            pass
    # 原始 asi8 数组直接作时间层（data_loader 封装口径——2026-12-05 真机
    # 冒烟暴露的 dict 封装 bug 回归锁：dict 入参必须 TypeError 拦截）
    assert_aligned([np.zeros(50), np.zeros(50)], [asi8, asi8])
    try:
        assert_aligned([np.zeros(50)], [{"asi8": asi8, "len": len(asi8)}])
        raise AssertionError("dict 时间层未拦截")
    except TypeError:
        pass
    ok("F assert_aligned（通过/数量/长度 fail-loud/原始数组直传/dict 拦截）")


def test_g_from_series():
    daily = pd.date_range("2020-01-01", periods=80, freq="D")
    bad = np.delete(pd.date_range("2020-01-01", periods=80, freq="D").asi8, 7)
    ti = time_index_from_series([daily.asi8, bad], "D")
    assert len(ti) == 2 and len(ti[0]) == 80 and len(ti[1]) == 79
    assert ti[0].is_regular and not ti[1].is_regular
    assert ti[0].freq == "D"
    ok("G time_index_from_series（规则性标记 + 长度往返）")


def _src_of(frag, seqs):
    """碎片 → 源序列下标（碎片是 seq[a:b] 视图，.base 指向原数组）。"""
    hits = [i for i, s_ in enumerate(seqs) if frag.base is s_]
    assert len(hits) == 1, f"碎片溯源失败（base 非源数组？）"
    return hits[0]


def test_h_series_excl_aligned():
    from sklearn.model_selection import train_test_split
    ratios, seed = [0.7, 0.1, 0.2], 42
    cols = [pd.date_range("2020-01-01", periods=1000, freq="D").asi8
            for _ in range(10)]
    rng = np.random.default_rng(0)
    seqs = [rng.normal(size=1000) for _ in range(10)]

    tr, va, te, st = _ti.split_by_series_excl(
        seqs, cols, ratios, seed, "loose", 50, 10, 1, None)
    # 排列一致性：成员 == sklearn 列表划分（series 臂 vs excl 臂同测试集的前提）
    tr_l, rem = train_test_split(list(range(10)), train_size=0.7, random_state=seed)
    va_l, te_l = train_test_split(rem, test_size=0.2 / 0.3, random_state=seed)
    assert sorted(_src_of(f, seqs) for f in tr) == sorted(tr_l)
    assert sorted(_src_of(f, seqs) for f in va) == sorted(va_l)
    assert [id(t) for t in te] == [id(seqs[i]) for i in te_l]     # test 原样同序
    # 对齐库：并集 = 末 10 戳 → 每列单碎片 [0, 990)；valid 同切；残留 0
    assert st["covered_stamps"] == 10 and st["train_cols"] == len(tr_l)
    assert len(tr) == len(tr_l) and all(len(f) == 990 for f in tr)
    assert len(va) == len(va_l) and all(len(f) == 990 for f in va)
    assert st["train_removed"] == 10 * len(tr_l)
    assert st["residual_overlap_points"] == 0
    # provenance：碎片 → (原始下标, a, b)，与碎片顺序对齐（F.1 映射依据）
    assert [p[0] for p in st["train_provenance"]] == [_src_of(f, seqs) for f in tr]
    assert all(a == 0 and b == 990 for _, a, b in st["train_provenance"])
    for (i, a, b), frag in zip(st["train_provenance"], tr):   # 内容逐位对应
        assert np.array_equal(seqs[i][a:b], frag)
    assert st["train_idx"] == tr_l and st["test_idx"] == te_l
    # strict：并集 = 末 60 戳 → 单碎片 [0, 940)
    _, _, _, st2 = _ti.split_by_series_excl(
        seqs, cols, ratios, seed, "strict", 50, 10, 1, None)
    assert st2["covered_stamps"] == 60 and all(
        len(f) == 940 for f in _ti.split_by_series_excl(
            seqs, cols, ratios, seed, "strict", 50, 10, 1, None)[0])
    # rolls=2（distance=H=10）→ 并集 20 戳（原研究恒 r=1，多 rolls 仅口径验证）
    _, _, _, st3 = _ti.split_by_series_excl(
        seqs, cols, ratios, seed, "loose", 50, 10, 2, None)
    assert st3["covered_stamps"] == 20
    ok("H split_by_series_excl 对齐划分（排列一致/碎片/valid 同切/test 原样/残留 0/strict/rolls）")


def test_i_series_excl_edge():
    from sklearn.model_selection import train_test_split
    ratios, seed = [0.7, 0.1, 0.2], 42
    cols = [pd.date_range("2020-01-01", periods=1000, freq="D").asi8
            for _ in range(10)]
    rng = np.random.default_rng(1)
    seqs = [rng.normal(size=1000) for _ in range(10)]
    tr_l, _ = train_test_split(list(range(10)), train_size=0.7, random_state=seed)

    # 非单调 train 列（重复时间戳，seq 同步插值保持长度一致）→ 整列出库
    bad = tr_l[0]
    cols_bad = list(cols)
    cols_bad[bad] = np.insert(cols[bad], 500, cols[bad][499])
    seqs_bad = list(seqs)
    seqs_bad[bad] = np.insert(seqs[bad], 500, 0.0)
    tr, _, _, st = _ti.split_by_series_excl(
        seqs_bad, cols_bad, ratios, seed, "loose", 50, 10, 1, None)
    assert st["train_excluded_cols"] == 1
    assert st["train_removed"] == 1001 + 10 * (len(tr_l) - 1)
    assert all(_src_of(f, seqs_bad) != bad for f in tr)
    assert st["residual_overlap_points"] == 0

    # 变长库（同起点不同长度）→ 测试窗末段散布 → 并集更宽
    cols_v = [pd.date_range("2020-01-01", periods=1000 - 100 * i, freq="D").asi8
              for i in range(10)]
    seqs_v = [rng.normal(size=len(c)) for c in cols_v]
    _, _, _, st_v = _ti.split_by_series_excl(
        seqs_v, cols_v, ratios, seed, "loose", 50, 10, 1, None)
    assert st_v["covered_stamps"] > 10 and st_v["residual_overlap_points"] == 0

    # anchor 校验 fail-loud
    try:
        _ti.split_by_series_excl(seqs, cols, ratios, seed, "bogus", 50, 10, 1, None)
        raise AssertionError("anchor 未拦截")
    except ValueError:
        pass

    # timestamps_to_asi8：datetime64[ms] 原始列 → 真纳秒（单位归一回归锁）
    ms = pd.date_range("2020-01-01", periods=5, freq="D").as_unit("ms")
    a = _ti.timestamps_to_asi8(ms.values)
    assert a.dtype == np.int64 and a[1] - a[0] == 86_400_000_000_000  # 1 天(ns)

    # is_monotonic_unique
    assert _ti.is_monotonic_unique(cols[0])
    assert not _ti.is_monotonic_unique(cols_bad[bad])
    ok("I 边界（非单调整列/变长并集/anchor 校验/单位归一/单调性）")


if __name__ == "__main__":
    import logging
    logging.getLogger("rag_tsfm.retrieval.windows").setLevel(logging.ERROR)
    print("series_excl 共享部件单元测试（TODO F P1+P2）")
    test_a_positions()
    test_b_iter_equiv()
    test_c_regular()
    test_d_covered()
    test_e_keep_ranges()
    test_f_aligned()
    test_g_from_series()
    test_h_series_excl_aligned()
    test_i_series_excl_edge()
    print(f"\n全部通过：{PASSED}/9 组")
