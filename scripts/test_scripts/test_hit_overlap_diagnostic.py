# scripts/test_scripts/test_hit_overlap_diagnostic.py
"""F.1 命中重合诊断的纯逻辑单测（TODO F P3；CPU / 零 GPU / 零 HF）
====================================================================

覆盖对象：scripts/experiment_scripts/run_hit_overlap_diagnostic.py 的
划分复放与库侧污染统计（不触发 Chronos 管线）：
  A. _parse_cells：'all' / 子集；
  B. _items_for_mode：series（整列）/ series_excl（碎片 + 自身时间戳，
     与 split_by_series_excl 碎片数一致）/ strict；
  C. library_contamination 手算对照——对齐库 10 列 × 1000 点、C=50/H=10、
     seed=42 → 7 训练列；series：污染窗口 s ∈ [931, 940]（future 段
     [s+50, s+60) 与覆盖集 [990, 1000) 相交，上界 = L−C−H）= 10/列
     → 70/6587（= H 个窗口：对齐库只有尾部 H 个窗口携带测试期信息）；
     series_excl（碎片 [0, 990)）与 strict（[0, 940)）→ 0（构造自检口径）。

导入策略：真机（torch 可用）走常规 import；沙箱以桩替代 config /
models.loader / factory / naive_raf（被测函数均为纯 numpy 运算）。
"""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
SCRIPT = REPO_ROOT / "scripts" / "experiment_scripts" / "run_hit_overlap_diagnostic.py"
PASSED = 0


def ok(msg: str) -> None:
    global PASSED
    PASSED += 1
    print(f"  PASS {msg}")


def _load_f1():
    try:
        import torch  # noqa: F401
        spec = importlib.util.spec_from_file_location("_f1_entry", SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except ImportError:
        pass
    # 沙箱桩：config（DataConfig/ChronosConfig/RetrievalConfig 仅为类型与
    # 构造占位）+ 模型/工厂链（本测试不触 hits 模式）
    class _NS:
        def __init__(self, *a, **kw):
            self.__dict__.update(kw)

    cfg = types.ModuleType("rag_tsfm.config")
    for cls in ("DataConfig", "ChronosConfig", "RetrievalConfig", "UnitConfig"):
        setattr(cfg, cls, type(cls, (_NS,), {}))
    sys.modules["rag_tsfm.config"] = cfg
    for name in ("rag_tsfm.models.loader", "rag_tsfm.retrieval.factory",
                 "rag_tsfm.retrieval.algorithm.naive_raf",
                 "rag_tsfm.retrieval.algorithm"):
        m = types.ModuleType(name)
        setattr(m, "load_pipeline", None)
        setattr(m, "build_retrieval_pipeline", None)
        setattr(m, "NaiveRafConfig", _NS)
        sys.modules[name] = m
    spec = importlib.util.spec_from_file_location("_f1_entry", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fixture(n_cols=10, n=1000):
    base = pd.date_range("2020-01-01", periods=n, freq="D").asi8
    rng = np.random.default_rng(0)
    seqs = [rng.normal(size=n) for _ in range(n_cols)]
    asi8s = [base.copy() for _ in range(n_cols)]
    return seqs, asi8s


def test_a_cells(M):
    assert M._parse_cells("all") is None and M._parse_cells("") is None
    assert M._parse_cells("50x10, 75X15") == {(50, 10), (75, 15)}
    ok("A _parse_cells")


def test_b_items(M):
    seqs, asi8s = _fixture()
    c, h = 50, 10
    tr_items, te, te_asi8 = M._items_for_mode(seqs, asi8s, "series", c, h)
    assert len(tr_items) == 7 and len(te) == 2 and len(te_asi8) == 2
    assert all(a is not None and len(a) == 1000 for a, _ in tr_items)
    for mode, exp_len in (("series_excl", 990), ("series_excl_strict", 940)):
        items, te2, _ = M._items_for_mode(seqs, asi8s, mode, c, h)
        assert len(items) == 7 and all(len(a) == exp_len for a, _ in items)
        base = pd.date_range("2020-01-01", periods=1000, freq="D").asi8
        assert all(np.array_equal(a, base[:exp_len]) for a, _ in items)   # 自身时间戳 = 原序列前缀
        assert [id(t) for t in te2] == [id(t) for t in te]      # test 池同 series
    ok("B _items_for_mode（series 整列 / excl 碎片携带自身时间戳 / test 池一致）")


def test_c_contamination(M):
    seqs, asi8s = _fixture()
    c, h = 50, 10
    items, _, te_asi8 = M._items_for_mode(seqs, asi8s, "series", c, h)
    contaminated, total = M.library_contamination(items, te_asi8, c, h)
    # 手算：覆盖集 = 末 10 戳 [990,1000)；窗口 s∈[0, 940]（上界 = 窗口放得下
    # L−C−H，非 future 起点约束）；future 段 [s+50, s+60) 与覆盖集相交
    # ⟺ 931 ≤ s ≤ 940 → 10/列 × 7 列（= H 个窗口，对齐库的固有几何）
    assert (contaminated, total) == (10 * 7, 941 * 7), (contaminated, total)
    for mode in ("series_excl", "series_excl_strict"):
        items, _, te_asi8 = M._items_for_mode(seqs, asi8s, mode, c, h)
        assert M.library_contamination(items, te_asi8, c, h) == (0, 7 * (1000 - (h if mode == "series_excl" else c + h) - c - h + 1))
    ok("C library_contamination（series 70/6587 手算对照；excl 系恒 0）")


if __name__ == "__main__":
    print("F.1 命中重合诊断纯逻辑单测（TODO F P3）")
    M = _load_f1()
    test_a_cells(M)
    test_b_items(M)
    test_c_contamination(M)
    print(f"\n全部通过：{PASSED}/3 组")
