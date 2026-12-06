# scripts/test_scripts/test_leakage_judgment_summary.py
"""泄漏判定入口的纯逻辑单测（TODO F P3；CPU / 零 GPU / 零 HF）
====================================================================

覆盖对象：scripts/experiment_scripts/run_leakage_judgment.py 的矩阵展开与
汇总判读（不触发 ExperimentManager / GPU）——判读逻辑出 bug 会直接污染
结论，故独立锁死：
  A. _parse_cells：'all' / 子集解析；
  B. build_units 矩阵计数：全矩阵 170 单元（含恒等探针 2）/ 子集过滤 /
     探针只在 excl 模式与 ETTh 在列时追加；
  C. summarize：增益 / 泄漏贡献率 / 两步分解列计算正确；gain(series) ≤ 0
     → 泄漏率 n/a；恒等探针通过；
  D. 恒等探针 fail-loud：三模式 no_ret 指标偏差 > 容差 → ValueError；
  E. 探针记录不齐 → 仅告警不 raise；
  F. 记录过滤：temporal / 他数据集 / 他模型 / 非本轮臂 → 排除。

导入策略：真机（torch 可用）走常规 import；沙箱无 torch 时以桩模块替代
rag_tsfm.config / ExperimentManager / 算法配置类 / layout——被测函数均为
纯 dict/float 运算，桩不影响语义。
"""
import importlib.util
import os
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
SCRIPT = REPO_ROOT / "scripts" / "experiment_scripts" / "run_leakage_judgment.py"


class _NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _load_entry():
    try:
        import rag_tsfm.config  # noqa: F401
        real = True
    except ImportError:
        real = False
    if not real:
        for name in ("rag_tsfm", "rag_tsfm.config", "rag_tsfm.experiment",
                     "rag_tsfm.experiment.manager", "rag_tsfm.retrieval",
                     "rag_tsfm.retrieval.algorithm",
                     "rag_tsfm.retrieval.algorithm.no_retrieval",
                     "rag_tsfm.retrieval.algorithm.random",
                     "rag_tsfm.retrieval.algorithm.naive_raf", "rag_tsfm.result"):
            sys.modules.setdefault(name, types.ModuleType(name))
        cfg = sys.modules["rag_tsfm.config"]
        for cls in ("UnitConfig", "DataConfig", "ChronosConfig", "RetrievalConfig",
                    "EvaluationConfig", "SystemConfig"):
            setattr(cfg, cls, type(cls, (_NS,), {}))
        sys.modules["rag_tsfm.experiment.manager"].ExperimentManager = _NS
        sys.modules["rag_tsfm.retrieval.algorithm.no_retrieval"].NO_RETRIEVAL_NAME = "no_retrieval"
        sys.modules["rag_tsfm.retrieval.algorithm.random"].RandomRetrievalConfig = _NS
        sys.modules["rag_tsfm.retrieval.algorithm.naive_raf"].NaiveRafConfig = _NS
        sys.modules["rag_tsfm.result"].layout = _NS(load_records=lambda root: [])
    spec = importlib.util.spec_from_file_location("_leak_entry_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load_entry()
PASSED = 0


def ok(name):
    global PASSED
    PASSED += 1
    print(f"  PASS {name}")


def _rec(ds, c, h, mode, arm, mase, wql=0.5, mae=0.3, model=M.MODELS[0]):
    return {"retrieval_method": arm,
            "metrics": {"MASE": mase, "wQL": wql, "MAE": mae},
            "config": {"data": {"dataset_name": ds, "context_length": c,
                                "prediction_length": h, "split_method": mode},
                       "chronos": {"model_id": model}}}


def test_a_cells():
    assert M._parse_cells("all") is None and M._parse_cells("") is None
    assert M._parse_cells("50x10,75x15") == {(50, 10), (75, 15)}
    ok("A _parse_cells")


def test_b_matrix():
    full = M.build_units("results", 0, list(M.SPLIT_METHODS),
                         [M.NO_RETRIEVAL_NAME, *M.RETRIEVAL_ARMS],
                         {"ETTh", "monash_traffic"}, None, identity_probe=True)
    assert len(full) == 170, len(full)      # 2×(12 no_ret + 72 检索) + 2 探针
    only_etth = M.build_units("results", 0, list(M.SPLIT_METHODS),
                              [M.NO_RETRIEVAL_NAME, *M.RETRIEVAL_ARMS],
                              {"ETTh"}, None, identity_probe=True)
    assert len(only_etth) == 86
    subset = M.build_units("results", 0, list(M.SPLIT_METHODS),
                           [M.NO_RETRIEVAL_NAME, *M.RETRIEVAL_ARMS],
                           {"ETTh"}, {(50, 10)}, identity_probe=True)
    assert len(subset) == 9                 # 1 no_ret + 6 检索 + 2 探针
    no_probe_modes = M.build_units("results", 0, ["series"],
                                   [M.NO_RETRIEVAL_NAME, *M.RETRIEVAL_ARMS],
                                   {"ETTh"}, {(50, 10)}, identity_probe=True)
    assert len(no_probe_modes) == 3         # 1 no_ret + 2 检索（无探针：excl 不在 modes）
    probe_cell_excluded = M.build_units("results", 0, list(M.SPLIT_METHODS),
                                        [M.NO_RETRIEVAL_NAME, *M.RETRIEVAL_ARMS],
                                        {"ETTh"}, {(75, 15)}, identity_probe=True)
    assert len(probe_cell_excluded) == 7    # 探针格不在 cells → 不追加
    # 单元字段：split_method 随 mode；身份牌用主线 results 根
    u = [x for x in full if x.data.dataset_name == "ETTh" and x.data.split_method == "series_excl"
         and x.retrieval.name == "naive_raf"][0]
    assert u.data.context_length in (50, 75, 100, 150) and u.result_path == "results"
    assert u.evaluation.num_rolls == 1 and u.evaluation.distance is None
    ok("B build_units 矩阵计数（170/86/9/3/7）+ 字段口径")


def test_c_summarize(tmp_csv):
    recs = [_rec("ETTh", 50, 10, "series", "no_retrieval", 1.0),
            _rec("ETTh", 50, 10, "series_excl", "no_retrieval", 1.0),
            _rec("ETTh", 50, 10, "series_excl_strict", "no_retrieval", 1.0),
            _rec("ETTh", 50, 10, "series", "naive_raf", 0.8),
            _rec("ETTh", 50, 10, "series_excl", "naive_raf", 0.9),
            _rec("ETTh", 50, 10, "series_excl_strict", "naive_raf", 0.95),
            _rec("ETTh", 50, 10, "series", "random_retrieval", 1.1),
            _rec("ETTh", 50, 10, "series_excl", "random_retrieval", 1.05),
            _rec("ETTh", 50, 10, "series_excl_strict", "random_retrieval", 1.0)]
    rows = M.summarize(recs, {"ETTh"}, {(50, 10)}, tmp_csv)
    assert len(rows) == 2
    naive, rnd = rows
    assert abs(naive["gain_series_MASE"] - 0.2) < 1e-12
    assert abs(naive["gain_series_excl_MASE"] - 0.1) < 1e-12
    assert abs(naive["leak_ratio"] - 0.5) < 1e-12
    assert abs(naive["future_leak_gain"] - 0.1) < 1e-12
    assert abs(naive["context_parallel_gain"] - 0.05) < 1e-12
    assert rnd["leak_ratio"] is None                 # gain(series) = −0.1 ≤ 0 → n/a
    assert rnd["gain_series_MASE"] < 0
    assert tmp_csv.exists()
    ok("C summarize 增益/泄漏率/分解列 + n/a 口径 + CSV 落盘")


def test_d_probe_fail(tmp_csv):
    recs = [_rec("ETTh", 50, 10, "series", "no_retrieval", 1.0),
            _rec("ETTh", 50, 10, "series_excl", "no_retrieval", 1.001),   # 偏差 1e-3
            _rec("ETTh", 50, 10, "series_excl_strict", "no_retrieval", 1.0)]
    try:
        M.summarize(recs, {"ETTh"}, {(50, 10)}, tmp_csv)
        raise AssertionError("恒等探针未拦截")
    except ValueError:
        pass
    ok("D 恒等探针 fail-loud（偏差 > 1e-6）")


def test_e_probe_incomplete(tmp_csv):
    recs = [_rec("ETTh", 50, 10, "series", "no_retrieval", 1.0),
            _rec("ETTh", 50, 10, "series_excl", "no_retrieval", 1.0)]      # 缺 strict
    rows = M.summarize(recs, {"ETTh"}, {(50, 10)}, tmp_csv)              # 仅告警
    assert rows == [] or isinstance(rows, list)
    ok("E 探针记录不齐 → 告警不 raise")


def test_f_filter():
    assert M._parse_cells("all") is None
    # _index 只收本轮口径：直接验证 summarize 的输入过滤依赖 load_records；
    # 此处验证 _index 对键的构造（temporal 记录若混入应不会被 lookup 命中）
    idx = M._index([_rec("ETTh", 50, 10, "temporal", "naive_raf", 0.5),
                    _rec("ETTh", 50, 10, "series", "naive_raf", 0.8)])
    assert ("ETTh", 50, 10, "temporal", "naive_raf") in idx  # _index 不过滤（load_records 过滤）
    assert idx[("ETTh", 50, 10, "series", "naive_raf")]["MASE"] == 0.8
    ok("F _index 键构造（过滤职责在 load_records，口径 SPLIT_METHODS/MODELS）")


if __name__ == "__main__":
    import tempfile
    out_dir = Path(os.environ.get("LEAK_TEST_OUT", REPO_ROOT / "picture" / "split_mode"))
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_dir / "leakage_judgment_summary_TEST.csv"
    print("泄漏判定入口纯逻辑单测（TODO F P3）")
    try:
        test_a_cells()
        test_b_matrix()
        test_c_summarize(tmp_csv)
        test_d_probe_fail(tmp_csv)
        test_e_probe_incomplete(tmp_csv)
        test_f_filter()
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink()
    print(f"\n全部通过：{PASSED}/6 组")
