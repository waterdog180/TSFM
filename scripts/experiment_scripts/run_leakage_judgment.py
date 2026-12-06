# scripts/experiment_scripts/run_leakage_judgment.py
"""
run_leakage_judgment.py —— 泄漏判定实验一键运行器（TODO F P3；正式口径）
============================================================================

【定位（TODO F 节；用户决断 2026-12-04/05）】数据划分协议修正的干预实验：
三划分模式 {series, series_excl, series_excl_strict} × {naive_raf,
random_retrieval} × 数据集 {ETTh, monash_traffic}（时间戳均匀 + 覆盖时段
对齐的"良好数据集"，用户决断）× B1 全网格 (C∈{50,75,100,150} × H∈
{10,15,20}) + no_retrieval 共用基线 + no_ret 恒等探针 → ExperimentManager
批量执行（判重/建库/检索/组装/预测/评估/落盘全链复用，零新评估代码）
→ 汇总表（增益 / 泄漏贡献率 / 两步分解）→ CSV（picture/split_mode/）。

【series 臂 = 主线记录复用】series 模式单元的身份牌与主线 B1 完全一致
（同 results 根 "results"）→ 已落盘记录判重自动跳过，不重算；series_excl*
为新增身份（split_method 入身份牌），首次运行计算。num_rolls=1（原研究
代码仓库口径，用户确认）、distance=None（=H）。

【no_retrieval 共用】no_ret 与库无关 → 三模式数值恒等。矩阵只在 series
下跑 no_ret（24 单元）；汇总时其余模式映射同一基线。**恒等探针** = ETTh
C50H10 的 no_ret 在 series_excl / series_excl_strict 下额外各跑 1 单元，
汇总时断言三者指标相等（容差 1e-6——同输入同硬件应逐位可复现；超出即可
比性存疑 fail-loud）。这是"series 臂 vs excl 臂测试集逐位相同"的实证。

【判读口径（预登记，TODO F 节"判据预登记"）】
  gain(mode, arm) = MASE(no_ret) − MASE(arm, mode)   正值 = 检索有益
  泄漏贡献率 = 1 − gain(series_excl) / gain(series)
      <20% 增益稳健（质疑不成立）/ >50% 泄漏主导（质疑成立）/ 之间混合
  分解链：gain(series) − gain(loose) = future 泄漏贡献
          gain(loose) − gain(strict) = context 同期平行信息贡献
  主判据 traffic（172 切片），ETTh 方向参考。CSV 同时给出 wQL / MAE 列。

【运行】
  python scripts/experiment_scripts/run_leakage_judgment.py --dry-run
  python scripts/experiment_scripts/run_leakage_judgment.py --devices cuda:0,cuda:1
  python scripts/experiment_scripts/run_leakage_judgment.py --summary-only
  可选：--datasets ETTh --cells 50x10,75x15 --arms naive_raf --max-test 20
"""
import argparse
import csv
import logging
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")        # 离线机器：免 hub 超时
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")  # （2026-12-04 性能教训）

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_leakage_judgment")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rag_tsfm.config import (  # noqa: E402
    UnitConfig, DataConfig, ChronosConfig, RetrievalConfig,
    EvaluationConfig, SystemConfig,
)
from rag_tsfm.experiment.manager import ExperimentManager  # noqa: E402
from rag_tsfm.retrieval.algorithm.no_retrieval import NO_RETRIEVAL_NAME  # noqa: E402
from rag_tsfm.retrieval.algorithm.random import RandomRetrievalConfig  # noqa: E402
from rag_tsfm.retrieval.algorithm.naive_raf import NaiveRafConfig  # noqa: E402
from rag_tsfm.result import layout  # noqa: E402

# ---------------------------------------------------------------------------
# 矩阵常量（内联复制主线口径——scripts 独立纪律，改动须人工对照
# run_rag_experiment.py / run_baseline_comparison.py）
# ---------------------------------------------------------------------------
EXPERIMENT_DATASETS = {                     # 良好数据集（TODO F"数据集选定"）
    "ETTh": {"hf_repo": "autogluon/chronos_datasets_extra", "freq": "H",
             "c_grid": [50, 75, 100, 150], "h_grid": [10, 15, 20]},
    "monash_traffic": {"hf_repo": "autogluon/chronos_datasets", "freq": "H",
                       "c_grid": [50, 75, 100, 150], "h_grid": [10, 15, 20]},
}
SPLIT_METHODS = ("series", "series_excl", "series_excl_strict")
RETRIEVAL_ARMS = ("naive_raf", "random_retrieval")
SPLIT_RATIOS = [0.7, 0.1, 0.2]
SPLIT_SEED = 42
MODELS = ["amazon/chronos-t5-tiny"]      # NOTE §6.6：后续实验一律 tiny
TORCH_DTYPE = "bfloat16"
NUM_SAMPLES = 20
CHRONOS_TEMPERATURE = 1.0
CHRONOS_TOP_K = 50
TOP_P = 1.0
SAMPLING_SEED = 42
RETRIEVAL_TOP_K = 1                      # 论文口径 top_n=1
RETRIEVAL_STEP_SIZE = 1                  # D10 决断：全部用 1
RANDOM_SEED = 42
PREDICT_BATCH_SIZE = 64
LIB_BUILD_BATCH_SIZE = 256
DEFAULT_RESULTS_ROOT = "results"         # 与主线共用 → series 臂判重复用
IDENTITY_PROBE = ("ETTh", 50, 10)        # no_ret 三模式恒等探针格
SUMMARY_DIR = REPO_ROOT / "picture" / "split_mode"   # 分治：分析产物不进 results/
METRICS = ("MASE", "wQL", "MAE")
IDENTITY_TOL = 1e-6


def _resolve(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _build_unit(ds_name, ds_spec, c, h, mode, arm, model, results_root: str) -> UnitConfig:
    """单组合 → UnitConfig（口径逐项镜像 run_rag_experiment._build_unit，
    仅 split_method 随 mode 变化）。"""
    if arm == NO_RETRIEVAL_NAME:
        retrieval = RetrievalConfig(name=NO_RETRIEVAL_NAME)
        algorithm = None
    elif arm == "random_retrieval":
        retrieval = RetrievalConfig(
            name="random_retrieval", top_k=RETRIEVAL_TOP_K,
            context_length=c, prediction_length=h,            # Cr/Hr = C/H
        )
        algorithm = RandomRetrievalConfig(seed=RANDOM_SEED, step_size=RETRIEVAL_STEP_SIZE)
    elif arm == "naive_raf":
        retrieval = RetrievalConfig(
            name="naive_raf", top_k=RETRIEVAL_TOP_K,
            context_length=c, prediction_length=h,
        )
        algorithm = NaiveRafConfig(step_size=RETRIEVAL_STEP_SIZE)
    else:
        raise ValueError(f"未知臂 {arm!r}")
    return UnitConfig(
        data=DataConfig(
            dataset_name=ds_name, hf_repo=ds_spec["hf_repo"],
            context_length=c, prediction_length=h, freq=ds_spec["freq"],
            split_method=mode, split_ratios=SPLIT_RATIOS, split_seed=SPLIT_SEED,
        ),
        chronos=ChronosConfig(
            model_id=model, torch_dtype=TORCH_DTYPE, num_samples=NUM_SAMPLES,
            temperature=CHRONOS_TEMPERATURE, top_k=CHRONOS_TOP_K, top_p=TOP_P,
            sampling_seed=SAMPLING_SEED,
        ),
        retrieval=retrieval,
        algorithm=algorithm,
        result_path=str(results_root),
        evaluation=EvaluationConfig(
            max_test=0, predict_batch_size=PREDICT_BATCH_SIZE,
            num_rolls=1, distance=None,             # 原研究单窗口径
        ),
    )


def _parse_cells(text: str):
    """'50x10,75x15' → {(50,10),(75,15)}；'all'/'' → None（全网格）。"""
    text = (text or "").strip()
    if not text or text.lower() == "all":
        return None
    cells = set()
    for tok in text.split(","):
        c, h = tok.strip().lower().split("x")
        cells.add((int(c), int(h)))
    return cells


def build_units(results_root: str, max_test: int, modes, arms, datasets, cells,
                identity_probe: bool = True, models=None) -> list:
    """展开矩阵 → 单元列表（--* 过滤只缩规模不改口径）。"""
    models = models or MODELS
    units = []
    for ds_name, ds_spec in EXPERIMENT_DATASETS.items():
        if ds_name not in datasets:
            continue
        for c in ds_spec["c_grid"]:
            for h in ds_spec["h_grid"]:
                if cells and (c, h) not in cells:
                    continue
                for model in models:
                    # no_retrieval：series 下全格（三模式共用基线）
                    if NO_RETRIEVAL_NAME in arms and "series" in modes:
                        u = _build_unit(ds_name, ds_spec, c, h, "series",
                                        NO_RETRIEVAL_NAME, model, results_root)
                        u.evaluation.max_test = max_test
                        units.append(u)
                    # 检索臂 × 模式
                    for arm in arms:
                        if arm == NO_RETRIEVAL_NAME:
                            continue
                        for mode in modes:
                            u = _build_unit(ds_name, ds_spec, c, h, mode, arm,
                                            model, results_root)
                            u.evaluation.max_test = max_test
                            units.append(u)
    # 恒等探针：no_ret 在 excl 两模式各 1 单元（ETTh C50H10）
    if identity_probe and NO_RETRIEVAL_NAME in arms:
        ds, pc, ph = IDENTITY_PROBE
        if ds in datasets and (cells is None or (pc, ph) in cells):
            for mode in ("series_excl", "series_excl_strict"):
                if mode in modes:
                    u = _build_unit(ds, EXPERIMENT_DATASETS[ds], pc, ph, mode,
                                    NO_RETRIEVAL_NAME, models[0], results_root)
                    u.evaluation.max_test = max_test
                    units.append(u)
    return units


# ---------------------------------------------------------------------------
# 汇总与判读
# ---------------------------------------------------------------------------
def load_records(results_root: Path, datasets, models=None) -> list:
    """读结果树中本轮数据集 / 模型 / 划分模式 / 臂的记录。"""
    models = models or MODELS
    out = []
    for rec in layout.load_records(results_root):
        cfg = rec.get("config", {}) or {}
        data = cfg.get("data", {}) or {}
        if data.get("dataset_name") not in datasets:
            continue
        if cfg.get("chronos", {}).get("model_id") not in models:
            continue
        if data.get("split_method") not in SPLIT_METHODS:
            continue
        arm = rec.get("retrieval_method")
        if arm not in RETRIEVAL_ARMS and arm != NO_RETRIEVAL_NAME:
            continue
        out.append(rec)
    return out


def _index(records) -> dict:
    """(ds, C, H, mode, arm) → metrics（last-wins，与主线核验一致）。"""
    idx = {}
    for rec in records:
        data = rec["config"]["data"]
        key = (data["dataset_name"], data["context_length"], data["prediction_length"],
               data["split_method"], rec["retrieval_method"])
        idx[key] = rec.get("metrics", {}) or {}
    return idx


def _assert_identity_probe(idx, probe=IDENTITY_PROBE):
    """no_ret 三模式恒等断言（TODO F"no_ret 三模式恒等断言"的实证落实）。"""
    ds, c, h = probe
    vals = {}
    for mode in SPLIT_METHODS:
        m = idx.get((ds, c, h, mode, NO_RETRIEVAL_NAME))
        if m:
            vals[mode] = m
    if len(vals) < 3:
        logger.warning(f"恒等探针记录不齐（{ds} C{c}H{h}: {sorted(vals)}）——"
                       f"探针单元尚未全部落盘，跳过断言")
        return None
    worst = 0.0
    for met in METRICS:
        ref = vals["series"].get(met)
        for mode in SPLIT_METHODS[1:]:
            v = vals[mode].get(met)
            if ref is None or v is None:
                continue
            worst = max(worst, abs(float(v) - float(ref)))
    if worst > IDENTITY_TOL:
        raise ValueError(
            f"恒等探针失败：{ds} C{c}H{h} no_ret 三模式指标最大偏差 {worst:.3e}"
            f" > 容差 {IDENTITY_TOL}——series vs excl 测试集可比性存疑，停止判读")
    logger.info(f"恒等探针通过：{ds} C{c}H{h} no_ret 三模式指标最大偏差 {worst:.2e}")
    return worst


def summarize(records, datasets, cells, out_csv: Path):
    """汇总表：每 (ds, C, H, arm) 一行——base / 三模式指标 / 增益 / 泄漏
    贡献率 / 分解链；控制台并出判读表。"""
    idx = _index(records)
    probe_dev = _assert_identity_probe(idx)
    rows, missing = [], []
    for ds in datasets:
        spec = EXPERIMENT_DATASETS[ds]
        for c in spec["c_grid"]:
            for h in spec["h_grid"]:
                if cells and (c, h) not in cells:
                    continue
                base = idx.get((ds, c, h, "series", NO_RETRIEVAL_NAME))
                if not base:
                    missing.append((ds, c, h, NO_RETRIEVAL_NAME))
                    continue
                for arm in RETRIEVAL_ARMS:
                    row = {"dataset": ds, "C": c, "H": h, "retrieval_method": arm,
                           "n_slices_base": None}
                    for met in METRICS:
                        row[f"base_{met}"] = base.get(met)
                    for mode in SPLIT_METHODS:
                        m = idx.get((ds, c, h, mode, arm))
                        if not m:
                            missing.append((ds, c, h, f"{arm}@{mode}"))
                        for met in METRICS:
                            row[f"{mode}_{met}"] = (m or {}).get(met)
                            # 增益 = base − arm（正值 = 检索有益；MASE 为主判据）
                            b, v = row[f"base_{met}"], row[f"{mode}_{met}"]
                            row[f"gain_{mode}_{met}"] = (
                                float(b) - float(v)
                                if b is not None and v is not None else None)
                    g_s, g_l, g_t = (row.get(f"gain_{m}_MASE") for m in SPLIT_METHODS)
                    row["leak_ratio"] = (1.0 - g_l / g_s) if (g_s is not None and g_l is not None and g_s > 0) else None
                    row["future_leak_gain"] = (g_s - g_l) if (g_s is not None and g_l is not None) else None
                    row["context_parallel_gain"] = (g_l - g_t) if (g_l is not None and g_t is not None) else None
                    rows.append(row)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["dataset"])
        w.writeheader()
        w.writerows(rows)
    logger.info(f"汇总 CSV 已写入: {out_csv}（{len(rows)} 行）")
    if missing:
        logger.warning(f"记录不齐 {len(missing)} 项（判重跳过/未跑完）——示例: {missing[:6]}")
    if probe_dev is not None:
        logger.info(f"恒等探针最大偏差: {probe_dev:.2e}（容差 {IDENTITY_TOL}）")

    # 控制台判读表（MASE）
    print("\n==== 泄漏判定汇总（MASE；gain = base − arm，正 = 检索有益）====")
    print(f"{'数据集':<14}{'C':>5}{'H':>4}{'臂':<18}{'base':>9}"
          f"{'series':>9}{'excl':>9}{'strict':>9}{'泄漏率':>9}{'判读':>8}")
    for r in rows:
        def _f(v):
            return f"{v:9.4f}" if isinstance(v, (int, float)) else f"{'—':>9}"
        lr = r.get("leak_ratio")
        verdict = "—" if lr is None else ("<20% 稳健" if lr < 0.2 else
                                         (">50% 主导" if lr > 0.5 else "混合"))
        print(f"{r['dataset']:<14}{r['C']:>5}{r['H']:>4}{r['retrieval_method']:<18}"
              f"{_f(r.get('base_MASE'))}{_f(r.get('series_MASE'))}"
              f"{_f(r.get('series_excl_MASE'))}{_f(r.get('series_excl_strict_MASE'))}"
              f"{('—' if lr is None else f'{lr:8.1%}'):>9}{verdict:>8}")
    print(f"\n汇总 CSV: {out_csv}")
    return rows


# ===========================================================================
# 入口
# ===========================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="泄漏判定实验（TODO F P3）")
    ap.add_argument("--devices", default="", help="逗号分隔设备；缺省 cuda:0")
    ap.add_argument("--datasets", default="ETTh,monash_traffic")
    ap.add_argument("--cells", default="all", help="'50x10,75x15' 或 all")
    ap.add_argument("--modes", default=",".join(SPLIT_METHODS))
    ap.add_argument("--arms", default=",".join([NO_RETRIEVAL_NAME] + list(RETRIEVAL_ARMS)))
    ap.add_argument("--model", default=MODELS[0])
    ap.add_argument("--results-root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--max-test", type=int, default=0, help="测试切片上限（0 = 全量）")
    ap.add_argument("--no-identity-probe", action="store_true")
    ap.add_argument("--force-rerun", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="只展开矩阵，不执行")
    ap.add_argument("--summary-only", action="store_true", help="只重出汇总表")
    args = ap.parse_args()

    models = [args.model]
    datasets = {s.strip() for s in args.datasets.split(",") if s.strip()}
    unknown = datasets - set(EXPERIMENT_DATASETS)
    if unknown:
        raise SystemExit(f"未知数据集 {unknown}（可选：{list(EXPERIMENT_DATASETS)}）")
    modes = [s.strip() for s in args.modes.split(",") if s.strip()]
    arms = [s.strip() for s in args.arms.split(",") if s.strip()]
    cells = _parse_cells(args.cells)
    devices = [d.strip() for d in args.devices.split(",") if d.strip()] or ["cuda:0"]
    results_root = _resolve(args.results_root)

    if args.summary_only:
        records = load_records(results_root, datasets, models)
        summarize(records, datasets, cells, SUMMARY_DIR / "leakage_judgment_summary.csv")
        return

    units = build_units(str(results_root), args.max_test, modes, arms, datasets,
                        cells, identity_probe=not args.no_identity_probe, models=models)
    # 矩阵统计
    by_key = {}
    for u in units:
        key = (u.data.dataset_name, u.data.split_method, u.retrieval.name)
        by_key[key] = by_key.get(key, 0) + 1
    print(f"\n==== 泄漏判定矩阵（TODO F P3）====")
    for (ds, mode, arm), n in sorted(by_key.items()):
        note = "（主线同身份 → 已落盘记录判重复用）" if mode == "series" else ""
        print(f"  {ds:<16}{mode:<22}{arm:<18}{n:>4} 单元{note}")
    print(f"  合计 {len(units)} 单元 | 模型 {models[0]} | max_test={args.max_test} "
          f"| devices={devices}")
    if args.dry_run:
        print("（dry-run：未执行）")
        return

    system_config = SystemConfig(devices=devices)
    manager = ExperimentManager(units, system_config)
    manager.run(skip=not args.force_rerun)
    logger.info(f"结果根目录: {results_root}（叶子 = <root>/<数据集>/<模型>/<算法>/units.json）")
    records = load_records(results_root, datasets, models)
    summarize(records, datasets, cells, SUMMARY_DIR / "leakage_judgment_summary.csv")


if __name__ == "__main__":
    main()
