# scripts/experiment_scripts/run_marker_ablation.py
"""
run_marker_ablation.py —— 段间标记消融（TODO C 实验面，正式口径）
======================================================================

【实验问题】RAF 拼接 [命中段(C+H) | 查询段(C)] 处是否插入段间标记？
  显式边界 vs 无缝续接（连续性对齐已令命中末值 = 查询首值）孰优？
  标记值模式（可见冒牌值 / 隐形占位 / 对抗极值 / 组合模式）的帮/害梯度？

【机制基线】（证据链见 assemble.MARKER_MODES 注释与 vendored 分词器）
  - 可见标记参与 Chronos 全局 mean-abs 缩放 → **稀释混淆**（汇总表给出
    解析列 N_real/(N_real+可见标记数)，分离"标记语义"与"缩放稀释"）；
  - nan = **隐形标记**（attention mask=0，不参与缩放）→ 机制对照臂，
    预期 ≈ 基线（残余差异仅相对位置分桶平移）；
  - float_max = 对抗性负对照（全局缩放塌缩，预期显著劣化）；
  - 分桶饱和边界：scaled 域 ±15 → 查询归一化域（σ=1）|值| ≳ 12 全部
    同顶桶——"更大"无区分度。

【臂集】21 个 marker 臂 + 基线（ARMS 表，语义注释逐条锚定）；
【算法】no_retrieval（基线参照，工厂禁 marker）+ naive_raf +
  random_retrieval（**全臂**，用户决断 2026-11-30）；cnn/transformer 经
  --algorithms 追加（依赖 TODO B 训练 checkpoint，默认关闭避免跨轨）。
【矩阵】tiny × {ETTh (50,10),(75,15)；monash_weather (75,15),(100,10)}
  × 算法 × 22 臂 = 180 单元（基线臂判重命中主线记录则免费）。
  ETTh 小格（~4 切片）仅方向参考，weather 大格（数千切片）为主判据。
【防线】augmented = (C+H)+C+head_len·(k+1)+tail_len·k ≤ 512 构建期断言。
【产物】结果落分级树（与主线同 root 共叶子，marker 字段在身份牌区分；
  NOTE §6.8）；汇总 CSV（root/marker_ablation_summary.csv）+ 控制台
  Δ% 表（机制门检查 + 每臂跨格聚合 + 稀释解析列）。
【运行】（NOTE §6.9：正式实验管理器，与 test_scripts 严禁互调）
  python scripts/experiment_scripts/run_marker_ablation.py --dry-run
  python scripts/experiment_scripts/run_marker_ablation.py \
      --devices cuda:2,cuda:5 [--results-root results] [--force-rerun]
  MAE 列依赖旧记录已跑 code_tool/backfill_mae.py（否则基线臂 MAE 空缺）。
"""

import argparse
import csv
import logging
import math
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for _p in (str(REPO_ROOT),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rag_tsfm.config import (  # noqa: E402
    UnitConfig, DataConfig, ChronosConfig, RetrievalConfig,
    EvaluationConfig, SystemConfig,
)
from rag_tsfm.retrieval.algorithm.no_retrieval import NO_RETRIEVAL_NAME  # noqa: E402
from rag_tsfm.retrieval.algorithm.naive_raf import NaiveRafConfig  # noqa: E402
from rag_tsfm.retrieval.algorithm.random import RandomRetrievalConfig  # noqa: E402
from rag_tsfm.result import layout  # noqa: E402
# ExperimentManager 延迟到 main() 导入（torch 链；--dry-run 与纯逻辑测试无需 GPU 依赖）

logger = logging.getLogger("run_marker_ablation")

# ---------------------------------------------------------------------------
# 矩阵常量（自含定义——NOTE §6.9 禁止脚本互调；与主线 run_baseline_
# comparison 的口径逐项镜像，改动须人工同步并对照注释锚点）
# ---------------------------------------------------------------------------
DEFAULT_RESULTS_ROOT = "results"

MODELS = ["amazon/chronos-t5-tiny"]            # NOTE §6.6：无特别指定一律 tiny

# 与主线 run_baseline_comparison.py 的 B1_DATASETS 逐字段镜像（锚点：
# "B1_DATASETS"——人工同步检查项；本轮子集 = ETTh + monash_weather）
DATASET_SPECS = {
    "ETTh":           {"hf_repo": "autogluon/chronos_datasets_extra", "freq": "H"},
    "monash_weather": {"hf_repo": "autogluon/chronos_datasets",       "freq": "D"},
}
# 消融格：ETTh 小格 = 方向参考（切片少）；weather 大格 = 主判据（切片多）
CELLS = {
    "ETTh":           [(50, 10), (75, 15)],
    "monash_weather": [(75, 15), (100, 10)],
}

RETRIEVAL_TOP_K = 1        # 论文口径 top_n=1（与主线锚点 "RETRIEVAL_TOP_K" 一致）
RETRIEVAL_STEP_SIZE = 1    # 与主线锚点 "RETRIEVAL_STEP_SIZE" 一致（D10 同源）
SPLIT_METHOD, SPLIT_RATIOS, SPLIT_SEED = "series", [0.7, 0.1, 0.2], 42
TORCH_DTYPE, NUM_SAMPLES = "bfloat16", 20
TEMPERATURE, CHRONOS_TOP_K, TOP_P, SAMPLING_SEED = 1.0, 50, 1.0, 42
PREDICT_BATCH_SIZE = 64
CHRONOS_MAX_CONTEXT = 512  # vendored Chronos 位置上限（augmented 总长防线）

BASELINE_ALGORITHMS = [NO_RETRIEVAL_NAME, "naive_raf", "random_retrieval"]
MARKER_ALGORITHMS = ["naive_raf", "random_retrieval"]   # 工厂禁 no_retrieval 携带 marker

# 臂集（arm_id, head(len,mode) 或 None, tail(len,mode) 或 None, 定位说明）
ARMS = [
    ("none",         None,              None,              "基线：无标记（判重命中主线记录）"),
    ("tail_nan1",    None,              (1, "nan"),        "机制对照：隐形标记，预期≈基线"),
    ("tail_zero1",   None,              (1, "zero"),       "junction 显式边界（温和）"),
    ("tail_zero4",   None,              (4, "zero"),       "junction 显式边界（厚）"),
    ("tail_fmax1",   None,              (1, "float_max"),  "对抗性负对照（预期显著劣化）"),
    ("tail_p1",      None,              (1, "p1"),         "+1σ 冒牌值（常见）"),
    ("tail_p2",      None,              (1, "p2"),         "+2σ 冒牌值"),
    ("tail_p3",      None,              (1, "p3"),         "+3σ 冒牌值（稀有）"),
    ("tail_m3",      None,              (1, "m3"),         "−3σ 冒牌值（负侧代表）"),
    ("tail_p10",     None,              (1, "p10"),        "+10σ 近饱和高桶"),
    ("tail_p15",     None,              (1, "p15"),        "+15σ 饱和顶桶（无灾难版极值）"),
    ("tail_maxabs2", None,              (1, "maxabs2"),    "数据自适应极值 ×2"),
    ("tail_maxabs5", None,              (1, "maxabs5"),    "数据自适应极值 ×5"),
    ("tail_carry1",  None,              (1, "carry"),      "值延续（对齐锚点平推）"),
    ("tail_ramp4",   None,              (4, "ramp"),       "趋势延续（末两点斜率外推）"),
    ("tail_sparse5", None,              (5, "sparse"),     "稀疏点状（nan 框架内 1 可见点）"),
    ("tail_alt4",    None,              (4, "altsigma"),   "交替 ±1σ"),
    ("tail_sine8",   None,              (8, "sine"),       "单周期正弦（幅值 1σ）"),
    ("head_zero1",   (1, "zero"),       None,              "起点标记（次效应）"),
    ("head_zero4",   (4, "zero"),       None,              "起点标记（厚）"),
    ("head_sand4",   (4, "sandwich"),   None,              "0 夹核三明治 [2,1,1]，核=10σ"),
    ("both_zero1",   (1, "zero"),       (1, "zero"),       "双侧温和组合"),
]
ARM_BY_ID = {a[0]: a for a in ARMS}
METRICS = ["MASE", "wQL", "MAE"]

# 各模式的"可见位置数"（稀释混淆的解析依据；nan 位被 attention mask 剔除，
# 不参与缩放 → 不计入；sparse 的可见点 = 1）
_VISIBLE_PER_MODE = {"nan": 0, "sparse": 1}


def _visible(mode, ln):
    return _VISIBLE_PER_MODE.get(mode, ln)


def _arm_units(ds_name, c, h, results_root):
    """单格 × 全臂 × 算法 → list[UnitConfig]（含 512 防线与算法配置分派）。"""
    units = []
    for arm_id, head, tail, _note in ARMS:
        marker_algos = BASELINE_ALGORITHMS if arm_id == "none" else MARKER_ALGORITHMS
        for algorithm in marker_algos:
            # 512 防线：k=1 时 head 插 (k+1)=2 处、tail 插 k=1 处
            hl = head[0] if head else 0
            tl = tail[0] if tail else 0
            total = (c + h) + c + hl * 2 + tl
            if total > CHRONOS_MAX_CONTEXT:
                raise ValueError(
                    f"{ds_name} C={c} H={h} 臂 {arm_id}：augmented {total} > "
                    f"{CHRONOS_MAX_CONTEXT}（vendored Chronos 位置上限）")

            if algorithm == NO_RETRIEVAL_NAME:
                retrieval = RetrievalConfig(name=NO_RETRIEVAL_NAME)
                algorithm_config = None
            elif algorithm == "naive_raf":
                retrieval = RetrievalConfig(
                    name="naive_raf", top_k=RETRIEVAL_TOP_K,
                    context_length=c, prediction_length=h)
                algorithm_config = NaiveRafConfig(step_size=RETRIEVAL_STEP_SIZE)
            elif algorithm == "random_retrieval":
                retrieval = RetrievalConfig(
                    name="random_retrieval", top_k=RETRIEVAL_TOP_K,
                    context_length=c, prediction_length=h)
                algorithm_config = RandomRetrievalConfig(seed=42,
                                                         step_size=RETRIEVAL_STEP_SIZE)
            else:
                raise ValueError(f"未支持算法: {algorithm}（cnn/transformer 经 "
                                 f"--algorithms 追加，需 TODO B checkpoint）")

            if head:
                retrieval.marker_head_len, retrieval.marker_head_value = head
            if tail:
                retrieval.marker_tail_len, retrieval.marker_tail_value = tail

            units.append(UnitConfig(
                data=DataConfig(
                    dataset_name=ds_name, hf_repo=DATASET_SPECS[ds_name]["hf_repo"],
                    context_length=c, prediction_length=h,
                    freq=DATASET_SPECS[ds_name]["freq"],
                    split_method=SPLIT_METHOD, split_ratios=SPLIT_RATIOS,
                    split_seed=SPLIT_SEED),
                chronos=ChronosConfig(
                    model_id=MODELS[0], torch_dtype=TORCH_DTYPE,
                    num_samples=NUM_SAMPLES, temperature=TEMPERATURE,
                    top_k=CHRONOS_TOP_K, top_p=TOP_P, sampling_seed=SAMPLING_SEED),
                retrieval=retrieval,
                result_path=results_root,          # 分级根目录（layout 解算叶子）
                algorithm=algorithm_config,
                evaluation=EvaluationConfig(max_test=0,
                                            predict_batch_size=PREDICT_BATCH_SIZE),
            ))
    return units


def build_units(results_root):
    units = []
    for ds_name, cells in CELLS.items():
        for c, h in cells:
            units.extend(_arm_units(ds_name, c, h, results_root))
    return units


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _arm_of(rec):
    """记录 → arm_id（按 marker 四字段反查 ARMS 表；未知组合 → None）。"""
    r = rec.get("config", {}).get("retrieval", {})
    key = (r.get("marker_head_len"), r.get("marker_head_value"),
           r.get("marker_tail_len"), r.get("marker_tail_value"))
    for arm_id, head, tail, _n in ARMS:
        want_head = tuple(head) if head else (None, None)
        want_tail = tuple(tail) if tail else (None, None)
        if (key[0], key[1]) == want_head and (key[2], key[3]) == want_tail:
            return arm_id
    return None


def summarize(records, results_root):
    """按（数据集/格/算法/臂）聚合 → Δ% 表 + 机制门检查 + CSV。"""
    scope = {(ds, c, h) for ds, cells in CELLS.items() for c, h in cells}
    cells_rec = []
    for rec in records:
        cfg = rec.get("config", {})
        data = cfg.get("data", {})
        key = (data.get("dataset_name"), data.get("context_length"),
               data.get("prediction_length"))
        if key not in scope or cfg.get("chronos", {}).get("model_id") not in MODELS:
            continue
        if rec.get("retrieval_method") not in BASELINE_ALGORITHMS:
            continue
        cells_rec.append(rec)

    # 基线（arm=none）按 (ds,C,H,model,algo) 建索引
    baseline = {}
    for rec in cells_rec:
        if _arm_of(rec) == "none":
            k = (rec["dataset"], rec["config"]["data"]["context_length"],
                 rec["config"]["data"]["prediction_length"],
                 rec["config"]["chronos"]["model_id"], rec["retrieval_method"])
            baseline[k] = rec.get("metrics", {})

    rows, by_arm = [], defaultdict(list)
    for rec in cells_rec:
        cfg = rec.get("config", {})
        r = cfg.get("retrieval", {})
        arm_id = _arm_of(rec)
        metrics = rec.get("metrics", {})
        base = baseline.get((rec["dataset"], cfg["data"]["context_length"],
                             cfg["data"]["prediction_length"],
                             cfg["chronos"]["model_id"], rec["retrieval_method"]))
        hl = r.get("marker_head_len") or 0
        tl = r.get("marker_tail_len") or 0
        hv = _visible(r.get("marker_head_value"), hl) if hl else 0
        tv = _visible(r.get("marker_tail_value"), tl) if tl else 0
        n_real = 2 * cfg["data"]["context_length"] + cfg["data"]["prediction_length"]
        dilution = n_real / (n_real + hv * 2 + tv)
        deltas = {}
        for m in METRICS:
            deltas[m] = None
            if base and _finite(metrics.get(m)) and _finite(base.get(m)) and base[m] != 0:
                deltas[m] = (metrics[m] - base[m]) / abs(base[m]) * 100
        rows.append({
            "dataset": rec["dataset"], "C": cfg["data"]["context_length"],
            "H": cfg["data"]["prediction_length"],
            "model": cfg["chronos"]["model_id"].split("/")[-1],
            "algorithm": rec["retrieval_method"], "arm": arm_id,
            "head": f"{r.get('marker_head_len')}x{r.get('marker_head_value')}" if hl else "",
            "tail": f"{r.get('marker_tail_len')}x{r.get('marker_tail_value')}" if tl else "",
            "n_slices": len(rec.get("slice_results") or []),
            "dilution": round(dilution, 4),
            **{m: metrics.get(m) for m in METRICS},
            **{f"d{m}_pct": deltas[m] for m in METRICS},
        })
        if arm_id and deltas.get("MASE") is not None:
            by_arm[(rec["dataset"], rec["retrieval_method"], arm_id)].append(
                (deltas["MASE"], deltas["wQL"], deltas["MAE"]))

    # 机制门：tail_nan1 vs 基线应 ≈ 0
    gate = [v for (ds, algo, arm), vals in by_arm.items() if arm == "tail_nan1"
            for v in vals if v[0] is not None]
    if gate:
        mean_d = sum(v[0] for v in gate) / len(gate)
        verdict = "PASS" if abs(mean_d) < 0.5 else "FAIL（先查机制，勿解读其余臂）"
        print(f"\n[机制门] tail_nan1 vs 基线：{len(gate)} 格 MASE 平均 Δ = "
              f"{mean_d:+.3f}% → {verdict}")
    else:
        print("\n[机制门] tail_nan1 无可用格（未跑或基线缺失）")

    print(f"\n{'dataset':<18}{'algo':<18}{'arm':<14}"
          f"{'dMASE%':>9}{'dwQL%':>9}{'dMAE%':>9}   （臂内跨格均值）")
    for (ds, algo, arm), vals in sorted(by_arm.items(), key=str):
        cols = []
        for i, m in enumerate(METRICS):
            vs = [v[i] for v in vals if v[i] is not None]
            cols.append(f"{sum(vs)/len(vs):>9.2f}" if vs else f"{'—':>9}")
        print(f"{ds:<18}{algo:<18}{arm:<14}{cols[0]}{cols[1]}{cols[2]}")

    csv_path = Path(results_root) / "marker_ablation_summary.csv"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n汇总表: {csv_path}（{len(rows)} 行）")
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="段间标记消融（TODO C 正式口径：21 marker 臂 × 2 检索算法 × 4 格）")
    parser.add_argument("--results-root", default=DEFAULT_RESULTS_ROOT,
                        help="分级 result 根目录（与主线同 root → 基线臂判重命中）")
    parser.add_argument("--device", default=None, help="单设备（如 cuda:2）")
    parser.add_argument("--devices", default=None,
                        help="多设备逗号分隔（如 cuda:2,cuda:5——多卡并行执行拓扑）")
    parser.add_argument("--algorithms", default="naive_raf,random_retrieval",
                        help="marker 臂算法（追加 cnn/transformer 需 TODO B checkpoint）")
    parser.add_argument("--force-rerun", action="store_true",
                        help="命中判重仍强制重跑（追加记录）")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印单元矩阵与臂表，不执行")
    args = parser.parse_args()

    marker_algos = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    global MARKER_ALGORITHMS
    MARKER_ALGORITHMS = marker_algos

    results_root = str(REPO_ROOT / args.results_root) if not Path(args.results_root).is_absolute() \
        else args.results_root

    print("===== 臂集 =====")
    for arm_id, head, tail, note in ARMS:
        h = f"{head[0]}x{head[1]}" if head else "—"
        t = f"{tail[0]}x{tail[1]}" if tail else "—"
        print(f"  {arm_id:<14} head={h:<12} tail={t:<12} {note}")
    print(f"算法：marker 臂 = {marker_algos}；基线参照 = {BASELINE_ALGORITHMS}")

    units = build_units(results_root)
    print(f"\n单元矩阵：{len(units)} 单元"
          f"（{len(CELLS)} 数据集 × {sum(len(v) for v in CELLS.values())} 格 × "
          f"{len(ARMS)} 臂 × 算法分派；判重自带——基线臂命中主线记录则跳过）")
    if args.dry_run:
        print("[dry-run] 不执行")
        return

    from rag_tsfm.experiment.manager import ExperimentManager   # torch 链（延迟导入）

    if args.devices:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
        system_config = SystemConfig(devices=devices)
    else:
        system_config = SystemConfig(chronos_device=args.device or "cuda:0")
    logger.info(f"执行拓扑: {system_config.devices or [system_config.chronos_device]}")

    manager = ExperimentManager(units, system_config)
    manager.run(skip=not args.force_rerun)

    print("\n===== 消融汇总 =====")
    summarize(layout.load_records(results_root), results_root)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    main()
