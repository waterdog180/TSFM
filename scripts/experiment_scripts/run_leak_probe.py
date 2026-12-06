# scripts/experiment_scripts/run_leak_probe.py
"""
run_leak_probe.py —— 自泄露神谕探针（检索增强信道容量上界）
============================================================

【定位（分支实验 2026-12-05）】诊断探针轮：leak_self 臂把查询自身 C+H
  窗口（上下文 ⊕ 真值未来）塞进标准命中槽位——主动数据泄露，测"参考
  通道的信道容量"：
  - leak_self ≈ no_retrieval：参考槽位死信道（连完美参考都无法兑现），
    问题出在组装/模型侧，检索算法研究前提不成立；
  - leak_self ≪ no_retrieval：差值 = 检索增益的机制上界，研究有意义。
阶梯归因：no_retrieval → random → naive_raf → leak_self。前几臂若主结果
  树已有同身份记录（同 C/H/口径）则判重自动跳过，直接进阶梯汇总——
  探针通常只需新跑 leak_self 单元（每单元秒级）。

【纪律】探针结果不混入主结果表（身份牌 retrieval.name='leak_self' 天然
  可过滤）；泄露走标准 assemble 路径（归一化/对齐/标记与真实命中逐位
  同构）；MASE 趋零会打爆对数坐标图（可视化注意）。

【marker 配对】--scheme 缺省 none（marker 全 None，配 base 模型或
  none 方案微调权重）；探测 marker 训练权重时传对应方案名（SCHEMES 表
  内联复制自 run_chronos_finetune.py，scripts 独立纪律：改动须人工
  对照该表与 run_marker_ablation.ARMS）。

【运行】
  python scripts/experiment_scripts/run_leak_probe.py --dry-run
  python scripts/experiment_scripts/run_leak_probe.py --devices cuda:0,cuda:1
  python scripts/experiment_scripts/run_leak_probe.py --summary-only
  # 完整阶梯（含 naive_raf，库现嵌 ~4s/单元）：
  python scripts/experiment_scripts/run_leak_probe.py \
      --arms no_retrieval,random_retrieval,naive_raf,leak_self \
      --num-rolls 8
"""

import argparse
import csv
import json
import logging
import math
import os
import sys
from pathlib import Path

# 离线环境直用本地 HF 缓存（2026-12-04 性能修复，同 run_chronos_finetune）：
# 机器无外网时 load_dataset / from_pretrained 每次先等 hub 超时再回落缓存。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for _p in (str(REPO_ROOT),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rag_tsfm.config import (
    UnitConfig, DataConfig, ChronosConfig, RetrievalConfig,
    EvaluationConfig, SystemConfig,
)
from rag_tsfm.experiment.manager import ExperimentManager
from rag_tsfm.retrieval.algorithm.random import RandomRetrievalConfig
from rag_tsfm.retrieval.algorithm.naive_raf import NaiveRafConfig

logger = logging.getLogger("run_leak_probe")

# ---------------------------------------------------------------------------
# 口径常量（内联复制——scripts 独立纪律，改动须人工对照来源锚点）
# ---------------------------------------------------------------------------
# marker 方案表（锚点：run_chronos_finetune.SCHEMES / run_chronos_finetune_eval.SCHEMES
# ——方案词汇同源，改动须同步）
SCHEMES = {
    "none":       (None, None,        None, None),
    "tail_nan1":  (None, None,        1, "nan"),
    "tail_zero1": (None, None,        1, "zero"),
    "tail_zero4": (None, None,        4, "zero"),
    "tail_fmax1": (None, None,        1, "float_max"),
    "head_zero1": (1, "zero",         None, None),
    "head_zero4": (4, "zero",         None, None),
}
# 阶梯臂（汇总按此顺序出表；cnn/transformer 需检索器训练产物，不在范围）
LADDER_ARMS = ("no_retrieval", "random_retrieval", "naive_raf", "leak_self")

DATASET = {"dataset_name": "ETTh", "hf_repo": "autogluon/chronos_datasets_extra",
           "freq": "H"}                        # 锚点：run_chronos_finetune.UNIVERSE
CELLS = [(50, 10), (100, 15), (150, 20)]       # 锚点：run_chronos_finetune.CELLS

# 评估口径（锚点：run_chronos_finetune_eval 同名常量——逐字对齐）
SPLIT_METHOD, SPLIT_RATIOS, SPLIT_SEED = "series", [0.7, 0.1, 0.2], 42
TORCH_DTYPE = "bfloat16"
NUM_SAMPLES, CHRONOS_TEMPERATURE = 20, 1.0
CHRONOS_TOP_K, TOP_P, SAMPLING_SEED = 50, 1.0, 42
RETRIEVAL_TOP_K = 1                            # 训练组装单参考 → 检索同口径
RETRIEVAL_STEP_SIZE = 1
RANDOM_SEED = 42
PREDICT_BATCH_SIZE = 64
LIB_BUILD_BATCH_SIZE = 1024
DEFAULT_RESULTS_ROOT = "results"


def build_probe_units(models: list, cells: list, arms: list, scheme: str,
                      num_rolls: int, max_test: int, torch_dtype: str,
                      results_root: str) -> list:
    """模型 × 几何格 × 臂 → UnitConfig（阶梯探针矩阵）。

    leak_self 与 no_retrieval 无算法配置（algorithm=None）；random /
    naive_raf 走标准检索口径（top_k=1、Cr/Hr=C/H、step_size=1）。marker
    字段按 --scheme 注入（none=全 None；no_retrieval 禁携 marker）。
    每单元**新建** RetrievalConfig（严禁跨格共享可变字段）。"""
    if scheme not in SCHEMES:
        raise ValueError(f"未知方案 '{scheme}'（支持: {sorted(SCHEMES)}）")
    head_len, head_mode, tail_len, tail_mode = SCHEMES[scheme]
    units = []
    for model_id in models:
        for arm in arms:
            if arm not in LADDER_ARMS:
                raise ValueError(f"未知探针臂 '{arm}'（阶梯支持: {LADDER_ARMS}；"
                                 f"cnn/transformer 需检索器训练产物，不在范围）")
            if arm == "no_retrieval" and scheme != "none":
                raise ValueError(
                    f"no_retrieval 臂不携带 marker（工厂 fail-loud）——"
                    f"仅 scheme=none 可配，当前 --scheme={scheme}")
            for (c, h) in cells:
                if arm == "no_retrieval":
                    retrieval = RetrievalConfig(name="no_retrieval")
                    algorithm = None
                elif arm == "leak_self":
                    retrieval = RetrievalConfig(
                        name="leak_self", top_k=None,
                        context_length=c, prediction_length=h,   # Cr/Hr = C/H（几何校验要求）
                        marker_head_len=head_len, marker_head_value=head_mode,
                        marker_tail_len=tail_len, marker_tail_value=tail_mode,
                    )
                    algorithm = None
                else:
                    retrieval = RetrievalConfig(
                        name=arm, top_k=RETRIEVAL_TOP_K,
                        context_length=c, prediction_length=h,
                        marker_head_len=head_len, marker_head_value=head_mode,
                        marker_tail_len=tail_len, marker_tail_value=tail_mode,
                    )
                    if arm == "random_retrieval":
                        algorithm = RandomRetrievalConfig(
                            seed=RANDOM_SEED, step_size=RETRIEVAL_STEP_SIZE)
                    else:
                        algorithm = NaiveRafConfig(step_size=RETRIEVAL_STEP_SIZE)
                units.append(UnitConfig(
                    data=DataConfig(
                        dataset_name=DATASET["dataset_name"],
                        hf_repo=DATASET["hf_repo"],
                        context_length=c, prediction_length=h,
                        freq=DATASET["freq"],
                        split_method=SPLIT_METHOD, split_ratios=SPLIT_RATIOS,
                        split_seed=SPLIT_SEED,
                    ),
                    chronos=ChronosConfig(
                        model_id=model_id, torch_dtype=torch_dtype,
                        num_samples=NUM_SAMPLES, temperature=CHRONOS_TEMPERATURE,
                        top_k=CHRONOS_TOP_K, top_p=TOP_P,
                        sampling_seed=SAMPLING_SEED,
                    ),
                    retrieval=retrieval,
                    result_path=results_root,
                    algorithm=algorithm,
                    evaluation=EvaluationConfig(
                        max_test=max_test, predict_batch_size=PREDICT_BATCH_SIZE,
                        num_rolls=num_rolls, distance=None,
                    ),
                ))
    return units


def _mean_of(metrics: dict, name: str):
    """run_unit metrics 取值：真机口径 = 标量；诊断字典旧格式兼容直取 mean。
    缺/非有限 → None（表格空白）。"""
    v = (metrics or {}).get(name)
    if isinstance(v, dict):
        v = v.get("mean")
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v) else None


def _short_model(model_id: str) -> str:
    """显示名：registry 引用取 rel 叶名，base 取尾段。"""
    if model_id.startswith("registry:"):
        return model_id.split("|", 1)[1]
    return model_id.rsplit("/", 1)[-1]


def summarize_ladder(records: list, models: set, cells: list, arms: list,
                     num_rolls: int) -> None:
    """阶梯汇总表（MASE/WQL/MAE 越低越好）+ 信道增益派生行。

    过滤：model_id ∈ models、(C, H) ∈ cells、arm ∈ arms、
    num_rolls 一致（避免混入不同滚动口径的旧记录）。"""
    groups = {}
    for rec in records:
        mid = rec.get("model_id")
        if models is not None and mid not in models:
            continue
        cfg = rec.get("config") or {}
        dc = cfg.get("data") or {}
        rc = cfg.get("retrieval") or {}
        ec = cfg.get("evaluation") or {}
        if (dc.get("context_length"), dc.get("prediction_length")) not in cells:
            continue
        if rc.get("name") not in arms:
            continue
        if ec.get("num_rolls", 1) != num_rolls:
            continue
        key = (mid, dc.get("context_length"), dc.get("prediction_length"),
               rc.get("name"))
        g = groups.setdefault(key, [])
        g.append({"MASE": _mean_of(rec.get("metrics"), "MASE"),
                  "wQL": _mean_of(rec.get("metrics"), "wQL"),
                  "MAE": _mean_of(rec.get("metrics"), "MAE"),
                  "n_slices": len(rec.get("slice_results") or [])})

    def _fmt(v):
        if v is None:
            return "—"
        return f"{v:.4g}" if isinstance(v, (int, float)) and 1e-4 < abs(v) < 1e6 \
            else f"{v:.3e}"

    rows = []
    print(f"\n{'=' * 100}\n自泄露神谕阶梯（MASE / wQL / MAE，越低越好；"
          f"num_rolls={num_rolls}）")
    print(f"{'model':<44}{'C':>5}{'H':>4}{'arm':<18}"
          f"{'MASE':>12}{'wQL':>12}{'MAE':>12}{'n':>6}")
    arm_order = {a: i for i, a in enumerate(LADDER_ARMS)}
    for (mid, c, h, arm), recs in sorted(
            groups.items(),
            key=lambda kv: (kv[0][0], kv[0][1], kv[0][2],
                            arm_order.get(kv[0][3], 99))):
        m = recs[0]
        print(f"{_short_model(mid):<44}{c:>5}{h:>4}{arm:<18}"
              f"{_fmt(m['MASE']):>12}{_fmt(m['wQL']):>12}{_fmt(m['MAE']):>12}"
              f"{m['n_slices']:>6}")
        rows.append({"model_id": mid, "C": c, "H": h, "arm": arm,
                     "MASE": m["MASE"], "wQL": m["wQL"], "MAE": m["MAE"],
                     "n_slices": m["n_slices"], "n_records": len(recs)})
    if not rows:
        print("（无记录——先执行探针或放宽过滤）")
        return

    # 信道增益派生：每 (model, C, H) 若 no_retrieval 与 leak_self 齐备，
    # 报相对改善 (no_ret − leak)/no_ret——正且大 = 信道通、上界高；
    # ≈0 = 死信道（检索算法研究前提不成立的信号）。
    by_cell = {}
    for r in rows:
        by_cell.setdefault((r["model_id"], r["C"], r["H"]), {})[r["arm"]] = r
    print(f"{'-' * 100}\n信道增益派生（(no_retrieval − leak_self)/no_retrieval，"
          f"按 MASE）：")
    derived = []
    for (mid, c, h), arms_map in sorted(by_cell.items()):
        no_ret = arms_map.get("no_retrieval")
        leak = arms_map.get("leak_self")
        if not no_ret or not leak:
            continue
        if no_ret["MASE"] is None or leak["MASE"] is None or no_ret["MASE"] == 0:
            continue
        gain = (no_ret["MASE"] - leak["MASE"]) / no_ret["MASE"]
        verdict = ("死信道信号（≈0）" if gain < 0.05 else
                   "弱信道" if gain < 0.3 else
                   "可用信道" if gain < 0.7 else "高容量信道")
        print(f"  {_short_model(mid):<44} C{c:<4} H{h:<4} "
              f"gain={gain:+.1%}  → {verdict}")
        derived.append({"model_id": mid, "C": c, "H": h, "channel_gain": gain})

    out = Path(DEFAULT_RESULTS_ROOT) / "leak_probe_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    if derived:
        with open(Path(DEFAULT_RESULTS_ROOT) / "leak_probe_channel_gain.csv",
                  "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(derived[0].keys()))
            writer.writeheader()
            writer.writerows(derived)
    print(f"{'=' * 100}\n汇总已写入: {out}"
          + ("（含 leak_probe_channel_gain.csv）" if derived else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description="自泄露神谕探针（信道容量上界）")
    ap.add_argument("--models", default="amazon/chronos-t5-tiny",
                    help="逗号分隔 model_id（base 名或 registry:… 引用微调产物）")
    ap.add_argument("--devices", default="cuda:0",
                    help="逗号分隔设备（每设备一个 worker）")
    ap.add_argument("--arms", default="no_retrieval,leak_self",
                    help="逗号分隔探针臂（阶梯: no_retrieval/random_retrieval/"
                         "naive_raf/leak_self）")
    ap.add_argument("--cells", default=",".join(f"{c}:{h}" for c, h in CELLS),
                    help="逗号分隔 C:H 几何格")
    ap.add_argument("--scheme", default="none",
                    help=f"marker 方案（{sorted(SCHEMES)}；none=不插标记）")
    ap.add_argument("--num-rolls", type=int, default=1,
                    help="每测试序列滚动窗口数（1 = 论文口径；建议 8 提升功效）")
    ap.add_argument("--max-test", type=int, default=0,
                    help="每单元测试切片上限（0 = 全量）")
    ap.add_argument("--results-root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--torch-dtype", default=TORCH_DTYPE)
    ap.add_argument("--force-rerun", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印单元矩阵，不执行")
    ap.add_argument("--summary-only", action="store_true",
                    help="跳过执行，只对本根已落盘记录重出阶梯汇总")
    args = ap.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    cells = [tuple(int(x) for x in item.split(":")) for item in
             args.cells.split(",") if item.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]

    if args.summary_only:
        records = []
        for fp in sorted(Path(args.results_root).glob("*/*/*/units.json")):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
            except Exception as e:
                logger.warning(f"跳过损坏结果文件 {fp}: {e}")
                continue
            records.extend(r for r in data if isinstance(r, dict))
        summarize_ladder(records, set(models), cells, arms, args.num_rolls)
        return

    units = build_probe_units(models, cells, arms, args.scheme,
                              args.num_rolls, args.max_test,
                              args.torch_dtype, args.results_root)
    logger.info(f"探针矩阵: {len(units)} 单元（{len(models)} 模型 × {cells} 格 × "
                f"{arms} 臂；scheme={args.scheme}，num_rolls={args.num_rolls}，"
                f"dtype={args.torch_dtype}）")
    for i, unit in enumerate(units):
        if i < 8 or i == len(units) - 1:
            logger.info(f"  [{i}] {unit.chronos.model_id} "
                        f"arm={unit.retrieval.name} "
                        f"C={unit.data.context_length} H={unit.data.prediction_length}")
    if len(units) > 9:
        logger.info(f"  …（共 {len(units)} 单元）")
    if args.dry_run:
        print("--dry-run：矩阵打印完毕，未执行")
        return

    system_config = SystemConfig(
        devices=devices, chronos_device=devices[0],
        lib_build_batch_size=LIB_BUILD_BATCH_SIZE,
    )
    logger.info(f"系统参数: devices={system_config.devices}, "
                f"lib_build_batch_size={system_config.lib_build_batch_size}")
    manager = ExperimentManager(units, system_config)
    manager.run(skip=not args.force_rerun)

    records = []
    for fp in sorted(Path(args.results_root).glob("*/*/*/units.json")):
        data = json.loads(fp.read_text(encoding="utf-8"))
        records.extend(r for r in data if isinstance(r, dict))
    summarize_ladder(records, set(models), cells, arms, args.num_rolls)


if __name__ == "__main__":
    main()
