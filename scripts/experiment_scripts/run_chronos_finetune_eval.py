# scripts/experiment_scripts/run_chronos_finetune_eval.py
"""
run_chronos_finetune_eval.py —— 微调权重 × run_unit 评估轮（正式口径）
======================================================================

【定位（本轮要求：实际运行 run_unit，而非验收）】把微调产物作为 Chronos
  基底送入**现有 run_unit 评估流程**：磁盘发现产物 → registry 引用填入
  UnitConfig.chronos.model_id → 现有 ExperimentManager 批量执行（判重/
  建库/检索/组装/预测/评估/落盘全链复用，零新评估代码）→ 汇总表。

【marker 配对纪律】微调权重学的是"特定 marker 方案下的增强上下文"——
  评估单元的检索 marker 字段必须与产物训练方案**逐字配对**（SCHEMES 表
  内联复制自 run_chronos_finetune.py，scripts 独立纪律：改动须人工对照
  该表与 run_marker_ablation.ARMS）。no_retrieval 臂不携带 marker（工厂
  fail-loud）——仅 scheme=none 产物可配（none 权重本就无标记训练）。

【检索口径与训练分布对齐】Cr/Hr = C/H（训练样本几何）、top_k=1（训练
  组装单参考）、step_size=1——评估单元与训练样本流的几何/参考数逐字
  一致，"训练分布=推理分布"纪律的评估侧落实。cnn/transformer 臂需检索
  器训练产物，不在本轮范围（传入 fail-loud）。

【产物发现】磁盘发现制（meta.json 判定完成）——支持部分训练后的子集
  评估；--summary-only 可对已跑批量重出汇总表。

【判重幂等】ExperimentManager 按 UnitConfig 身份牌判重：已落盘记录自动
  跳过（续跑安全）；--force-rerun 强制重跑。

【运行】
  python scripts/experiment_scripts/run_chronos_finetune_eval.py --dry-run
  python scripts/experiment_scripts/run_chronos_finetune_eval.py \
      --devices cuda:0,cuda:1,cuda:6,cuda:7
  python scripts/experiment_scripts/run_chronos_finetune_eval.py \
      --summary-only
  # 常用过滤：--scopes decoder_only --schemes tail_zero1,none --arms random_retrieval
"""

import argparse
import csv
import json
import logging
import math
import os
import sys
from pathlib import Path

# 离线环境直用本地 HF 缓存（2026-12-04 性能修复）：机器无外网时
# load_dataset / from_pretrained 每次先等 hub 超时再回落缓存——训练日志
# 实测 ~4.4 分钟/worker 纯等待。setdefault 不覆盖用户显式设置；需下载
# 新模型/数据集时临时 unset。spawn 子进程继承父进程环境变量。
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

logger = logging.getLogger("run_chronos_finetune_eval")

# ---------------------------------------------------------------------------
# 口径常量（内联复制——scripts 独立纪律，改动须人工对照来源锚点）
# ---------------------------------------------------------------------------
# marker 方案表（锚点：run_chronos_finetune.SCHEMES / run_marker_ablation.ARMS
# ——方案词汇三处同源，改动须三处人工同步）
SCHEMES = {
    "none":       (None, None,        None, None),
    "tail_nan1":  (None, None,        1, "nan"),        # 隐形标记（机制对照）
    "tail_zero1": (None, None,        1, "zero"),       # junction 薄
    "tail_zero4": (None, None,        4, "zero"),       # junction 厚
    "tail_fmax1": (None, None,        1, "float_max"),  # 对抗性负对照
    "head_zero1": (1, "zero",         None, None),      # 起点标记薄
    "head_zero4": (4, "zero",         None, None),      # 起点标记厚
}
MARKER_ARMS = ("random_retrieval", "naive_raf")   # 携带 marker 的臂（工厂口径）
SCOPES = ("bias_layernorm", "decoder_only", "full")  # scope 内联副本（锚点：
                                                   # chronos_adapt.config.TUNABLE_SCOPES）
NO_RETRIEVAL_SCHEMES = {"none"}                    # 无标记臂只允许 none 权重

FT_DATASET = {"dataset_name": "ETTh", "hf_repo": "autogluon/chronos_datasets_extra",
              "freq": "H"}                        # 锚点：run_chronos_finetune.UNIVERSE
FT_CELLS = [(50, 10), (100, 15), (150, 20)]        # 锚点：run_chronos_finetune.CELLS

# 评估口径（锚点：run_rag_experiment 同名常量——论文口径逐字对齐）
SPLIT_METHOD, SPLIT_RATIOS, SPLIT_SEED = "series", [0.7, 0.1, 0.2], 42
TORCH_DTYPE = "bfloat16"                           # 评估加载精度（GPU 评估主线口径）
NUM_SAMPLES, CHRONOS_TEMPERATURE = 20, 1.0
CHRONOS_TOP_K, TOP_P, SAMPLING_SEED = 50, 1.0, 42
RETRIEVAL_TOP_K = 1                                # 训练组装单参考 → 评估同口径
RETRIEVAL_STEP_SIZE = 1
RANDOM_SEED = 42
PREDICT_BATCH_SIZE = 64
LIB_BUILD_BATCH_SIZE = 1024   # 建库微批（2026-12-04 性能：256→1024——tiny 模型
                             # kernel-launch-bound，增大微批提吞吐；嵌入逐行
                             # 独立、批分组不改变任何数值，显存 ~158MB）
DEFAULT_RESULTS_ROOT = "results"
DEFAULT_CHECKPOINTS_ROOT = "checkpoints"


def build_eval_units(products: list, results_root: str, cells: list,
                     arms: list, max_test: int, torch_dtype: str) -> list:
    """产物 × 几何格 × 臂 → UnitConfig（marker 配对 + registry 引用）。

    products = [rel, ...]（磁盘发现的产物相对逻辑名）；meta 读取由调用方
    完成后传入条目 dict（rel + identity 字段 + registry_id），本函数只做
    单元构造与配对校验。"""
    units = []
    for prod in products:
        scheme = prod["scheme"]
        if scheme not in SCHEMES:
            raise ValueError(
                f"产物 {prod['rel']} 的训练方案 '{scheme}' 不在 SCHEMES 表——"
                f"方案表漂移（三处锚点须人工同步）")
        head_len, head_mode, tail_len, tail_mode = SCHEMES[scheme]
        for arm in arms:
            if arm in ("cnn", "transformer"):
                raise ValueError(
                    f"可学习臂 '{arm}' 不在微调评估范围（需检索器训练产物）")
            if arm == "no_retrieval" and scheme not in NO_RETRIEVAL_SCHEMES:
                raise ValueError(
                    f"no_retrieval 臂不携带 marker（工厂 fail-loud）——"
                    f"仅 scheme=none 产物可配，产物 {prod['rel']} "
                    f"scheme={scheme}")
            if arm not in ("no_retrieval",) + MARKER_ARMS:
                raise ValueError(f"未知评估臂 '{arm}'（支持: no_retrieval + "
                                 f"{MARKER_ARMS}）")
            for (c, h) in cells:
                # 每单元**新建** RetrievalConfig（严禁跨格共享对象——
                # 可变字段会被后格覆盖，前格身份牌被污染）
                if arm == "no_retrieval":
                    retrieval = RetrievalConfig(name="no_retrieval")
                    algorithm = None
                else:
                    retrieval = RetrievalConfig(
                        name=arm, top_k=RETRIEVAL_TOP_K,
                        context_length=c, prediction_length=h,   # Cr/Hr = C/H（训练分布对齐）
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
                        dataset_name=FT_DATASET["dataset_name"],
                        hf_repo=FT_DATASET["hf_repo"],
                        context_length=c, prediction_length=h,
                        freq=FT_DATASET["freq"],
                        split_method=SPLIT_METHOD, split_ratios=SPLIT_RATIOS,
                        split_seed=SPLIT_SEED,
                    ),
                    chronos=ChronosConfig(
                        model_id=prod["registry_id"], torch_dtype=torch_dtype,
                        num_samples=NUM_SAMPLES, temperature=CHRONOS_TEMPERATURE,
                        top_k=CHRONOS_TOP_K, top_p=TOP_P,
                        sampling_seed=SAMPLING_SEED,
                    ),
                    retrieval=retrieval,
                    result_path=results_root,
                    algorithm=algorithm,
                    evaluation=EvaluationConfig(
                        max_test=max_test, predict_batch_size=PREDICT_BATCH_SIZE,
                        num_rolls=1, distance=None,
                    ),
                ))
    return units


def summarize_ft(records: list, registry_ids: set, results_root: str) -> None:
    """本批 registry 引用的记录 → (scheme, scope, C, H, arm) 分组对照表 +
    CSV（MASE/wQL/MAE 越低越好）。registry_ids=None = 不过滤（全表）。"""
    def _mean_of(metrics: dict, name: str):
        """run_unit metrics 取值：真机口径 = 标量（'MASE': 15.46——2026-12-04
        真机故障修正，此前误按 {"mean": ...} 字典解包）；诊断字典旧格式
        兼容直取 mean。缺/非有限 → None（表格空白）。"""
        v = (metrics or {}).get(name)
        if isinstance(v, dict):
            v = v.get("mean")
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) \
            and math.isfinite(v) else None

    groups = {}
    for rec in records:
        if not isinstance(rec, dict) or not rec.get("config"):
            continue                     # header/外来记录防御（无身份牌不进表）
        mid = rec.get("model_id", "")
        if not (mid.startswith("registry:") and "|finetune/" in mid):
            continue                     # 仅微调 registry 引用进表（基底/其它模型不入）
        if registry_ids is not None and mid not in registry_ids:
            continue
        cfg = rec.get("config", {})
        dc, rc = cfg.get("data", {}), cfg.get("retrieval", {})
        rel = mid.split("|", 1)[-1] if "|" in mid else mid
        leaf = Path(rel).name
        # scheme 名含下划线（tail_zero1）——按 SCHEMES 键最长前缀匹配切分
        #（leaf 格式 = <scheme>_<policy>_<scope>_s<seed>[_<variant>]）
        scheme = next(
            (sc for sc in sorted(SCHEMES, key=len, reverse=True)
             if leaf.startswith(sc + "_")), "?")
        # scope 从 registry leaf 解析（<scheme>_<policy>_<scope>_s<seed>…；
        # 三档名均含下划线——逐候选 "_<scope>_s" 分隔点切分，与
        # visualize_chronos_finetune_eval.parse_leaf 同法）
        scope = next((sc for sc in sorted(SCOPES, key=len, reverse=True)
                      if f"_{sc}_s" in leaf), "?")
        key = (scheme, scope, dc.get("context_length"),
               dc.get("prediction_length"), rc.get("name"))
        metrics = rec.get("metrics", {})
        n = len(rec.get("slice_results", [])) or rec.get("summary", {}).get("n", "?")
        g = groups.setdefault(key, [])
        g.append({"MASE": _mean_of(metrics, "MASE"),
                  "wQL": _mean_of(metrics, "wQL"),
                  "MAE": _mean_of(metrics, "MAE"),
                  "n_slices": n, "model_id": mid})
    def _fmt(v):
        return f"{v:.4f}" if isinstance(v, (int, float)) else "—"

    rows = []
    print(f"\n{'=' * 108}\n微调评估汇总（MASE / wQL / MAE，越低越好；组内多记录取首条）")
    print(f"{'scheme':<12}{'scope':<16}{'C':>6}{'H':>6}{'arm':<20}"
          f"{'MASE':>12}{'wQL':>12}{'MAE':>12}{'n':>8}")
    for (scheme, scope, c, h, arm), recs in sorted(groups.items(),
                                                    key=lambda kv: str(kv[0])):
        m = recs[0]
        print(f"{scheme:<12}{scope:<16}{c:>6}{h:>6}{arm:<20}"
              f"{_fmt(m['MASE']):>12}{_fmt(m['wQL']):>12}{_fmt(m['MAE']):>12}"
              f"{m['n_slices']:>8}")
        rows.append({"scheme": scheme, "scope": scope, "C": c, "H": h,
                     "arm": arm, "MASE": m["MASE"], "wQL": m["wQL"],
                     "MAE": m["MAE"], "n_slices": m["n_slices"],
                     "n_records": len(recs), "model_id": m["model_id"]})
    if not rows:
        print("（无记录——先执行评估或放宽过滤）")
        return
    out = Path(results_root) / "finetune_eval_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'=' * 88}\n汇总已写入: {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="微调权重 × run_unit 评估轮")
    ap.add_argument("--checkpoints-root", default=DEFAULT_CHECKPOINTS_ROOT)
    ap.add_argument("--results-root", default=DEFAULT_RESULTS_ROOT,
                    help="评估结果根（layout 分级落盘）")
    ap.add_argument("--devices", default="cuda:0",
                    help="逗号分隔设备（每设备一个 worker；评估轮同样作业级并行）")
    ap.add_argument("--arms", default="random_retrieval,naive_raf",
                    help="逗号分隔评估臂（random_retrieval/naive_raf/no_retrieval"
                         "；cnn/transformer 不在本轮范围）")
    ap.add_argument("--cells", default=",".join(f"{c}:{h}" for c, h in FT_CELLS),
                    help="逗号分隔 C:H 几何格（缺省 = 训练三格）")
    ap.add_argument("--schemes", default="",
                    help="逗号分隔方案过滤（缺省全部 7 档）")
    ap.add_argument("--scopes", default="",
                    help="逗号分隔参数范围过滤（如 decoder_only；缺省全部）")
    ap.add_argument("--filter", default="",
                    help="产物 rel 子串过滤")
    ap.add_argument("--limit-products", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=0,
                    help="每单元测试切片上限（0 = 全量；调参用小值）")
    ap.add_argument("--torch-dtype", default=TORCH_DTYPE)
    ap.add_argument("--force-rerun", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印单元矩阵，不执行")
    ap.add_argument("--summary-only", action="store_true",
                    help="跳过执行，只对本根已落盘记录重出汇总")
    args = ap.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    cells = [tuple(int(x) for x in item.split(":")) for item in
             args.cells.split(",") if item.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    schemes_f = {s.strip() for s in args.schemes.split(",") if s.strip()}
    scopes_f = {s.strip() for s in args.scopes.split(",") if s.strip()}
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]

    from rag_tsfm.models.registry import is_registry_model_id
    from rag_tsfm.result import layout
    from rag_tsfm.training.chronos_adapt.store import registry_model_id_from_parts
    from run_chronos_finetune_infer_check import _discover_products

    if args.summary_only:
        records = []
        for fp in sorted(Path(args.results_root).glob("*/*/*/units.json")):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
            except Exception as e:
                logger.warning(f"跳过损坏结果文件 {fp}: {e}")
                continue
            records.extend(r for r in data if isinstance(r, dict)
                           and not layout.is_header(r))
        summarize_ft(records, None, args.results_root)
        return

    rels = _discover_products(args.checkpoints_root, args.filter,
                              args.limit_products)
    products = []
    for rel in rels:
        meta = json.loads((Path(args.checkpoints_root) / rel / "meta.json")
                          .read_text(encoding="utf-8"))
        cfg = meta["identity"]["config"]
        if schemes_f and cfg["marker_scheme_id"] not in schemes_f:
            continue
        if scopes_f and cfg["tunable_scope"] not in scopes_f:
            continue
        products.append({
            "rel": rel, "scheme": cfg["marker_scheme_id"],
            "scope": cfg["tunable_scope"], "policy": cfg["reference_policy"],
            "registry_id": registry_model_id_from_parts(
                cfg["base_model_id"], rel),
        })
    assert all(is_registry_model_id(p["registry_id"]) for p in products)
    units = build_eval_units(products, str(args.results_root), cells, arms,
                             args.max_test, args.torch_dtype)
    logger.info(f"评估矩阵: {len(units)} 单元（{len(products)} 产物 × {cells} 格 × "
                f"{arms} 臂；marker 配对，max_test={args.max_test}，"
                f"dtype={args.torch_dtype}）")
    for i, unit in enumerate(units):
        if i < 8 or i == len(units) - 1:
            logger.info(f"  [{i}] {unit.chronos.model_id} "
                        f"arm={unit.retrieval.name} "
                        f"C={unit.data.context_length} H={unit.data.prediction_length}")
    if len(units) > 9:
        logger.info(f"  …（共 {len(units)} 单元）")
    if args.dry_run:
        print("--dry-run：矩阵打印完毕，未执行评估")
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
        records.extend(r for r in data if isinstance(r, dict)
                       and not layout.is_header(r))
    summarize_ft(records, {p["registry_id"] for p in products},
                 args.results_root)


if __name__ == "__main__":
    main()
