# scripts/test_scripts/run_split_mode_comparison.py
"""ETTh 划分方式对比实验（不同 C/H × series vs temporal）——实验入口
==========================================================================

【动机（2026-11-22）】主线论文矩阵的唯一划分口径是 series（按序列整条
随机拆分，镜像原仓库）；时间轴划分（temporal，序列内前中后）在 data 子包
已完整适配（_split_by_temporal：C+H 最小配额可行性 fail-loud、round 边界
口径、无跨段时间泄漏）。本脚本在 ETTh 上以受控变量方式，在**完整 B1
C/H 网格**上对比两种划分：
    {series, temporal} × {mini, base} × {no_retrieval, naive_raf}
      × C{50,75,100,150} × H{10,15,20} = 96 单元（默认全网格；
    --c-grid/--h-grid 可缩规模）。其余口径与主线零样本矩阵逐项一致。

【两种划分的语义差异（解读结果时必读）】
  - series：测试 = 未见过整条变量列（ETTh 的 1-2 个列），库 = 其余列的
    全时间轴（含与查询同期兄弟列的窗口）——测"跨变量泛化 + 同期参照"；
  - temporal：测试 = 每列最后 20%，库 = 每列前 70%（严格过去）——标准
    时序基准协议（Informer/Chronos 口径），测"同变量历史检索"语义；
  - 切片数差异：series 模式每个 (C,H) 仅 1-2 个测试切片，temporal 模式
    7 个——temporal 侧统计功效更高，结论解读时应以其为主。

【可比性锚点】series 模式单元与主线 zeroshot.json 中 (ETTh, 同 C, 同 H)
单元同种子同数据同口径（仅 result_path 不同）——其指标应与主线记录
一致，可作为本脚本正确性的回归锚点。

【身份牌】split_method 进入 DataConfig → asdict 快照，划分 × C × H 全部
进身份互斥判重；历史 C=100/H=10 单元与本网格中的同名单元身份相同，
重跑自动 skip（--force-rerun 强制追加）。

【运行】（前置：pip install -e . 完成可编辑安装；导入走 rag_tsfm 包）
  python scripts/test_scripts/run_split_mode_comparison.py --device cuda:2
  # 可选：--c-grid 50,75,100,150  --h-grid 10,15,20
  #       --models mini,base  --force-rerun  --result-file <路径>
【预计耗时】默认 96 单元：mini 侧快（~1-2 分钟/单元），base 侧约 3-5
分钟/单元（库 ~1 万窗口嵌入占大头），全程约 3.5-5 小时（单卡）。
"""

import argparse
import csv
import json
import logging
from collections import defaultdict
from pathlib import Path

from rag_tsfm.config import (
    UnitConfig, DataConfig, ChronosConfig, RetrievalConfig,
    EvaluationConfig, SystemConfig,
)
from rag_tsfm.experiment.manager import ExperimentManager
from rag_tsfm.retrieval.algorithm.no_retrieval import NO_RETRIEVAL_NAME
from rag_tsfm.retrieval.algorithm.naive_raf import NaiveRafConfig

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("split_mode_comparison")

REPO_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# 实验常量（与主线 run_baseline_comparison.py 逐项一致，仅划分口径受控对比）
# ---------------------------------------------------------------------------
DATASET_NAME = "ETTh"
DATASET_SPEC = {"hf_repo": "autogluon/chronos_datasets_extra", "freq": "H"}

MODELS = ["amazon/chronos-t5-mini", "amazon/chronos-t5-base"]
TORCH_DTYPE = "bfloat16"
NUM_SAMPLES = 20
TEMPERATURE = 1.0
CHRONOS_TOP_K = 50
TOP_P = 1.0
SAMPLING_SEED = 42

ALGORITHMS = [NO_RETRIEVAL_NAME, "naive_raf"]
RETRIEVAL_TOP_K = 1
RETRIEVAL_STEP_SIZE = 8

SPLIT_METHODS = ["series", "temporal"]   # 本实验唯一变量
SPLIT_RATIOS = [0.7, 0.1, 0.2]
SPLIT_SEED = 42

C_GRID = [50, 75, 100, 150]              # B1 口径
H_GRID = [10, 15, 20]
PREDICT_BATCH_SIZE = 64

DEFAULT_RESULT_FILE = "results/split_mode_comparison/split_mode.json"


def _resolve(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _build_unit(split_method, c, h, model, algorithm, result_path,
                num_rolls, distance) -> UnitConfig:
    """单组合 → UnitConfig（与主线 _build_unit 逐字段镜像，仅 split_method 受控）。"""
    if algorithm == NO_RETRIEVAL_NAME:
        retrieval = RetrievalConfig(name=NO_RETRIEVAL_NAME)
        n_raf_config = None
    elif algorithm == "naive_raf":
        retrieval = RetrievalConfig(
            name="naive_raf", top_k=RETRIEVAL_TOP_K,
            context_length=c, prediction_length=h,       # Cr/Hr = C/H
        )
        n_raf_config = NaiveRafConfig(step_size=RETRIEVAL_STEP_SIZE)
    else:
        raise ValueError(f"本实验不含算法: {algorithm}")

    return UnitConfig(
        data=DataConfig(
            dataset_name=DATASET_NAME, hf_repo=DATASET_SPEC["hf_repo"],
            context_length=c, prediction_length=h, freq=DATASET_SPEC["freq"],
            split_method=split_method,                   # ← 本实验唯一变量
            split_ratios=SPLIT_RATIOS, split_seed=SPLIT_SEED,
        ),
        chronos=ChronosConfig(
            model_id=model, torch_dtype=TORCH_DTYPE,
            num_samples=NUM_SAMPLES, temperature=TEMPERATURE,
            top_k=CHRONOS_TOP_K, top_p=TOP_P,
            sampling_seed=SAMPLING_SEED,
        ),
        retrieval=retrieval,
        result_path=result_path,
        algorithm=n_raf_config,
        evaluation=EvaluationConfig(
            max_test=0, predict_batch_size=PREDICT_BATCH_SIZE,
            num_rolls=num_rolls, distance=distance,   # 测试切片滚动口径（身份牌字段）
        ),
    )


def build_units(c_grid, h_grid, model_filter, result_path,
                num_rolls, distance) -> list:
    """展开 划分 × C × H × 模型 × 算法 → list[UnitConfig]。"""
    models = [m for m in MODELS
              if not model_filter or any(f in m for f in model_filter)]
    units = []
    for mode in SPLIT_METHODS:
        for c in c_grid:
            for h in h_grid:
                for model in models:
                    for algorithm in ALGORITHMS:
                        units.append(_build_unit(
                            mode, c, h, model, algorithm, result_path,
                            num_rolls, distance))
    return units


def json_load(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []
    except json.JSONDecodeError as e:
        logger.warning(f"结果文件损坏，汇总跳过: {path} ({e})")
        return []


def summarize(result_path, summary_path):
    """读取结果 → 按 (划分, 模型) 分组打印对照表 + 逐单元 CSV。"""
    records = json_load(result_path)
    if not records:
        print("结果文件为空，跳过汇总。")
        return
    latest = {}
    for rec in records:
        cfg = rec.get("config", {})
        data = cfg.get("data", {})
        key = (data.get("split_method"), data.get("context_length"),
               data.get("prediction_length"), rec.get("model_id"),
               rec.get("retrieval_method"))
        old = latest.get(key)
        if old is None or str(rec.get("timestamp", "")) > str(old.get("timestamp", "")):
            latest[key] = rec

    groups = defaultdict(dict)
    for (mode, c, h, model, algo), rec in latest.items():
        groups[(mode, model)][(c, h, algo)] = (
            rec.get("metrics", {}), len(rec.get("slice_results", [])))

    rows = []
    for (mode, model) in sorted(groups, key=str):
        print(f"\n[split={mode}] model={model.split('/')[-1]}")
        print(f"  {'C':>4}{'H':>4}  {'algorithm':<20}{'MASE':>12}{'wQL':>12}{'n_slices':>10}")
        for (c, h, algo) in sorted(groups[(mode, model)], key=str):
            metrics, n = groups[(mode, model)][(c, h, algo)]
            mase = metrics.get("MASE", float("nan"))
            wql = metrics.get("wQL", float("nan"))
            print(f"  {c:>4}{h:>4}  {algo:<20}{mase:>12.4f}{wql:>12.4f}{n:>10}")
            rows.append({
                "dataset": DATASET_NAME, "split_method": mode,
                "C": c, "H": h, "model": model,
                "retrieval_method": algo,
                "MASE": mase, "wQL": wql, "n_slices": n,
            })

    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n汇总已写入: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="ETTh 划分方式对比（C/H 网格 × series/temporal）")
    parser.add_argument("--device", default="cuda:0", help="Chronos 设备（如 cuda:2）")
    parser.add_argument("--lib-build-batch-size", type=int, default=256)
    parser.add_argument("--c-grid", default="50,75,100,150",
                        help="逗号分隔的 C 网格（默认 B1 口径）")
    parser.add_argument("--h-grid", default="10,15,20",
                        help="逗号分隔的 H 网格（默认 B1 口径）")
    parser.add_argument("--models", default="mini,base",
                        help="逗号分隔的模型名子串过滤（如 mini）")
    parser.add_argument("--force-rerun", action="store_true",
                        help="命中判重仍强制重跑（追加记录）")
    parser.add_argument("--result-file", default=DEFAULT_RESULT_FILE)
    parser.add_argument("--num-rolls", type=int, default=1,
                        help="每测试序列滚动窗口数（1=论文单窗口径；>1=噪声诊断口径）")
    parser.add_argument("--distance", type=int, default=None,
                        help="滚动步长（缺省=H，相邻窗口真值不重叠；<H 时真值重叠）")
    args = parser.parse_args()

    c_grid = [int(x) for x in args.c_grid.split(",") if x.strip()]
    h_grid = [int(x) for x in args.h_grid.split(",") if x.strip()]
    if not c_grid or not h_grid:
        raise ValueError("--c-grid/--h-grid 不能为空")

    result_path = str(_resolve(args.result_file))
    summary_path = str(Path(result_path).with_suffix(".summary.csv"))
    model_filter = [f for f in args.models.split(",") if f]

    units = build_units(c_grid, h_grid, model_filter, result_path,
                        args.num_rolls, args.distance)
    logger.info(f"① 矩阵展开完成: {len(units)} 个单元 "
                f"(ETTh C={c_grid} × H={h_grid} × 划分 {SPLIT_METHODS} "
                f"× 模型 × 算法；num_rolls={args.num_rolls}, "
                f"distance={args.distance or 'H'}；预计 base 侧 3-5 分钟/单元)")

    system_config = SystemConfig(
        chronos_device=args.device,
        lib_build_batch_size=args.lib_build_batch_size,
    )
    logger.info(f"② 系统参数: device={system_config.chronos_device}, "
                f"lib_build_batch_size={system_config.lib_build_batch_size}")

    manager = ExperimentManager(units, system_config)
    manager.run(skip=not args.force_rerun)

    logger.info(f"④ 结果文件: {result_path}")
    summarize(result_path, summary_path)


if __name__ == "__main__":
    main()
