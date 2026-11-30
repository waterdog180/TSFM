
# scripts/test_scripts/run_rag_comparison.py
"""
run_rag_comparison.py —— RAG 四方法对比入口（TODO B 阶段 4）
=============================================================

【定位】可学习检索器实验的主矩阵（TODO B 阶段 4）：无检索（no_retrieval）、
无信息检索（random_retrieval）、固定检索（naive_raf）、可学习检索（cnn）
四臂对比。一条指令跑通（决断 2026-11-29：script 层串联——训练入口
run_learned_retriever_training.py 已独立产出全部 checkpoint，本脚本消费
其产物；训练/实验双 manager 分治，experiment.manager 零改动，唯一交接
面 = checkpoint 相对逻辑名）。

【实验矩阵（D3 决断 2026-11-29：两数据集各两组 C/H）】
    ETTh:                    (C=100, H=10), (C=150, H=20)
    monash_tourism_monthly:  (C=15, H=5),   (C=21, H=5)
  × 四臂 {no_retrieval, random_retrieval, naive_raf, cnn} = 16 单元
  （--arms / --datasets / --models 过滤只缩规模不改口径）。

【口径】（与训练入口同源同划分，逐项对齐）
  - 划分：series [0.7, 0.1, 0.2] @ split_seed=42（load_data 同一入口——
    检索器训练池 = 实验建库宇宙，训练分布 = 推理分布）；
  - 检索窗口几何 Cr/Hr = C/H（Cr==C 硬约束，各检索算法内校验）；
  - naive_raf / random_retrieval：step_size=1（D10 决断 2026-11-29 全部
    用 1）、top_k=1（论文口径 top_n=1）；
  - cnn：checkpoint 逻辑名 = <数据集>/cnn/C<C>_H<H>_seed<42>（训练入口
    产物清单打印的登记名）、checkpoints_root = <仓库根>/checkpoints、
    网络结构随 checkpoint meta 走（CnnRafConfig 不携带网络参数）；
  - Chronos：tiny（默认实验口径，NOTE §6.6）、bfloat16、num_samples=20、
    temperature=1.0、sampling_seed=42；
  - 评估：MASE + wQL（论文口径）+ MAE（决断 2026-11-29 扩展，绝对量纲
    读数）；predict 微批 64；max_test=0 = 全量测试流。

【checkpoint 预检（fail-loud，决断 2026-11-29）】矩阵展开后、启动
  manager 前检查全部 cnn 单元引用的 checkpoint 是否落盘——缺失则列出
  清单并打印对应训练命令（可直接复制执行），不带病进实验；预检通过
  才进入执行段。想要全自动串联（缺失即自动调用训练入口）属后续可选项，
  当前刻意不做（保持训练/实验两个入口的失败域分离）。

【功能边界】
  做：矩阵展开 → checkpoint 预检 → ExperimentManager 批量执行（判重/
      pipeline 缓存/失败隔离由 manager 承担）→ 对比汇总（MASE/wQL/MAE
      逐臂对齐；控制台打印 + CSV 落盘）。
  不做：训练（training 入口独立）；src 内任何逻辑（纯编排入口）；结果
      的深度后处理；环境搭建与依赖安装（NOTE 协议：运行与验收由用户
      手动执行）。

【核心函数】
  build_rag_units(results_root)      展开四臂矩阵 → list[UnitConfig]
  _build_unit(...)                   单组合 → UnitConfig（代码内构造）
  preflight_checkpoints(units)       cnn 单元 checkpoint 预检（fail-loud）
  summarize(records, summary_path)   聚合记录 → 分组对照表 + CSV
  _resolve(path)                     相对路径锚定仓库根

【接口】src 对外接口消费：UnitConfig / DataConfig / ChronosConfig /
  RetrievalConfig / EvaluationConfig / SystemConfig（src.config）；
  ExperimentManager（src.experiment.manager）；NO_RETRIEVAL_NAME（src.
  retrieval.algorithm.no_retrieval）；RandomRetrievalConfig（src.retrieval.
  algorithm.random）；NaiveRafConfig（src.retrieval.algorithm.naive_raf）；
  CnnRafConfig（src.retrieval.algorithm.cnn）；result.layout。

【要点提示】
  - 结果存储：分级 result 树——路径由 layout 按身份解算 <results-root>/
    <数据集>/<模型>/<算法>/units.json，与主线共用根目录 → 判重跨脚本
    生效（四臂各占一个算法叶子目录，互不覆盖）；
  - 判重按全量 UnitConfig 快照：同矩阵重跑直接 skip，--force-rerun 追加；
  - 汇总同时读取文件中的历史记录（含跨轮累积）；MAE 列对旧记录（MAE
    扩展前落盘）显示 nan——空缺容忍，重跑后自动补齐；
  - 命令行过滤器只缩规模、不改口径（单元构造逐项对齐上方口径清单）。
"""

import argparse
import csv
import logging
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))   # rag_tsfm 导入前注入仓库根（可编辑安装后为兜底）

from rag_tsfm.config import (
    UnitConfig, DataConfig, ChronosConfig, RetrievalConfig,
    EvaluationConfig, SystemConfig,
)
from rag_tsfm.experiment.manager import ExperimentManager
from rag_tsfm.retrieval.algorithm.no_retrieval import NO_RETRIEVAL_NAME
from rag_tsfm.retrieval.algorithm.random import RandomRetrievalConfig
from rag_tsfm.retrieval.algorithm.naive_raf import NaiveRafConfig
from rag_tsfm.retrieval.algorithm.cnn import CnnRafConfig
from rag_tsfm.result import layout

logger = logging.getLogger("run_rag_comparison")

# ---------------------------------------------------------------------------
# 实验矩阵常量（D3 决断 2026-11-29：两数据集各两组 C/H；与训练入口
# run_learned_retriever_training.py 的 TRAIN_DATASETS 逐字同源——改动即
# 偏离决断，且必须与训练矩阵同步调整）
# ---------------------------------------------------------------------------
RAG_DATASETS = {
    "ETTh":                   {"hf_repo": "autogluon/chronos_datasets_extra", "freq": "H",
                               "pairs": [(100, 10), (150, 20)]},
    "monash_tourism_monthly": {"hf_repo": "autogluon/chronos_datasets",       "freq": "M",
                               "pairs": [(15, 5), (21, 5)]},
}

ARMS = [NO_RETRIEVAL_NAME, "random_retrieval", "naive_raf", "cnn"]   # 四臂

MODELS = ["amazon/chronos-t5-tiny"]      # 默认实验口径 tiny（NOTE §6.6；
                                         #   --models 过滤可扩展，身份随模型区分）
TORCH_DTYPE = "bfloat16"
NUM_SAMPLES = 20
TEMPERATURE = 1.0
CHRONOS_TOP_K = 50
TOP_P = 1.0
SAMPLING_SEED = 42

RETRIEVAL_TOP_K = 1                      # 论文口径 top_n=1
RETRIEVAL_STEP_SIZE = 1                  # D10 决断 2026-11-29：全部用 1
RANDOM_SEED = 42                         # random 臂专属种子（按用途分离）
TRAIN_SEED = 42                          # 训练侧 train_seed（checkpoint 逻辑名组成，
                                         #   必须与训练入口 TRAIN_SEED 一致）
CNN_ENCODER_NAME = "cnn"                 # 网络族名 = 算法名 = checkpoint level-2

SPLIT_METHOD = "series"                  # 与训练入口同源的唯一划分口径
SPLIT_RATIOS = [0.7, 0.1, 0.2]
SPLIT_SEED = 42

PREDICT_BATCH_SIZE = 64                  # 预测微批口径（与主线一致）

DEFAULT_RESULTS_ROOT = "results"         # 分级 result 根目录（与主线共用 → 判重跨脚本）
DEFAULT_CHECKPOINTS_ROOT = "checkpoints"  # 与训练入口默认一致（相对路径锚定仓库根）


def _resolve(path) -> Path:
    """相对路径锚定仓库根（与既有脚本同口径）。"""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _build_unit(ds_name, ds_spec, c, h, model, arm, results_root) -> UnitConfig:
    """单组合 → UnitConfig（口径清单逐项对应，代码内构造）。"""
    if arm == NO_RETRIEVAL_NAME:
        retrieval = RetrievalConfig(name=NO_RETRIEVAL_NAME)   # 其余参数 None 约定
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
    elif arm == "cnn":
        retrieval = RetrievalConfig(
            name=CNN_ENCODER_NAME, top_k=RETRIEVAL_TOP_K,
            context_length=c, prediction_length=h,
        )
        algorithm = CnnRafConfig(
            checkpoint=f"{ds_name}/{CNN_ENCODER_NAME}/C{c}_H{h}_seed{TRAIN_SEED}",
            checkpoints_root=DEFAULT_CHECKPOINTS_ROOT,
            step_size=RETRIEVAL_STEP_SIZE,
        )
    else:
        raise ValueError(f"未知实验臂: {arm}")

    return UnitConfig(
        data=DataConfig(
            dataset_name=ds_name, hf_repo=ds_spec["hf_repo"],
            context_length=c, prediction_length=h, freq=ds_spec["freq"],
            split_method=SPLIT_METHOD, split_ratios=SPLIT_RATIOS,
            split_seed=SPLIT_SEED,
        ),
        chronos=ChronosConfig(
            model_id=model, torch_dtype=TORCH_DTYPE,
            num_samples=NUM_SAMPLES, temperature=TEMPERATURE,
            top_k=CHRONOS_TOP_K, top_p=TOP_P,
            sampling_seed=SAMPLING_SEED,
        ),
        retrieval=retrieval,
        result_path=results_root,                   # 分级根目录（layout 解算叶子路径）
        algorithm=algorithm,
        evaluation=EvaluationConfig(
            max_test=0, predict_batch_size=PREDICT_BATCH_SIZE,
            num_rolls=1, distance=None,             # 论文单窗口径
        ),
    )


def build_rag_units(results_root: str, arms, dataset_filter, model_filter,
                    max_test: int) -> list:
    """展开四臂矩阵 → list[UnitConfig]（过滤器只缩规模不改口径）。"""
    units = []
    for ds_name, ds_spec in RAG_DATASETS.items():
        if dataset_filter and not any(f in ds_name for f in dataset_filter):
            continue
        for (c, h) in ds_spec["pairs"]:
            for model in MODELS:
                if model_filter and not any(f in model for f in model_filter):
                    continue
                for arm in ARMS:
                    if arms and not any(f in arm for f in arms):
                        continue
                    unit = _build_unit(ds_name, ds_spec, c, h, model, arm, results_root)
                    unit.evaluation.max_test = max_test   # 0 = 全量测试流
                    units.append(unit)
    return units


def preflight_checkpoints(units) -> None:
    """cnn 单元的 checkpoint 预检（fail-loud，决断 2026-11-29）。

    逐 cnn 单元检查被引用 checkpoint 的两个产物文件（checkpoint.pt +
    meta.json）是否落盘；缺失则列出清单并打印对应训练命令（可直接复制
    执行），不带病进实验。检索臂（random/naive_raf）与 no_retrieval
    无训练产物依赖，不参与预检。"""
    missing = []
    for unit in units:
        if unit.retrieval.name != CNN_ENCODER_NAME:
            continue
        cfg = unit.algorithm
        ckpt_dir = Path(cfg.checkpoints_root) / cfg.checkpoint
        if not ((ckpt_dir / "checkpoint.pt").exists()
                and (ckpt_dir / "meta.json").exists()):
            d = unit.data
            missing.append((cfg.checkpoint, d.dataset_name,
                            d.context_length, d.prediction_length))
    if not missing:
        logger.info("checkpoint 预检通过: 全部 cnn 单元的训练产物已就位")
        return
    lines = [f"cnn checkpoint 预检失败: {len(missing)} 个训练产物缺失——实验拒绝启动"]
    for name, ds, c, h in missing:
        lines.append(f"  × {name} (dataset={ds}, C={c}, H={h})")
        lines.append(
            f"    对应训练命令: python scripts/test_scripts/run_learned_retriever_training.py"
            f" --datasets {ds} --c-h {c}:{h} --devices cuda:0,cuda:1")
    lines.append(
        "  或一条命令训练全部登记配置: python scripts/test_scripts/"
        "run_learned_retriever_training.py --devices cuda:0,cuda:1")
    raise FileNotFoundError("\n".join(lines))


def summarize(records, summary_path):
    """聚合记录（layout.load_records 输出，跨叶子文件、跳过文件头）→
    按（数据集/C/H/模型）分组逐臂对照 → 打印 + CSV（MASE/wQL/MAE）。"""
    if not records:
        logger.info("结果暂无记录，跳过汇总")
        return
    groups = defaultdict(dict)
    for rec in records:
        cfg = rec.get("config", {})
        data = cfg.get("data", {})
        key = (data.get("dataset_name"), data.get("context_length"),
               data.get("prediction_length"), cfg.get("chronos", {}).get("model_id"))
        algo = rec.get("retrieval_method")
        groups[key][algo] = (rec.get("metrics", {}), len(rec.get("slice_results", [])))

    print("\n========== RAG 四方法对比汇总（MASE / wQL / MAE，越低越好） ==========")
    rows = []
    for (ds, c, h, model) in sorted(groups, key=str):
        print(f"\n[{ds}] C={c} H={h} model={model.split('/')[-1]}")
        print(f"  {'algorithm':<20}{'MASE':>12}{'wQL':>12}{'MAE':>12}{'n_slices':>10}")
        for algo, (metrics, n) in groups[(ds, c, h, model)].items():
            print(f"  {algo:<20}{metrics.get('MASE', float('nan')):>12.4f}"
                  f"{metrics.get('wQL', float('nan')):>12.4f}"
                  f"{metrics.get('MAE', float('nan')):>12.4f}{n:>10}")
        for algo, (metrics, n) in groups[(ds, c, h, model)].items():
            rows.append({
                "dataset": ds, "C": c, "H": h, "model": model,
                "retrieval_method": algo,
                "MASE": metrics.get("MASE"), "wQL": metrics.get("wQL"),
                "MAE": metrics.get("MAE"),       # 旧记录空缺 → None（CSV 空白）
                "n_slices": n,
            })

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n汇总已写入: {summary_path}")


def json_load(path):
    import json
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []
    except json.JSONDecodeError as e:
        logger.warning(f"结果文件损坏，汇总跳过: {path} ({e})")
        return []


def main():
    parser = argparse.ArgumentParser(description="RAG 四方法对比（TODO B 阶段 4 主矩阵）")
    parser.add_argument("--arms", default="",
                        help="逗号分隔的实验臂子串过滤（如 cnn,naive_raf；"
                             "缺省 = 四臂全量）")
    parser.add_argument("--datasets", default="",
                        help="逗号分隔的数据集名子串过滤（如 ETTh）")
    parser.add_argument("--models", default="",
                        help="逗号分隔的模型名子串过滤（缺省 = tiny 全量）")
    parser.add_argument("--max-test", type=int, default=0,
                        help="每单元测试切片上限（0 = 全量；冒烟可设小值）")
    parser.add_argument("--results-root", default=DEFAULT_RESULTS_ROOT,
                        help="分级 result 根目录（路径解算 <root>/<数据集>/<模型>/"
                             "<算法>/units.json；相对路径锚定仓库根，与主线共用）")
    parser.add_argument("--checkpoints-root", default=DEFAULT_CHECKPOINTS_ROOT,
                        help="checkpoint 分级根目录（cnn 单元引用；相对路径锚定"
                             "仓库根——与训练入口默认一致）")
    parser.add_argument("--device", default="cuda", help="Chronos 推理设备（如 cuda:3 / cpu）")
    parser.add_argument("--devices", default="",
                        help="多设备列表（逗号分隔，每设备一个 worker 进程动态分发；"
                             "留空 = 单设备 --device 路径。设备是执行资源不进身份牌）")
    parser.add_argument("--lib-build-batch-size", type=int, default=256,
                        help="建库嵌入前向微批（naive_raf 现嵌 / cnn 库编码消费）")
    parser.add_argument("--force-rerun", action="store_true", help="关闭判重强制重跑")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    results_root = _resolve(args.results_root)
    checkpoints_root = _resolve(args.checkpoints_root)
    summary_path = results_root / "rag_comparison_summary.csv"

    # --- ① 展开四臂矩阵 ---------------------------------------------------------
    units = build_rag_units(
        str(results_root),
        [s for s in args.arms.split(",") if s],
        [s for s in args.datasets.split(",") if s],
        [s for s in args.models.split(",") if s],
        args.max_test,
    )
    if not units:
        raise ValueError("矩阵展开为空：过滤器未命中任何组合")
    for unit in units:                       # 存储资源锚定仓库根（与主线同惯例）
        unit.result_path = str(_resolve(unit.result_path))
        if unit.retrieval.name == CNN_ENCODER_NAME:
            unit.algorithm.checkpoints_root = str(checkpoints_root)
    logger.info(f"① 矩阵展开完成: {len(units)} 个单元 "
                f"(arms={args.arms or '全量'}, datasets={args.datasets or '全量'}, "
                f"max_test={args.max_test})")

    # --- ② checkpoint 预检（fail-loud，缺失即拒绝启动并列出训练命令） -----------
    logger.info(f"② checkpoint 预检: checkpoints_root={checkpoints_root}")
    preflight_checkpoints(units)

    # --- ③ 系统参数构造（设备 = 执行资源不进身份牌） -----------------------------
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    if devices:
        system_config = SystemConfig(
            devices=devices, chronos_device=devices[0],
            lib_build_batch_size=args.lib_build_batch_size,
        )
    else:
        system_config = SystemConfig(
            chronos_device=args.device,
            lib_build_batch_size=args.lib_build_batch_size,
        )
    logger.info(f"③ 系统参数: devices={system_config.devices or [system_config.chronos_device]}, "
                f"lib_build_batch_size={system_config.lib_build_batch_size}")

    # --- ④ 批量执行（判重 / pipeline 缓存 / 失败隔离由 manager 承担） -------------
    manager = ExperimentManager(units, system_config)
    manager.run(skip=not args.force_rerun)

    # --- ⑤ 对比汇总 ---------------------------------------------------------------
    logger.info(f"⑤ 结果根目录: {results_root}（叶子 = <root>/<数据集>/<模型>/<算法>/units.json）")
    summarize(layout.load_records(results_root), summary_path)


if __name__ == "__main__":
    main()
