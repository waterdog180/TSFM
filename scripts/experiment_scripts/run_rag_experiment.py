# scripts/experiment_scripts/run_rag_experiment.py
"""
run_rag_experiment.py —— RAG 完整实验矩阵一键运行器（训练 + 四臂对比）
================================================================================

【定位（决断 2026-11-30，用户拍板；NOTE §6.9 目录分工）】scripts 子目录
  按作用分区：test_scripts = 测试程序（验证管线能否正常工作），
  **experiment_scripts = 正式实验管理（本脚本）**——正式口径全量矩阵、
  产物汇总落盘。与 test_scripts/run_rag_comparison.py（五臂管线测试，
  D3 小矩阵 20 单元）功能区分：正式口径与测试口径**分治**，各自内联、
  各守其口径；scripts 之间相互独立、严禁相互调用。

【目录纪律（决断 2026-11-30，用户拍板）】**scripts 之间相互独立，严禁
  相互调用**——本脚本自含两阶段的全部运行逻辑（训练矩阵展开、checkpoint
  预检、批量执行、产物核对、对比汇总落盘均在本文件内实现），只 import
  src/rag_tsfm 共享库（manager/config/store 是库不是 script）。可视化由
  scripts/analysis/visualize_rag_comparison.py 独立承担（同为自足脚本，
  只读结果树）——本脚本结束时打印其调用命令提示，不代跑。

【口径分治（独立纪律的显式代价）】本文件的**正式口径**常量（baseline
  全网格对齐 run_baseline_comparison.py 的 B1/B2）与 test_scripts 各入口
  的**测试口径**（D3 小矩阵）各自内联复制（不引用）——主线 baseline
  网格改动须人工同步本文件；测试口径改动归 test_scripts 自己。逐项
  注释锚定决断编号（D3/D5/D8/D10/NOTE §6.6/§6.9）防漂移。

【实验矩阵（决断链：D3 2026-11-29 各两组 C/H → 2026-11-30 用户指令
  **baseline 全网格覆盖**，与主线 B1/B2 网格逐格对齐）】
    ETTh:                    C{50,75,100,150} × H{10,15,20}
    monash_tourism_monthly:  C{10,15,18,21}   × H{3,4,5}
  × 五臂 {no_retrieval, random_retrieval, naive_raf, cnn, transformer}
  = 120 单元（visualize_rag_comparison.py 的完整对比口径——检索臂在全部
  baseline 槽位覆盖，不再有 baseline-only 的 miss 槽）。

【两阶段流程】
  ① 训练（TrainingManager 多卡动态分发）：大规模 cnn（决断 2026-11-30
     用户指令"加大规模与深度"：卷积塔 (32,64,128)×3 层 →
     (64,128,256,256)×4 层，参数量 ~6 万 → ~55 万 ≈ 9×）× 两数据集 ×
     全网格 C/H = **48 作业**（cnn + transformer 两族 × 24；--arms 可
     缩）；checkpoint 落 <variant> 后缀目录（与首轮
     小模型 checkpoint 天然隔离）；已落盘同身份作业判重跳过 = 续跑幂等；
     训练结束产物核对 fail-loud（缺一个都不得进 ②）；
  ② 五臂对比（ExperimentManager）：120 单元完整矩阵 + 可学习臂 checkpoint
     预检 fail-loud + 判重续跑（no_retrieval/naive_raf/random 的已落盘
     槽位自动跳过；cnn/transformer(large) = 各自 checkpoint 逻辑名 = 新
     身份全新执行）
     + 对比汇总（控制台表 + rag_comparison_summary.csv——与结果树同源
     的确定性产物，任一独立脚本重算结果一致）。

【幂等性】两阶段均可安全重跑：① 判重跳过已落盘 checkpoint；② 判重
  跳过已落盘记录。--force-rerun 透传关闭判重。

【运行】
  python scripts/experiment_scripts/run_rag_experiment.py \
      --devices cuda:0,cuda:1,cuda:2,cuda:3 [--stage all|train|comparison]
依赖：无新增（本脚本仅 stdlib + src/rag_tsfm；运行与验收由用户手动执行，
  NOTE 协议）。
"""

import argparse
import csv
import dataclasses
import itertools
import json
import logging
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))   # rag_tsfm 导入前注入仓库根（可编辑安装后为兜底）

from rag_tsfm.config import (
    UnitConfig, DataConfig, ChronosConfig, RetrievalConfig,
    EvaluationConfig, SystemConfig,
)
from rag_tsfm.experiment.manager import ExperimentManager
from rag_tsfm.training.manager import TrainingManager
from rag_tsfm.training.checkpoint_store import checkpoint_rel_path
from rag_tsfm.training.learned_retriever.train_config import TrainingConfig
from rag_tsfm.retrieval.algorithm.no_retrieval import NO_RETRIEVAL_NAME
from rag_tsfm.retrieval.algorithm.random import RandomRetrievalConfig
from rag_tsfm.retrieval.algorithm.naive_raf import NaiveRafConfig
from rag_tsfm.retrieval.algorithm.cnn import CnnRafConfig
from rag_tsfm.retrieval.algorithm.transformer import TransformerRafConfig
from rag_tsfm.result import layout

logger = logging.getLogger("run_rag_experiment")

# ---------------------------------------------------------------------------
# 实验矩阵（唯一常量源：①训练矩阵与 ②对比矩阵共用同一 (数据集, C/H) 登记
# ——同脚本内引用合法，跨脚本不引用）
# 【口径决断链】D3 决断 2026-11-29（各两组 C/H）→ **2026-11-30 用户指令
#   升级为 baseline 全网格**（与主线 B1/B2 网格逐格对齐——四臂与
#   no_retrieval/naive_raf 主线记录同槽位可比；random/cnn 在全部槽位
#   覆盖，不再有 baseline-only 的 miss 槽）。判重保证增量续跑：已落盘
#   checkpoint/记录自动跳过。
# ---------------------------------------------------------------------------
EXPERIMENT_DATASETS = {                   # 网格逐字对齐 run_baseline_comparison.py
                                          #   的 B1/B2（scripts 独立纪律：内联复制，
                                          #   主线网格改动须人工同步此处）
    "ETTh":                   {"hf_repo": "autogluon/chronos_datasets_extra", "freq": "H",
                               "c_grid": [50, 75, 100, 150], "h_grid": [10, 15, 20]},
    "monash_tourism_monthly": {"hf_repo": "autogluon/chronos_datasets",       "freq": "M",
                               "c_grid": [10, 15, 18, 21], "h_grid": [3, 4, 5]},
}


def _iter_pairs(spec) -> list:
    """登记规格 → (C, H) 笛卡尔积列表（C 主序，与 baseline 展开口径一致）。"""
    return list(itertools.product(spec["c_grid"], spec["h_grid"]))

# ---------------------------------------------------------------------------
# 阶段① 训练口径（内联复制自 run_learned_retriever_training.py——scripts
# 独立纪律；口径改动须与该入口人工同步）
# ---------------------------------------------------------------------------
SPLIT_METHOD = "series"                  # 论文唯一划分口径（与实验同源）
SPLIT_RATIOS = [0.7, 0.1, 0.2]
SPLIT_SEED = 42

STEP_SIZE = 1                            # 决断 2026-11-29：全部用 1
GAP = 0                                  # D5 建议默认（重叠即剔除）
# —— Transformer 族结构参数（决断 2026-11-30 第二网络族上线；--arms
#    transformer 时消费；经 hparams 进 checkpoint 身份）——
D_MODEL = 128                            # 注意力隐藏宽度（小型 Transformer）
NHEAD = 4                                # 注意力头数（须整除 d_model）
NUM_LAYERS = 2                           # TransformerEncoder 层数
DIM_FEEDFORWARD = 256                    # FFN 中间宽度
DROPOUT = 0.1                            # 训练期 dropout（推理 eval 无 dropout）
MAX_LEN = 512                            # 位置嵌入容量（窗口长度上限，超出 fail-loud）
LABEL_METHOD = "future_mse"              # 立项书 §4.2 标签口径
EMBEDDING_DIM = 64                       # 检索库低维驻留向量宽度
CHANNELS = [64, 128, 256, 256]           # 决断 2026-11-30 用户指令"加大规模与深度"：
                                         #   首轮 (32,64,128)×3 层 → (64,128,256,256)×4 层
                                         #   （参数量 ~6 万 → ~55 万 ≈ 9×；经 hparams 进身份）
KERNEL_SIZE = 5                          # 卷积核宽（不变）
TRAIN_VARIANT = "large"                  # 模型变体标签（checkpoint leaf 后缀；与首轮
                                         #   小模型目录天然隔离；空串 = 无后缀）
TRAIN_TEMPERATURE = 0.07                 # InfoNCE τ（训练 loss 锐度）
TRAIN_BATCH_SIZE = 256
TRAIN_LEARNING_RATE = 1e-3
TRAIN_EPOCHS = 50
SELECTION_METRIC = "valid_loss"          # D8 建议默认（曲线双记录）
TRAIN_SEED = 42                          # 训练专属种子（按用途分离）

# ---------------------------------------------------------------------------
# 阶段② 对比口径（内联复制自 run_rag_comparison.py——scripts 独立纪律；
# 口径改动须与该入口人工同步）
# ---------------------------------------------------------------------------
ARMS = [NO_RETRIEVAL_NAME, "random_retrieval", "naive_raf",
        "cnn", "transformer"]                # 五臂（决断 2026-11-30：第 2 个
                                             #   网络族 transformer 上线）
LEARNED_ARMS = ("cnn", "transformer")        # 可学习臂 = 训练型检索算法集合
                                             #   （臂名 = 网络族名 = checkpoint
                                             #   level-2 目录名；新增可学习族在此
                                             #   扩展并同步 _build_unit 分支）
MODELS = ["amazon/chronos-t5-tiny"]      # 默认实验口径 tiny（NOTE §6.6）
TORCH_DTYPE = "bfloat16"
NUM_SAMPLES = 20
CHRONOS_TEMPERATURE = 1.0                # Chronos 采样温度（≠训练 τ）
CHRONOS_TOP_K = 50
TOP_P = 1.0
SAMPLING_SEED = 42                       # Chronos 采样种子（按用途分离）

RETRIEVAL_TOP_K = 1                      # 论文口径 top_n=1
RETRIEVAL_STEP_SIZE = 1                  # D10 决断 2026-11-29：全部用 1
RANDOM_SEED = 42                         # random 臂专属种子（按用途分离）
CNN_ENCODER_NAME = "cnn"                 # cnn 网络族名（checkpoint level-2）
TRANSFORMER_ENCODER_NAME = "transformer"  # transformer 网络族名（同上）

PREDICT_BATCH_SIZE = 64                  # 预测微批口径（与主线一致）
LIB_BUILD_BATCH_SIZE = 256               # 建库嵌入前向微批

DEFAULT_RESULTS_ROOT = "results"         # 分级 result 根目录（与主线共用 → 判重跨脚本）
DEFAULT_CHECKPOINTS_ROOT = "checkpoints"  # 分级 checkpoint 根目录（仓库根锚定）


def _resolve(path) -> Path:
    """相对路径锚定仓库根（与既有脚本同口径）。"""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _guard_src_sync() -> None:
    """src 同步守卫（fail-loud，两道）：本运行器的训练/对比逻辑依赖
    决断 2026-11-30"加大规模与深度"的成套配套改动（TrainingConfig 结构
    字段 + checkpoint 变体后缀）。本地 src 版本过旧时在入口处给出精确
    同步指引——而不是在矩阵构造/训练预检深处抛出难定位的错误（scripts
    新文件 + src 旧文件的部分同步形态，与 2026-11-30 两次事故同源）。
      第一道：TrainingConfig 结构/变体字段存在性；
      第二道：checkpoint_store 的变体后缀逻辑生效性（探针配置走真实
        checkpoint_rel_path 解算，防"train_config 新 / checkpoint_store
        旧"的部分同步——该形态的表象 = 身份碰撞错误路径无 _large 后缀）。"""
    field_names = {f.name for f in dataclasses.fields(TrainingConfig)}
    missing = [n for n in ("channels", "kernel_size", "variant") if n not in field_names]
    if missing:
        raise SystemExit(
            "src 版本过旧: TrainingConfig 缺少字段 "
            + ", ".join(missing)
            + "\n——请把交付目录的 src/rag_tsfm/ 全量同步到运行环境（本运行器、"
              "test_scripts 两入口与 src 训练栈是决断 2026-11-30 的配套改动，"
              "必须成套到位；仅复制新文件、遗漏被修改文件会得到本错误）。"
              "\n同步后核对: grep -n channels src/rag_tsfm/training/learned_"
              "retriever/train_config.py 应命中字段定义")

    probe = TrainingConfig(data=DataConfig(
        dataset_name="_probe", hf_repo="_probe", context_length=1,
        prediction_length=1, freq="H", split_method=SPLIT_METHOD,
        split_ratios=list(SPLIT_RATIOS), split_seed=SPLIT_SEED))
    probe_rel = str(checkpoint_rel_path(probe))
    if TRAIN_VARIANT and not probe_rel.endswith(f"_{TRAIN_VARIANT}"):
        raise SystemExit(
            "src 版本过旧: checkpoint_store.checkpoint_rel_path 缺少变体后缀"
            f"逻辑（探针解算 {probe_rel!r}，应以 '_{TRAIN_VARIANT}' 结尾）"
            "\n——请全量同步 src/rag_tsfm/training/checkpoint_store.py（或整个 "
            "src/rag_tsfm/）；不同参数轮次的 checkpoint 并存依赖该后缀分区，"
            "缺后缀会让新配置撞上首轮 checkpoint 目录（身份碰撞）。")


# ===========================================================================
# 阶段① 训练（自含实现：矩阵展开 → TrainingManager 批量 → 产物核对）
# ===========================================================================
def build_training_configs(arms) -> list:
    """展开训练矩阵 → list[TrainingConfig]（选中可学习臂 × baseline 全网格
    ——臂名 = 网络族名；全五臂 = cnn+transformer × 24 组合 = 48 作业；
    结构参数随族走：cnn = CHANNELS/KERNEL_SIZE，transformer = 各自缺省
    （经 encoder_build_params 按族消费）；身份随 TrainingConfig 全量进
    checkpoint meta）。"""
    families = [a for a in LEARNED_ARMS if arms and any(f in a for f in arms)] \
        if arms else list(LEARNED_ARMS)
    configs = []
    for family in families:
        for ds_name, spec in EXPERIMENT_DATASETS.items():
            for (c, h) in _iter_pairs(spec):
                configs.append(TrainingConfig(
                    data=DataConfig(
                        dataset_name=ds_name, hf_repo=spec["hf_repo"],
                        context_length=c, prediction_length=h, freq=spec["freq"],
                        split_method=SPLIT_METHOD, split_ratios=SPLIT_RATIOS,
                        split_seed=SPLIT_SEED,
                    ),
                    label_method=LABEL_METHOD, encoder=family,
                    embedding_dim=EMBEDDING_DIM, channels=CHANNELS,
                    kernel_size=KERNEL_SIZE, variant=TRAIN_VARIANT,
                    d_model=D_MODEL, nhead=NHEAD, num_layers=NUM_LAYERS,
                    dim_feedforward=DIM_FEEDFORWARD, dropout=DROPOUT,
                    max_len=MAX_LEN,
                    step_size=STEP_SIZE, gap=GAP,
                    temperature=TRAIN_TEMPERATURE, batch_size=TRAIN_BATCH_SIZE,
                    learning_rate=TRAIN_LEARNING_RATE, epochs=TRAIN_EPOCHS,
                    selection_metric=SELECTION_METRIC, train_seed=TRAIN_SEED,
                ))
    return configs


def stage_train(devices: list, checkpoints_root: Path, force_rerun: bool,
                arms) -> None:
    """阶段①：可学习臂训练（选中网络族 × baseline 全网格；TrainingManager：
    判重预筛 → 多卡动态分发 → 失败隔离）→ 产物核对 fail-loud（缺一个不得
    进 ②）。"""
    configs = build_training_configs(arms)
    if not configs:
        print("[跳过 ① 训练]（--arms 未含任何可学习臂 cnn/transformer）")
        return
    logger.info(f"①a 训练矩阵展开完成: {len(configs)} 个作业"
                f"（families={sorted({c.encoder for c in configs})}, "
                f"variant={TRAIN_VARIANT!r}, epochs={TRAIN_EPOCHS}）")
    for i, cfg in enumerate(configs):
        logger.info(f"    [{i}] {checkpoint_rel_path(cfg)}")

    manager = TrainingManager(configs, devices, str(checkpoints_root))
    trained = manager.run(skip=not force_rerun)

    # --- 产物核对（fail-loud：② 的 cnn 臂依赖全部 4 个训练产物） -------------
    missing, done = [], []
    for cfg in configs:
        rel = checkpoint_rel_path(cfg)
        ckpt_dir = checkpoints_root / rel
        exists = (ckpt_dir / "checkpoint.pt").exists() and (ckpt_dir / "meta.json").exists()
        note = ("（本轮训练）" if any(t["logical_name"] == rel for t in trained)
                else ("（判重跳过，已存在）" if exists else "（缺失）"))
        print(f"  [{rel}] {note}")
        (done if exists else missing).append(rel)
    if missing:
        raise SystemExit(
            "[① 训练] 产物核对失败: "
            + ", ".join(missing)
            + " ——检查训练日志或 --force-rerun 重训后重试（② 不启动）")
    logger.info(f"①b 产物核对通过: {len(done)} 个训练产物全部就位")


# ===========================================================================
# 阶段② 四臂对比（自含实现：矩阵展开 → checkpoint 预检 → ExperimentManager
# 批量 → 汇总落盘）
# ===========================================================================
def _learned_ckpt_name(ds_name: str, family: str, c: int, h: int,
                       variant: str) -> str:
    """可学习臂 checkpoint 逻辑名 = <数据集>/<族>/C<C>_H<H>_seed<S>[_<variant>]
    （与训练侧 checkpoint_rel_path 的 leaf 拼装同口径；变体后缀——决断
    2026-11-30：轮次隔离，cnn/transformer 两族共用同一变体轴）。"""
    name = f"{ds_name}/{family}/C{c}_H{h}_seed{TRAIN_SEED}"
    if variant:
        name += f"_{variant}"
    return name


def _build_unit(ds_name, ds_spec, c, h, model, arm, results_root: str,
                variant: str) -> UnitConfig:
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
    elif arm in LEARNED_ARMS:
        # 可学习臂（cnn / transformer）：形态同构——检索配置同款，算法配置
        # 按族分发（checkpoint 逻辑名 = 训练侧产物清单登记名，含变体后缀）
        retrieval = RetrievalConfig(
            name=arm, top_k=RETRIEVAL_TOP_K,
            context_length=c, prediction_length=h,
        )
        algo_cls = {CNN_ENCODER_NAME: CnnRafConfig,
                    TRANSFORMER_ENCODER_NAME: TransformerRafConfig}[arm]
        algorithm = algo_cls(
            checkpoint=_learned_ckpt_name(ds_name, arm, c, h, variant),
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
            num_samples=NUM_SAMPLES, temperature=CHRONOS_TEMPERATURE,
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


def build_units(results_root: str, variant: str, max_test: int, arms) -> list:
    """展开五臂矩阵 → 120 单元（baseline 全网格 × 五臂 × tiny；--arms
    过滤只缩规模不改口径）。"""
    units = []
    for ds_name, ds_spec in EXPERIMENT_DATASETS.items():
        for (c, h) in _iter_pairs(ds_spec):
            for model in MODELS:
                for arm in ARMS:
                    if arms and not any(f in arm for f in arms):
                        continue
                    unit = _build_unit(ds_name, ds_spec, c, h, model, arm,
                                       results_root, variant)
                    unit.evaluation.max_test = max_test   # 0 = 全量测试流
                    units.append(unit)
    return units


def preflight_checkpoints(units, checkpoints_root: Path) -> None:
    """可学习臂（cnn/transformer）单元 checkpoint 预检（fail-loud）：逐单元
    核对两个产物文件（checkpoint.pt + meta.json）；缺失列出清单——固定/
    无信息检索臂与 no_retrieval 无训练产物依赖，不参与预检。"""
    missing = []
    for unit in units:
        if unit.retrieval.name not in LEARNED_ARMS:
            continue
        cfg = unit.algorithm
        ckpt_dir = Path(cfg.checkpoints_root) / cfg.checkpoint
        if not ((ckpt_dir / "checkpoint.pt").exists()
                and (ckpt_dir / "meta.json").exists()):
            d = unit.data
            missing.append((cfg.checkpoint, d.dataset_name,
                            d.context_length, d.prediction_length))
    if not missing:
        logger.info("②a checkpoint 预检通过: 全部可学习臂单元的训练产物已就位")
        return
    lines = [f"可学习臂 checkpoint 预检失败: {len(missing)} 个训练产物缺失——实验拒绝启动"]
    for name, ds, c, h in missing:
        lines.append(f"  × {name} (dataset={ds}, C={c}, H={h})")
    lines.append(f"  对应训练命令: python scripts/experiment_scripts/"
                 f"run_rag_experiment.py --stage train --devices cuda:0,cuda:1"
                 f"（幂等续跑，已落盘作业自动跳过）")
    raise FileNotFoundError("\n".join(lines))


def summarize(records, summary_path: Path, variant: str = TRAIN_VARIANT) -> None:
    """聚合记录 → 按（数据集/C/H/模型）分组逐臂对照 → 打印 + CSV
    （MASE/wQL/MAE）。同键多记录按读取序 last-wins（文件内追加序 =
    时间序）。**可学习臂记录按 checkpoint 变体后缀过滤**（与 --variant
    同轴，cnn/transformer 两族通用；多代 checkpoint 并存时只显示匹配
    代际——与 visualize_rag_comparison.py 口径一致，不混代展示）。"""
    if not records:
        logger.info("结果暂无记录，跳过汇总")
        return
    expected_suffix = (f"_seed{TRAIN_SEED}"
                       + (f"_{variant}" if variant else ""))
    groups = defaultdict(dict)
    skipped_variant = 0
    for rec in records:
        algo = rec.get("retrieval_method")
        if algo in LEARNED_ARMS:
            ckpt = str(rec.get("config", {}).get("algorithm", {}).get("checkpoint", ""))
            if not ckpt.endswith(expected_suffix):
                skipped_variant += 1        # 其他代际的可学习臂记录（如首轮小模型）
                continue
        cfg = rec.get("config", {})
        data = cfg.get("data", {})
        key = (data.get("dataset_name"), data.get("context_length"),
               data.get("prediction_length"), cfg.get("chronos", {}).get("model_id"))
        groups[key][algo] = (rec.get("metrics", {}), len(rec.get("slice_results", [])))
    if skipped_variant:
        logger.info(f"汇总已过滤 {skipped_variant} 条其他代际可学习臂记录"
                    f"（variant != {variant!r}）")

    #print("\n========== RAG 五臂对比汇总（MASE / wQL / MAE，越低越好） ==========")
    #print(f"（可学习臂口径 = variant {variant!r}——切换见 --variant）")
    rows = []
    for (ds, c, h, model) in sorted(groups, key=str):
        #print(f"\n[{ds}] C={c} H={h} model={model.split('/')[-1]}")
        #print(f"  {'algorithm':<20}{'MASE':>12}{'wQL':>12}{'MAE':>12}{'n_slices':>10}")
        for algo, (metrics, n) in groups[(ds, c, h, model)].items():
            #print(f"  {algo:<20}{metrics.get('MASE', float('nan')):>12.4f}"
            #      f"{metrics.get('wQL', float('nan')):>12.4f}"
            #      f"{metrics.get('MAE', float('nan')):>12.4f}{n:>10}")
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


def _json_load(path: Path) -> list:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []
    except json.JSONDecodeError as e:
        logger.warning(f"结果文件损坏，汇总跳过: {path} ({e})")
        return []


def stage_comparison(devices: list, checkpoints_root: Path, results_root: Path,
                     variant: str, max_test: int, force_rerun: bool,
                     arms) -> None:
    """阶段②：120 单元五臂对比 + 汇总落盘（ExperimentManager 承担判重/
    pipeline 缓存/失败隔离；本函数只做编排）。"""
    # --- a. 矩阵展开 -------------------------------------------------------------
    units = build_units(str(results_root), variant, max_test, arms)
    for unit in units:                       # 存储资源锚定仓库根（与主线同惯例）
        unit.result_path = str(_resolve(unit.result_path))
        if unit.retrieval.name in LEARNED_ARMS:
            unit.algorithm.checkpoints_root = str(checkpoints_root)
    logger.info(f"②b 矩阵展开完成: {len(units)} 个单元（五臂 × 两数据集 × "
                f"baseline 全网格；可学习臂 variant={variant!r}, max_test={max_test}）")

    # --- b. checkpoint 预检（fail-loud） ------------------------------------------
    logger.info(f"②a' checkpoint 预检: checkpoints_root={checkpoints_root}")
    preflight_checkpoints(units, checkpoints_root)

    # --- c. 系统参数构造（设备 = 执行资源不进身份牌） -----------------------------
    if devices:
        system_config = SystemConfig(
            devices=devices, chronos_device=devices[0],
            lib_build_batch_size=LIB_BUILD_BATCH_SIZE,
        )
    else:
        system_config = SystemConfig(
            chronos_device="cuda:0",
            lib_build_batch_size=LIB_BUILD_BATCH_SIZE,
        )
    logger.info(f"②c 系统参数: devices={system_config.devices or [system_config.chronos_device]}, "
                f"lib_build_batch_size={system_config.lib_build_batch_size}")

    # --- d. 批量执行 + 汇总 --------------------------------------------------------
    manager = ExperimentManager(units, system_config)
    manager.run(skip=not force_rerun)
    logger.info(f"②d 结果根目录: {results_root}（叶子 = <root>/<数据集>/<模型>/<算法>/units.json）")
    records = []
    for fp in sorted(results_root.glob("*/*/*/units.json")):
        records.extend(r for r in _json_load(fp)
                       if isinstance(r, dict) and not layout.is_header(r))
    summarize(records, results_root / "rag_comparison_summary.csv",
              variant=variant)


# ===========================================================================
# 入口
# ===========================================================================
def main() -> None:
    ap = argparse.ArgumentParser(
        description="RAG 完整实验矩阵一键运行器（大规模 cnn 训练 → 四臂对比；自含实现，"
                    "不调用其他 scripts）")
    ap.add_argument("--stage", choices=["all", "train", "comparison"],
                    default="all", help="执行到哪个阶段（all = 两阶段串联）")
    ap.add_argument("--arms", default="",
                    help="逗号分隔的实验臂子串过滤（如 transformer 或 "
                         "cnn,naive_raf；缺省 = 五臂全量 120 单元 + 双族训练"
                         " 48 作业；过滤只缩规模不改口径——训练矩阵只展开"
                         "选中的可学习臂）")
    ap.add_argument("--devices", default="",
                    help="多设备列表（逗号分隔；①② 每设备一个 worker 进程动态分发；"
                         "留空 = 单设备缺省 cuda:0。设备是执行资源不进身份牌）")
    ap.add_argument("--max-test", type=int, default=0,
                    help="② 每单元测试切片上限（0 = 全量；冒烟可设小值）")
    ap.add_argument("--variant", default=TRAIN_VARIANT,
                    help="cnn 模型变体标签（贯通 ① checkpoint leaf 后缀与 ② "
                         "checkpoint 引用；**不同参数集并存的轴**——换超参换"
                         "标签即可并存；空串 = 首轮小模型命名）")
    ap.add_argument("--checkpoints-root", default=DEFAULT_CHECKPOINTS_ROOT,
                    help="checkpoint 分级根目录（相对路径锚定仓库根）")
    ap.add_argument("--results-root", default=DEFAULT_RESULTS_ROOT,
                    help="分级 result 根目录（相对路径锚定仓库根，与主线共用）")
    ap.add_argument("--force-rerun", action="store_true",
                    help="透传 ①②：关闭判重强制重训/重跑")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    _guard_src_sync()

    devices = [d.strip() for d in args.devices.split(",") if d.strip()] or ["cuda:0"]
    checkpoints_root = _resolve(args.checkpoints_root)
    results_root = _resolve(args.results_root)

    arms = [s.strip() for s in args.arms.split(",") if s.strip()]
    if args.stage in ("all", "train"):
        stage_train(devices, checkpoints_root, args.force_rerun, arms)
    else:
        print("[跳过 ① 训练]（--stage 未含 train）")

    if args.stage in ("all", "comparison"):
        stage_comparison(devices, checkpoints_root, results_root,
                         args.variant, args.max_test, args.force_rerun, arms)
    else:
        print("[跳过 ② 对比]（--stage 未含 comparison）")

    print("\n===== 实验链完成（可视化独立运行: "
          "python scripts/analysis/visualize_rag_comparison.py）=====")


if __name__ == "__main__":
    main()
