# scripts/test_scripts/run_learned_retriever_training.py
"""
run_learned_retriever_training.py —— 可学习检索器训练入口（test_scripts）
===========================================================================

【定位】TODO B 阶段 2：**一条指令**完成全部训练配置的并行训练（决断
  2026-11-29：一条指令跑通由 script 层实现；训练作业由独立
  TrainingManager 多卡编排——训练/实验双 manager 分治，实验侧
  experiment.manager 零改动，唯一交接面 = checkpoint 相对逻辑名）。

【训练矩阵（决断 2026-11-29，两数据集各两组 C/H）】
    ETTh:                    (C=100, H=10), (C=150, H=20)
    monash_tourism_monthly:  (C=15, H=5),   (C=21, H=5)
  其余口径（与实验同源同划分）：
    - series 划分 [0.7, 0.1, 0.2] @ split_seed=42（load_data 同一入口，
      检索器训练池 = 实验建库宇宙，训练分布 = 推理分布）；
    - step_size=1（全部用 1——8 是代码优化前对性能的妥协，已废弃）；
    - CNN 网络族（决断 2026-11-30：算法名 = 网络族名 cnn——一个检索
      算法只负责一类相似的神经网络，规模/层数由参数控制；后续不同
      网络结构各自新建算法子包）；
    - future_mse 标签（立项书 §4.2：标准化 future MSE 最小者为正样本）；
    - selection_metric=valid_loss（D8 建议值；train_loss 备选，双曲线
      全程记录于 meta.json）；
    - gap=0（同序列重叠即剔除，D5 建议规则；可调）；
    - 仅同一数据集内训练（决断 2026-11-30：无跨数据集预训练功能——
      原 init_checkpoint 权重初始化接口已移除）。

【产物】<checkpoints-root>/<数据集>/cnn/C<C>_H<H>_seed<S>/checkpoint.pt
  + meta.json（训练身份牌 + 双曲线 + 选择信息）；运行结束打印全部逻辑名
  ——四方法对比脚本（后续实现）的 cnn 算法配置（CnnRafConfig）直接引用。

【功能边界】
  做：矩阵展开（代码内构造 TrainingConfig，CLI 过滤器只缩规模不改口径）
      → TrainingManager 批量训练（判重预筛/多卡动态分发/失败隔离）→
      产物清单打印。
  不做：实验侧任何逻辑（四方法对比脚本后续实现，消费本脚本产物）；
      环境搭建与依赖安装（NOTE 协议：运行与验收由用户手动执行）。

【运行】（前置：pip install -e . 完成可编辑安装）
  python scripts/test_scripts/run_learned_retriever_training.py \
      --devices cuda:0,cuda:1,cuda:2,cuda:3
  # 可选：--datasets ETTh 过滤；--c-h 100:10,150:20 覆盖 C/H 对；
  #       --force-rerun 强制重训；
  #       --selection train_loss / --gap 0 等超参覆盖（随身份牌进 meta）。
"""

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))   # rag_tsfm 导入前注入仓库根（可编辑安装后为兜底）

from rag_tsfm.config import DataConfig
from rag_tsfm.training.checkpoint_store import checkpoint_rel_path
from rag_tsfm.training.learned_retriever.train_config import TrainingConfig
from rag_tsfm.training.manager import TrainingManager

logger = logging.getLogger("run_learned_retriever_training")

# ---------------------------------------------------------------------------
# 训练矩阵常量（决断 2026-11-29：两数据集各两组 C/H；改动即偏离决断）
# ---------------------------------------------------------------------------
TRAIN_DATASETS = {
    "ETTh": {"hf_repo": "autogluon/chronos_datasets_extra", "freq": "H",
             "pairs": [(100, 10), (150, 20)]},
    "monash_tourism_monthly": {"hf_repo": "autogluon/chronos_datasets", "freq": "M",
                               "pairs": [(15, 5), (21, 5)]},
}

SPLIT_METHOD = "series"                  # 论文唯一划分口径（与实验同源）
SPLIT_RATIOS = [0.7, 0.1, 0.2]
SPLIT_SEED = 42

STEP_SIZE = 1                            # 决断 2026-11-29：全部用 1
GAP = 0                                  # D5 建议默认（重叠即剔除）
ENCODER = "cnn"                          # 决断 2026-11-30：网络族名 = 算法子包名
                                         # （cnn 族；规模/层数参数控制在各族
                                         # model.py 构造缺省，经 hparams 进身份）
LABEL_METHOD = "future_mse"              # 立项书 §4.2 标签口径
EMBEDDING_DIM = 64                       # 检索库低维驻留向量宽度
TEMPERATURE = 0.07                       # InfoNCE τ
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
EPOCHS = 50
SELECTION_METRIC = "valid_loss"          # D8 建议默认（曲线双记录）
TRAIN_SEED = 42                          # 训练专属种子（按用途分离）

DEFAULT_CHECKPOINTS_ROOT = "checkpoints"  # 分级 checkpoint 根目录（仓库根锚定）


def _resolve(path) -> Path:
    """相对路径锚定仓库根（与既有脚本同口径）。"""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def build_training_configs(dataset_filter, c_h_override, overrides: dict) -> list:
    """展开训练矩阵 → list[TrainingConfig]（过滤器只缩规模不改口径；
    overrides 为 CLI 超参覆盖，经 dataclasses.replace 应用——随身份牌进
    meta.json，判重与复现语义自动感知）。"""
    configs = []
    for ds_name, spec in TRAIN_DATASETS.items():
        if dataset_filter and not any(f in ds_name for f in dataset_filter):
            continue
        pairs = c_h_override if c_h_override else spec["pairs"]
        for (c, h) in pairs:
            base = TrainingConfig(
                data=DataConfig(
                    dataset_name=ds_name, hf_repo=spec["hf_repo"],
                    context_length=c, prediction_length=h, freq=spec["freq"],
                    split_method=SPLIT_METHOD, split_ratios=SPLIT_RATIOS,
                    split_seed=SPLIT_SEED,
                ),
                label_method=LABEL_METHOD, encoder=ENCODER,
                embedding_dim=EMBEDDING_DIM, step_size=STEP_SIZE, gap=GAP,
                temperature=TEMPERATURE, batch_size=BATCH_SIZE,
                learning_rate=LEARNING_RATE, epochs=EPOCHS,
                selection_metric=SELECTION_METRIC, train_seed=TRAIN_SEED,
            )
            configs.append(replace(base, **overrides) if overrides else base)
    return configs


def main():
    parser = argparse.ArgumentParser(
        description="可学习检索器训练（多卡并行；独立 TrainingManager 编排）")
    parser.add_argument("--datasets", default="",
                        help="逗号分隔的数据集名子串过滤（如 ETTh,monash_tourism_monthly）")
    parser.add_argument("--c-h", default="",
                        help="覆盖 C:H 对（逗号分隔，如 100:10,150:20；对全部"
                             "选中数据集生效；缺省 = 各数据集登记的两对）")
    parser.add_argument("--devices", default="",
                        help="多设备列表（逗号分隔，如 cuda:0,cuda:1,cuda:2；"
                             "每设备一个 worker 进程动态分发；留空 = 单设备 "
                             "--device 路径）")
    parser.add_argument("--device", default="cuda:0",
                        help="单设备兼容（--devices 留空时的唯一设备）")
    parser.add_argument("--checkpoints-root", default=DEFAULT_CHECKPOINTS_ROOT,
                        help="分级 checkpoint 根目录（<root>/<数据集>/<档位>/"
                             "C<C>_H<H>_seed<S>/；相对路径锚定仓库根）")
    parser.add_argument("--force-rerun", action="store_true",
                        help="关闭判重强制重训（覆盖同身份产物）")
    # —— 训练超参覆盖（缺省 = 本脚本常量区；改动随身份牌进 meta.json）——
    parser.add_argument("--encoder", default=ENCODER, help="编码器档位（model.py 注册表）")
    parser.add_argument("--embedding-dim", type=int, default=EMBEDDING_DIM)
    parser.add_argument("--label-method", default=LABEL_METHOD,
                        help="标签/loss 来源方法名（sample_generator 注册表）")
    parser.add_argument("--gap", type=int, default=GAP,
                        help="gap 约束扩展距离（0 = 同序列重叠即剔除）")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--selection", default=SELECTION_METRIC,
                        choices=["valid_loss", "train_loss"],
                        help="checkpoint 选择准则（best 判据）")
    parser.add_argument("--train-seed", type=int, default=TRAIN_SEED)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    checkpoints_root = str(_resolve(args.checkpoints_root))

    c_h_override = None
    if args.c_h:
        try:
            c_h_override = [tuple(int(v) for v in pair.split(":"))
                            for pair in args.c_h.split(",") if pair.strip()]
        except ValueError:
            raise ValueError(f"--c-h 格式应为 'C:H,C:H'（如 100:10,150:20），实际: {args.c_h!r}")
        for (c, h) in c_h_override:
            if c < 1 or h < 1:
                raise ValueError(f"--c-h 取值必须为正整数对，实际: {(c, h)}")

    overrides = {
        "encoder": args.encoder,
        "embedding_dim": args.embedding_dim,
        "label_method": args.label_method,
        "gap": args.gap,
        "temperature": args.temperature,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "selection_metric": args.selection,
        "train_seed": args.train_seed,
    }

    # --- ① 展开训练矩阵 ---------------------------------------------------------
    configs = build_training_configs(
        [s for s in args.datasets.split(",") if s], c_h_override, overrides)
    if not configs:
        raise ValueError("训练矩阵为空：--datasets 过滤未命中任何数据集")
    logger.info(f"① 矩阵展开完成: {len(configs)} 个训练作业")
    for i, cfg in enumerate(configs):
        logger.info(
            f"    [{i}] {checkpoint_rel_path(cfg)} "
            f"(label={cfg.label_method}, selection={cfg.selection_metric}, "
            f"gap={cfg.gap}, τ={cfg.temperature}, epochs={cfg.epochs})")

    # --- ② 系统资源构造（设备 = 执行资源不进身份；checkpoint root 同理） ---------
    devices = [d.strip() for d in args.devices.split(",") if d.strip()] or [args.device]
    logger.info(f"② 执行资源: devices={devices}, checkpoints_root={checkpoints_root}")

    # --- ③ 批量训练（TrainingManager：判重预筛 → 多卡动态分发 → 失败隔离） -------
    manager = TrainingManager(configs, devices, checkpoints_root)
    trained = manager.run(skip=not args.force_rerun)

    # --- ④ 产物清单（四方法对比脚本引用的逻辑名；含本轮与历史判重跳过产物） -------
    print("\n===== 训练产物清单（LearnedRafConfig.checkpoint 引用逻辑名） =====")
    for cfg in configs:
        rel = checkpoint_rel_path(cfg)
        exists = (_resolve(checkpoints_root) / rel / "checkpoint.pt").exists()
        mark = "✓" if exists else "×"
        note = "（本轮训练）" if any(t["logical_name"] == rel for t in trained) \
            else ("（判重跳过，已存在）" if exists else "（缺失）")
        print(f"  {mark} {rel}{note}")
    print(f"\ncheckpoints 根目录: {checkpoints_root}")


if __name__ == "__main__":
    main()
