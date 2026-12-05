# scripts/experiment_scripts/run_chronos_finetune.py
"""
run_chronos_finetune.py —— 混合/单集宇宙 Chronos 微调一键运行器（正式口径）
============================================================================

【定位（决断 2026-12-03，用户拍板；NOTE §6.9 目录分工）】experiment_scripts
  = 正式实验管理。首轮口径 = ETTh 单数据集（no_mix）× 3 几何格
  (50,10)/(100,15)/(150,20) × 7 个 marker 方案 × random 参考策略 ×
  decoder_only——只负责**微调的实现**（训练产物落盘 + registry 引用串
  交付）；评估矩阵（五臂 × registry 引用）留后续轮。

【marker 方案轴（适配任意方案——方案表内联自 run_marker_ablation.ARMS
  的同词汇规格，scripts 独立纪律：不 import 消融脚本，改动须人工对照
  其 ARMS 锚点）】本轮 7 档（用户拍板）：none / tail_nan1 / tail_zero1 /
  tail_zero4 / tail_fmax1 / head_zero1 / head_zero4。模块层（chronos_
  adapt）只消费四 marker 字段——新增/替换方案 = 改本表。

【产物】<checkpoints_root>/finetune/chronos1-tiny/<方案>_<策略>_s<seed>_v1/
  （checkpoint.pt + meta.json——meta 即 registry 登记）；结束时打印每个
  产物的 ChronosConfig.model_id 引用串（评估侧直接填入，示例见 tail）。

【运行】
  python scripts/experiment_scripts/run_chronos_finetune.py --dry-run
  python scripts/experiment_scripts/run_chronos_finetune.py \
      --devices cuda:2,cuda:5 [--schemes tail_zero4,none] [--policy random]
      [--epochs 3] [--samples-per-epoch 20000] [--force-rerun]
"""

import argparse
import logging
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

from rag_tsfm.config.unit_config import DataConfig  # noqa: E402

logger = logging.getLogger("run_chronos_finetune")

# ---------------------------------------------------------------------------
# 矩阵常量（自含定义——NOTE §6.9 禁止脚本互调）
# ---------------------------------------------------------------------------
DEFAULT_RESULTS_ROOT = "checkpoints"       # 微调产物根（与检索 checkpoint 同根）

BASE_MODEL_ID = "amazon/chronos-t5-tiny"   # NOTE §6.6：无特别指定一律 tiny

# 首轮宇宙（no_mix：与最终预测相同的数据集；多集混合待用户定夺后在此扩）
DATASET_SPECS = {
    "ETTh": {"hf_repo": "autogluon/chronos_datasets_extra", "freq": "H"},
}
UNIVERSE = "ETTh"
CELLS = [(50, 10), (100, 15), (150, 20)]   # C 三档 × H 三档全覆盖（决断 2026-12-03）
CHRONOS_MAX_CONTEXT = 512                  # augmented 总长防线（镜像消融脚本）

# marker 方案表（scheme_id → (head_len, head_mode, tail_len, tail_mode)；
# 与 run_marker_ablation.ARMS 逐条同词汇——锚点："ARMS"）
SCHEMES = {
    "none":       (None, None,        None, None),
    "tail_nan1":  (None, None,        1, "nan"),        # 隐形标记（机制对照）
    "tail_zero1": (None, None,        1, "zero"),       # junction 薄
    "tail_zero4": (None, None,        4, "zero"),       # junction 厚
    "tail_fmax1": (None, None,        1, "float_max"),  # 对抗性负对照
    "head_zero1": (1, "zero",         None, None),      # 起点标记薄
    "head_zero4": (4, "zero",         None, None),      # 起点标记厚
}

REFERENCE_POLICY = "random"                # 首轮口径（用户拍板；naive_raf/mixed 为可选开关）
MIX_MODE = "no_mix"                        # 首轮口径（用户决断：字符串开关预留 cross_*）
TRAIN_SEED = 42
VARIANT = "v1"                             # 首轮轮次标签（空串 = 无后缀）

SAMPLES_PER_EPOCH = 20000                  # 训练预算缺省（--samples-per-epoch 覆盖）
VAL_SAMPLES = 2000
EPOCHS = 3
BATCH_SIZE = 64
LEARNING_RATE = 1e-4


# ---------------------------------------------------------------------------
# src 同步守卫（fail-loud；chronos_adapt 成套配套的部署校验）
# ---------------------------------------------------------------------------
def _guard_src_sync() -> None:
    """微调栈的部署校验（部分同步防线——2026-11-30 四次事故同源形态）。
    四道**行为探针**（比裸导入更强）：
      ① chronos_adapt 成套模块存在且关键入口符号在位；
      ② FinetuneConfig 校验路径生效（marker 四字段 ↔ build_segment_markers
         共享校验；segment_markers 解析返回）；
      ③ identity_compatible 演进容忍生效（模拟"缺尾字段的旧 meta 存档"
         须被容忍——防判重预筛退化为全等比对的旧版形态）；
      ④ registry 解析 + layout 分支行为正确（构造 → 解析 → model_dir）。
    torch 需可导入（trainer 模块级依赖），无 GPU 亦可 --dry-run。"""
    try:
        from rag_tsfm.training.chronos_adapt import FinetuneConfig
        from rag_tsfm.training.chronos_adapt import manager, samples, store, trainer
        from rag_tsfm.models import registry
        from rag_tsfm.result import layout
        from rag_tsfm.training.checkpoint_store import identity_compatible
    except ImportError as e:
        raise SystemExit(
            f"src 版本过旧: 微调栈配套模块缺失（{e.__class__.__name__}: {e}）\n"
            "——请全量同步 src/rag_tsfm/（training/chronos_adapt/ 五模块 + "
            "models/registry.py + loader registry 分支 + layout 分支）。")

    # 探针①：模块面（关键入口符号在位）
    for mod, fn in ((samples, "build_finetune_samples"),
                    (trainer, "finetune_one"),
                    (store, "save_finetune_checkpoint"),
                    (manager, "FinetuneManager")):
        if not hasattr(mod, fn):
            raise SystemExit(
                f"src 版本过旧: chronos_adapt.{mod.__name__.rsplit('.', 1)[-1]}"
                f" 缺少入口 '{fn}'——请全量同步 src/rag_tsfm/。")

    # 探针②：config 校验路径（marker 四字段走共享 build_segment_markers）
    probe_cfg = FinetuneConfig(
        universe=[DataConfig(
            dataset_name=UNIVERSE, hf_repo=DATASET_SPECS[UNIVERSE]["hf_repo"],
            context_length=CELLS[0][0], prediction_length=CELLS[0][1],
            freq=DATASET_SPECS[UNIVERSE]["freq"],
            split_method="series", split_ratios=[0.7, 0.1, 0.2], split_seed=42)],
        cells=list(CELLS), marker_scheme_id="probe",
        marker_tail_len=1, marker_tail_value="zero")
    if probe_cfg.segment_markers().tail_len != 1:
        raise SystemExit(
            "src 版本过旧: FinetuneConfig.segment_markers 解析行为不符"
            "——请全量同步 src/rag_tsfm/training/chronos_adapt/。")

    # 探针③：identity_compatible 演进容忍（缺尾字段的旧 meta 存档须容忍）
    from rag_tsfm.training.chronos_adapt.store import meta_identity as _mi
    expected = _mi(probe_cfg, {})
    stored_like = {"config": dict(list(expected["config"].items())[:-1]),
                   "encoder_hparams": {}}
    if not identity_compatible(stored_like, expected):
        raise SystemExit(
            "src 版本过旧: identity_compatible 未按演进容忍口径工作（判重预筛"
            "退化为全等比对形态）——请全量同步 src/rag_tsfm/training/"
            "checkpoint_store.py。")

    # 探针④：registry ↔ layout 全链
    probe_id = f"registry:{BASE_MODEL_ID}|finetune/chronos1-tiny/probe_s42_v1"
    if layout.model_dir(probe_id) != "chronos1-tiny-ft":
        raise SystemExit(
            "src 版本过旧: layout.model_dir 缺 registry 分支"
            f"（探针 {probe_id!r} 应解出 'chronos1-tiny-ft'）——请全量同步 "
            "src/rag_tsfm/result/layout.py。")
    base, rel = registry.parse_registry_model_id(probe_id)
    if base != BASE_MODEL_ID or not rel.startswith("finetune/"):
        raise SystemExit(
            "src 版本过旧: models/registry 解析行为不符——请全量同步。")


# ---------------------------------------------------------------------------
# 矩阵展开（唯一常量源：方案 × 宇宙 × 几何 → FinetuneConfig）
# ---------------------------------------------------------------------------
def build_finetune_configs(schemes, policy, scopes, samples_per_epoch,
                           val_samples, epochs, batch_size, lr, variant,
                           seed) -> list:
    """展开微调矩阵：marker 方案 × 可训练参数范围（2026-12-04 扩充：
    7 方案 × 3 档 = 21 作业；判重幂等——已落盘同身份产物自动跳过）。"""
    from rag_tsfm.training.chronos_adapt import FinetuneConfig  # 守卫先行后才可达
    from rag_tsfm.training.chronos_adapt.config import TUNABLE_SCOPES
    bad = [sc for sc in scopes if sc not in TUNABLE_SCOPES]
    if bad:
        raise ValueError(f"未知微调范围 {bad}（支持: {list(TUNABLE_SCOPES)}）")
    dc = DataConfig(
        dataset_name=UNIVERSE, hf_repo=DATASET_SPECS[UNIVERSE]["hf_repo"],
        context_length=CELLS[0][0], prediction_length=CELLS[0][1],
        freq=DATASET_SPECS[UNIVERSE]["freq"],
        split_method="series", split_ratios=[0.7, 0.1, 0.2], split_seed=42,
    )
    configs = []
    for scope in scopes:
        for scheme_id in schemes:
            head_len, head_mode, tail_len, tail_mode = SCHEMES[scheme_id]
            configs.append(FinetuneConfig(
                base_model_id=BASE_MODEL_ID,
                tunable_scope=scope,
                mix_mode=MIX_MODE,
                universe=[dc],
                cells=list(CELLS),
                reference_policy=policy,
                step_size=1,
                marker_scheme_id=scheme_id,
                marker_head_len=head_len,
                marker_head_value=head_mode,
                marker_tail_len=tail_len,
                marker_tail_value=tail_mode,
                samples_per_epoch=samples_per_epoch,
                val_samples=val_samples,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=lr,
                amp=True,
                train_seed=seed,
                variant=variant,
                checkpoints_root=DEFAULT_RESULTS_ROOT,
            ))
    return configs


def main() -> None:
    ap = argparse.ArgumentParser(
        description="混合/单集宇宙 Chronos 微调运行器（正式口径；marker 方案任意可配）")
    ap.add_argument("--devices", default="cuda:0",
                    help="训练设备列表（逗号分隔；作业级并行，每设备一个 spawn worker）")
    ap.add_argument("--schemes", default=",".join(SCHEMES),
                    help=f"逗号分隔 marker 方案（可选: {sorted(SCHEMES)}；缺省全 7 档）")
    ap.add_argument("--policy", default=REFERENCE_POLICY,
                    choices=["random", "naive_raf", "mixed"],
                    help="参考来源策略（首轮口径 random）")
    ap.add_argument("--mixed-ratio", type=float, default=0.5,
                    help="mixed 策略下 random 参考占比")
    ap.add_argument("--scopes", default="bias_layernorm,decoder_only,full",
                    help="逗号分隔微调参数范围（可选: bias_layernorm/"
                         "decoder_only/decoder_lm_head/full；缺省三档参数量"
                         "对照=21 作业）")
    ap.add_argument("--samples-per-epoch", type=int, default=SAMPLES_PER_EPOCH)
    ap.add_argument("--val-samples", type=int, default=VAL_SAMPLES)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--variant", default=VARIANT,
                    help="checkpoint leaf 变体后缀（不同参数集并存轴；空串 = 无后缀）")
    ap.add_argument("--train-seed", type=int, default=TRAIN_SEED)
    ap.add_argument("--checkpoints-root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--filter-check", default="",
                    help="--infer-check 的产物过滤（rel 子串）")
    ap.add_argument("--infer-check", action="store_true",
                    help="训练批次结束后立即对本根下全部产物做预测推理核验"
                         "（同 run_chronos_finetune_infer_check.py；任一失败退出码 1）")
    ap.add_argument("--force-rerun", action="store_true",
                    help="关闭判重（同身份产物强制重训覆盖）")
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印矩阵与产物路径，不启动训练（无 torch 依赖）")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    _guard_src_sync()

    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    unknown = [s for s in schemes if s not in SCHEMES]
    if unknown:
        raise SystemExit(f"未知 marker 方案: {unknown}（可选: {sorted(SCHEMES)}）")

    from rag_tsfm.training.chronos_adapt.store import (
        finetune_rel_path, registry_model_id)
    scopes = [sc.strip() for sc in args.scopes.split(",") if sc.strip()]
    configs = build_finetune_configs(
        schemes, args.policy, scopes, args.samples_per_epoch,
        args.val_samples, args.epochs, args.batch_size, args.lr,
        args.variant, args.train_seed)

    print(f"{'=' * 72}\n微调矩阵: {len(configs)} 作业"
          f"（universe={UNIVERSE} no_mix, cells={CELLS}, policy={args.policy}, "
          f"scopes={scopes}, epochs={args.epochs}, "
          f"samples/epoch={args.samples_per_epoch}, seed={args.train_seed}）")
    for i, cfg in enumerate(configs):
        print(f"  [{i}] {cfg.marker_scheme_id:<11} {cfg.tunable_scope:<14} → "
              f"{Path(args.checkpoints_root) / finetune_rel_path(cfg)}\n"
              f"       model_id = {registry_model_id(cfg)}")
    print(f"{'=' * 72}")
    if args.dry_run:
        print("--dry-run：矩阵打印完毕，未启动训练")
        return

    from rag_tsfm.training.chronos_adapt.manager import FinetuneManager
    manager = FinetuneManager(configs, args.devices, args.checkpoints_root)
    results = manager.run(skip=not args.force_rerun)

    print(f"\n{'=' * 72}\n微调产物清单（评估侧引用方式）:")
    for entry in results:
        cfg = configs[entry["idx"]]
        print(f"  [{entry['idx']}] {cfg.marker_scheme_id:<11} "
              f"{cfg.tunable_scope:<14} "
              f"best_epoch={entry.get('best_epoch', '?')} → "
              f"ChronosConfig(model_id=\"{registry_model_id(cfg)}\")")
    print("评估侧把上列 model_id 填入 UnitConfig.chronos.model_id 即进入现有"
          " config 体系（layout 落 chronos1-tiny-ft 共文件目录，身份牌区分）。\n"
          "评估矩阵（五臂 × registry 引用 × marker 配对校验）留后续轮。")

    if args.infer_check:
        from run_chronos_finetune_infer_check import verify_products
        print(f"\n{'=' * 72}\n预测推理核验（--infer-check，首设备 {args.devices.split(',')[0].strip()}）:")
        outcomes = verify_products(
            checkpoints_root=args.checkpoints_root,
            device=args.devices.split(",")[0].strip(),
            filter_sub=args.filter_check or "")
        failed = [r for r in outcomes if not r["ok"]]
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
