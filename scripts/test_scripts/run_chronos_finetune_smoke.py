# scripts/test_scripts/run_chronos_finetune_smoke.py
"""
run_chronos_finetune_smoke.py —— 微调全链冒烟（测试程序，NOTE §6.9 目录分工）
==============================================================================

【定位】scripts/test_scripts = 验证项目管线能否正常工作。本脚本 = 微调栈
  的**功能测试**：tiny 预算（单格/单方案/256 样本/1 epoch）跑通
  "样本流组装 → token 化批 → 训练 → 落盘 → registry 引用解析 →
  权重覆盖加载 → 预测输出"全链路，并做机制断言（落盘文件齐全、
  registry 往返一致、预测输出有限、微调权重与基底权重不同——训练确实
  发生了）。CPU 可跑（--device cpu 缺省）。

【运行】
  python scripts/test_scripts/run_chronos_finetune_smoke.py                # CPU
  python scripts/test_scripts/run_chronos_finetune_smoke.py --device cuda:0
"""

import argparse
import logging
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for _p in (str(REPO_ROOT),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

logger = logging.getLogger("run_chronos_finetune_smoke")


def main() -> None:
    ap = argparse.ArgumentParser(description="微调栈全链冒烟（测试口径）")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--checkpoints-root", default="checkpoints_smoke")
    ap.add_argument("--keep", action="store_true",
                    help="保留冒烟产物（缺省结束后删除冒烟树）")
    args = ap.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    import torch

    from rag_tsfm.config.unit_config import ChronosConfig, DataConfig
    from rag_tsfm.models.loader import load_pipeline
    from rag_tsfm.training.chronos_adapt import FinetuneConfig
    from rag_tsfm.training.chronos_adapt.store import (
        finetune_rel_path, registry_model_id)
    from rag_tsfm.training.chronos_adapt.trainer import (
        finetune_one, probe_scope_counts)

    config = FinetuneConfig(
        base_model_id="amazon/chronos-t5-tiny",
        tunable_scope="decoder_only",
        mix_mode="no_mix",
        universe=[DataConfig(
            dataset_name="ETTh", hf_repo="autogluon/chronos_datasets_extra",
            context_length=50, prediction_length=10, freq="H",
            split_method="series", split_ratios=[0.7, 0.1, 0.2], split_seed=42)],
        cells=[(50, 10)],
        reference_policy="random",
        marker_scheme_id="tail_zero1",
        marker_head_len=None, marker_head_value=None,
        marker_tail_len=1, marker_tail_value="zero",
        samples_per_epoch=256, val_samples=64, epochs=1, batch_size=16,
        learning_rate=1e-4, amp=False, train_seed=42, variant="smoke",
        checkpoints_root=args.checkpoints_root,
    )
    logger.info(f"[1/4] 冻结探针 + 微调训练（CPU/GPU 自适应: {args.device}）")
    # [1/4a] 范围冻结探针：三档可训练参数量量级核验（只读统计，无训练；
    # 管线加载一次，探针与训练复用——省一轮加载）
    # torch_dtype 显式 float32：与 finetune_one 内部加载精度一致
    #（ChronosConfig 缺省 bfloat16——CPU 训练不可用且与训练精度漂移）
    pipeline = load_pipeline(
        ChronosConfig(model_id="amazon/chronos-t5-tiny", torch_dtype="float32"),
        args.device)
    probe_counts = probe_scope_counts(pipeline.model.model)   # ChronosModel 包装 → HF T5
    assert (probe_counts["bias_layernorm"] < probe_counts["decoder_only"]
            < probe_counts["full"]), f"三档参数量未单调递增: {probe_counts}"
    logger.info("[1/4] 冻结探针（三档参数量对照）: " + ", ".join(
        f"{k}={v:,}" for k, v in probe_counts.items()))
    result = finetune_one(config, args.device, args.checkpoints_root,
                          pipeline=pipeline)

    rel = finetune_rel_path(config)
    reg_id = registry_model_id(config)
    assert result["logical_name"] == rel, "落盘逻辑名与配置解算不一致"
    for fn in ("checkpoint.pt", "meta.json"):
        assert (Path(args.checkpoints_root) / rel / fn).exists(), f"产物缺失: {fn}"
    logger.info(f"[2/4] 落盘核验 ✓: {rel}（curves/selection 已入 meta）")

    # registry 往返：解析 → 基底一致性 → 权重覆盖加载
    logger.info(f"[3/4] registry 引用解析 + 权重覆盖加载: {reg_id}")
    cc = ChronosConfig(model_id=reg_id, torch_dtype="float32")
    pipeline = load_pipeline(cc, args.device, weights_root=args.checkpoints_root)

    # 基底 vs 微调权重必须不同（训练确实发生——非平凡性断言）
    base = load_pipeline(ChronosConfig(
        model_id=config.base_model_id, torch_dtype="float32"), args.device)
    diff = any(
        not torch.equal(p_ft, p_base)
        for (_, p_ft), (_, p_base) in zip(
            pipeline.model.named_parameters(), base.model.named_parameters()))
    assert diff, "微调权重与基底逐位相同——训练未生效（冒烟失败）"

    # 预测输出有限性（微调管线可正常采样）
    logger.info("[4/4] 微调管线预测核验")
    import numpy as np
    sample_ctx = np.sin(np.linspace(0, 6 * np.pi, 50)).astype(np.float64) * 3.0 + 5.0
    preds = pipeline.predict(
        context=torch.tensor(sample_ctx), prediction_length=10,
        num_samples=8, temperature=1.0, top_k=50, top_p=1.0)
    assert preds.shape[-1] == 10 and bool(np.isfinite(preds.numpy()).all()), \
        "预测输出非法（形状/非有限值）"
    logger.info(f"冒烟通过 ✓（预测形状 {tuple(preds.shape)}，全有限）")

    if not args.keep:
        import shutil
        shutil.rmtree(args.checkpoints_root, ignore_errors=True)
        logger.info(f"冒烟树已清理: {args.checkpoints_root}（--keep 可保留）")


if __name__ == "__main__":
    main()
