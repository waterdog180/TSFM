# src/rag_tsfm/training/chronos_adapt/trainer.py
"""
trainer.py —— Chronos 微调训练循环（自建；vendored 冻结组件的消费者）
====================================================================

【定位】单作业执行体：FinetuneConfig → 样本流 → token 化批 → T5 CE →
  最优权重内存驻留 → 一次性落盘（checkpoint_store 纪律镜像：训练全程
  不落盘，curves/selection 随 meta 记录）。

【批构造口径（逐字镜像 vendored train.py 的 ChronosDataset.to_hf_format
  seq2seq 分支——原始训练管线的数据协议）】
    input_ids, attention_mask, state = tokenizer.context_input_transform(
        left_pad_and_stack(增强上下文批))          # 全窗 mean-abs 缩放——
                                                    #   与评估 pipeline.predict
                                                    #   内部路径一致
    labels, labels_mask = tokenizer.label_input_transform(
        left_pad_and_stack(future 批), state)      # future 用**同一缩放**
                                                    #   （tokenizer_state）
    labels[labels_mask == 0] = -100                # 无效位（含批内 H 补齐
                                                    #   与数据缺失）不进 loss
  model(input_ids=..., attention_mask=..., labels=...) → HF T5 内部右移
  labels 计算 CE（decoder_start_token_id 由模型配置承载）。
  nan 标记的样本：标记位置在增强上下文中即 NaN → tokenizer 记为缺失
  （attention_mask=0）——微调样本与评估输入逐位同构。

【微调参数范围（tunable_scope 开关，决断 2026-12-03）】
  decoder_only    冻结 encoder + lm_head/shared（lm_head 与输入嵌入绑定）
  decoder_lm_head 冻结 encoder（lm_head/shared 随训——固有权衡）
  full            全参（上限对照）

【精度】fp32 主权重 + bf16 autocast（仅 CUDA 生效；CPU 作业 fp32）。
  推理 bf16 冻结口径不受影响——评估加载精度仍由 ChronosConfig.torch_dtype
  承载（registry 加载时按目标 dtype 转换，见 models/loader）。

【选择信号】val token CE（每 epoch 一次，fp32 计算保证稳定）；最优权重
  按 best_val_ce 内存驻留（不落盘中间态）。optimizer 全程单实例（AdamW
  动量状态跨 epoch 连续——不逐 epoch 重建）。
"""

import copy
import logging
import time
from typing import List

import numpy as np
import torch

from rag_tsfm.config.unit_config import ChronosConfig
from rag_tsfm.models.loader import load_pipeline

logger = logging.getLogger(__name__)


def _freeze_by_scope(model, scope: str) -> List[str]:
    """按 scope 冻结参数，返回可训练参数组描述（fail-loud 未知 scope——
    config 层已拦，此处双保险）。"""
    enc = model.encoder
    lm_head = model.lm_head            # HF T5：与 shared 输入嵌入权重绑定
    if scope == "full":
        trainable = ["encoder", "decoder", "lm_head(shared)"]
    elif scope == "decoder_lm_head":
        for p in enc.parameters():
            p.requires_grad_(False)
        trainable = ["decoder", "lm_head(shared)"]
    elif scope == "decoder_only":
        for p in enc.parameters():
            p.requires_grad_(False)
        for p in lm_head.parameters():
            p.requires_grad_(False)
        trainable = ["decoder"]
    elif scope == "bias_layernorm":
        # BitFit 风格轻量适配：全冻结后按名解冻 bias 与 LayerNorm 权重
        #（T5 命名：*.bias 与 *.layer_norm.*；embed/lm_head/主体权重全冻
        # 结。T5 相对注意力偏置表 relative_attention_bias 名含 "bias"——
        # 量级约百级参数，随 bit 级适配解冻，属本口径设计内）。先冻结后
        # 解冻的顺序纪律：分支假设初始全可训练（探针每档先重置）。
        for p in model.parameters():
            p.requires_grad_(False)
        for name, p in model.named_parameters():
            if "bias" in name or "layer_norm" in name:
                p.requires_grad_(True)
        trainable = ["bias", "layer_norm（BitFit 风格轻量适配）"]
    else:
        raise ValueError(f"未知微调范围 '{scope}'")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    logger.info(f"微调范围 {scope}: 可训练参数 {n_train:,}/{n_total:,}（{trainable}）")
    return trainable


def _collate(batch: list, tokenizer, device: str):
    """批 token 化（vendored to_hf_format seq2seq 分支的镜像，见模块头）。

    设备契约（2026-12-04 GPU 训练修正）：vendored _input_transform 在
    **搬移之前**于输入张量设备上计算 attention_mask（~isnan），而 EOS
    追加用 tokenizer.device——输入必须先落到训练设备，否则 concat 错位
    （CPU 冒烟不暴露，GPU 必崩）。ctx/fut 在进 tokenizer 前统一 .to(device)；
    tokenizer.device 由 finetune_one 重申为训练设备（三方一致）。

    future 对齐口径（2026-12-03 冒烟修正）：vendored label_input_transform
    断言 label 长度 == config.prediction_length（tiny=64）——future 以
    **右 NaN 补齐**到该长度：真实 token 落在前 H 个解码位，与推理时
    decoder 从零生成 H 步逐位对齐（predict 的 max_new_tokens=H 即解码位
    0..H-1）；NaN 补齐位经 labels_mask==0 → -100 不进 loss；EOS 目标由
    vendored 追加且恒有效（原训练协议——模型学会"预测段结束即出 EOS"）。
    混格批次（不同 H）逐行掩码，多尺度 future 天然共存。"""
    from chronos_local import left_pad_and_stack_1D
    ctx = left_pad_and_stack_1D([
        torch.as_tensor(b["augmented"], dtype=torch.float32) for b in batch
    ]).to(device)
    input_ids, attention_mask, state = tokenizer.context_input_transform(ctx)
    pred_len = tokenizer.config.prediction_length
    hs = [len(b["future"]) for b in batch]
    if max(hs) > pred_len:
        raise ValueError(
            f"future 长度 {max(hs)} 超出模型 prediction_length {pred_len}"
            f"（cells 几何超出模型预测容量——调整 H 或换基底）")
    rows = []
    for b, h in zip(batch, hs):
        row = np.full(pred_len, np.nan, dtype=np.float64)
        row[:h] = b["future"]
        rows.append(row)
    fut = torch.as_tensor(np.stack(rows), dtype=torch.float32).to(device)
    labels, labels_mask = tokenizer.label_input_transform(fut, state)
    labels = labels.clone()
    labels[labels_mask == 0] = -100
    return {"input_ids": input_ids, "attention_mask": attention_mask,
            "labels": labels}


class _null_ctx:
    """空上下文管理器（autocast 的 CPU no-op 替身）。"""

    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def _run_epoch(model, tokenizer, optimizer, samples: list, batch_size: int,
               device: str, amp: bool, train: bool,
               train_rng: np.random.Generator = None) -> float:
    """单 epoch：train=True 洗牌 + 反传（返回平均 batch loss）；否则
    no-grad 计算 token 加权 CE（fp32——选择信号稳定，不受 autocast 抖动
    影响）。amp 仅 CUDA 训练时生效。"""
    is_cuda = device.startswith("cuda")
    use_amp = bool(amp and is_cuda and train)
    idx = np.arange(len(samples))
    if train and train_rng is not None:
        train_rng.shuffle(idx)
    agg, weight = 0.0, 0
    for s0 in range(0, len(idx), batch_size):
        chunk = [samples[i] for i in idx[s0: s0 + batch_size]]
        batch = [{"augmented": s.augmented, "future": s.future} for s in chunk]
        inputs = _collate(batch, tokenizer, device)
        inputs = {k: v.to(device) for k, v in inputs.items()}   # 幂等（已对齐）
        ctx_mgr = (torch.autocast("cuda", dtype=torch.bfloat16)
                   if use_amp else _null_ctx())
        with ctx_mgr:
            out = model(input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        labels=inputs["labels"])
        if train:
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            agg += float(out.loss.detach())
            weight += 1
        else:
            tok = int((inputs["labels"] != -100).sum())
            agg += float(out.loss.detach()) * tok
            weight += tok
    return agg / max(1, weight)


def probe_scope_counts(model, scopes=("bias_layernorm", "decoder_only", "full")) -> dict:
    """范围冻结探针：逐档应用冻结 → 统计可训练参数量 → 还原全可训练。

    入参契约 = **HF T5 模型**（pipeline.model.model——ChronosModel 包装
    层下的一层；与 finetune_one 的解包口径逐字一致）。传错层级（如直接
    传 ChronosModel 包装器）→ fail-loud 指路，不留 AttributeError 猜谜。

    只读统计（不落盘不训练）；每档先全量重置——冻结分支假设初始全可
    训练，逐档计数不受前一档残留影响；探针结束还原全可训练，后续
    finetune_one 按其 config 重新冻结（无残留）。冒烟侧核验三档参数量
    量级与单调关系（bias_layernorm < decoder_only < full）。"""
    if not (hasattr(model, "encoder") and hasattr(model, "lm_head")):
        raise ValueError(
            "probe_scope_counts 需 HF T5 模型（encoder/lm_head 属性）——"
            "传入疑似 ChronosModel 包装器，应解包为 pipeline.model.model")
    counts = {}
    for scope in scopes:
        for p in model.parameters():
            p.requires_grad_(True)
        _freeze_by_scope(model, scope)
        counts[scope] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    for p in model.parameters():
        p.requires_grad_(True)
    return counts


def finetune_one(config, device: str, checkpoints_root: str, pipeline=None) -> dict:
    """单作业：样本流 → 微调 → 最优权重落盘。返回产物清单条目。

    pipeline 传入时复用（naive_raf/mixed 策略的嵌入源；smoke 链路复用
    同一管线），None = 内部按 base_model_id 加载（fp32 训练精度）。"""
    from rag_tsfm.training.chronos_adapt.samples import build_finetune_samples
    from rag_tsfm.training.chronos_adapt.store import (
        registry_model_id, save_finetune_checkpoint)

    torch.manual_seed(config.train_seed)
    train_cfg = ChronosConfig(
        model_id=config.base_model_id, torch_dtype="float32",
        num_samples=20, temperature=1.0, top_k=50, top_p=1.0, sampling_seed=42)
    pipeline = pipeline or load_pipeline(train_cfg, device)
    tokenizer = pipeline.tokenizer
    model = pipeline.model.model             # ChronosModel 包装 → HF T5
    model.to(device)
    # vendored __post_init__ 契约重申：tokenizer 的张量搬迁目标（eos/centers
    # 等）必须与训练设备一致——手动搬迁内层模型后重申，覆盖加载期快照漂移
    tokenizer.device = torch.device(device)

    trainable_desc = _freeze_by_scope(model, config.tunable_scope)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate)

    t0 = time.monotonic()
    streams = build_finetune_samples(config, device, pipeline=pipeline)
    train_samples, val_samples = streams["train"], streams["val"]

    train_rng = np.random.default_rng([config.train_seed, 7])
    curves = {"train_loss_epoch": [], "val_ce_epoch": [], "epoch_seconds": []}
    best_ce, best_state, best_epoch = float("inf"), None, -1
    for epoch in range(config.epochs):
        model.train()
        te = _run_epoch(model, tokenizer, optimizer, train_samples,
                        config.batch_size, device, config.amp,
                        train=True, train_rng=train_rng)
        model.eval()
        with torch.no_grad():
            vc = _run_epoch(model, tokenizer, optimizer, val_samples,
                            config.batch_size, device, config.amp,
                            train=False)
        curves["train_loss_epoch"].append(te)
        curves["val_ce_epoch"].append(vc)
        curves["epoch_seconds"].append(round(time.monotonic() - t0, 1))
        improved = vc < best_ce
        if improved:
            best_ce, best_epoch = vc, epoch
            best_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.state_dict().items()})
        logger.info(
            f"epoch {epoch + 1}/{config.epochs}: train_loss={te:.4f}, "
            f"val_ce={vc:.4f}{'（最优，已驻留）' if improved else ''}")

    selection = {"best_epoch": best_epoch, "best_val_ce": best_ce,
                 "selection_metric": "val_ce", "scope": trainable_desc}
    path, rel = save_finetune_checkpoint(checkpoints_root, config,
                                         best_state, curves, selection)
    logger.info(
        f"微调完成: '{rel}'（best_epoch={best_epoch}, val_ce={best_ce:.4f}, "
        f"耗时 {time.monotonic() - t0:.0f}s）")
    return {"logical_name": rel, "registry_id": registry_model_id(config),
            "best_epoch": best_epoch, "best_val_ce": best_ce,
            "path": str(path)}
