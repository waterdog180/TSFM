# src/rag_tsfm/training/learned_retriever/train_loop.py
"""
train_loop.py —— 单配置 InfoNCE 训练闭环（单设备；编排归 TrainingManager）
============================================================================

【流程】池样本构建（含标签预计算，sample_generator）→ 编码器构建
  （model_factory 按网络族名分发）→ epoch 外环：查询洗牌（专属 RNG）→
  批内组装（查询 C 段 + 正样本前缀 Cr 段）→ embed → L2 归一化 → 缩放
  点积 logits / τ → 对角正样本交叉熵 → Adam 反传 → epoch 末 train/valid
  双评估（valid 无梯度）→ 记录曲线 → 最优权重**仅内存驻留**（决断
  2026-11-29：硬盘只留最终 best，无中间 checkpoint；中途崩溃 = 无产物，
  从头重训——确定性种子下可复现）→ 训练结束一次性落盘
  （checkpoint_store.save_checkpoint，唯一落盘点）。

【打分口径一致性】训练 logits = 归一化嵌入的缩放点积（cosine × 1/τ）；
  推理检索 = 同款归一化点积 top-k——排序语义一致（τ 只进训练 loss，
  归一化点积的排序对 τ 不敏感）。

【种子纪律】torch.manual_seed(train_seed) 一次性（权重初始化等 torch
  随机源）；查询洗牌用 np.random.default_rng(train_seed) 专属流——与
  实验侧 Chronos sampling_seed 无任何共用（种子按用途分离）。

【泄漏红线执行点】编码器输入只有查询 C 段与正样本前缀 Cr 段
  （gather_windows）；future 只存在于标签矩阵（sample_generator）。
  test_seqs 在训练闭环内断言不消费。

【验证段语义】valid 与 train 序列独立（既有划分规则，D7 决断）→
  验证检索 = 纯跨序列检索，与测试期一致；valid_loss 曲线即"跨序列
  泛化读数"。valid 缺失时的行为：selection_metric='valid_loss' →
  fail-loud（无法执行既定选择准则）；'train_loss' → 豁免（valid_loss
  曲线缺席，警告备案）。
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..checkpoint_store import save_checkpoint
from .model_factory import build_window_encoder
from .train_config import encoder_build_params
from .sample_generator import (
    PoolSamples,
    ValidSamples,
    build_pool_samples,
    build_valid_samples,
    gather_windows,
)
from .train_config import TrainingConfig

logger = logging.getLogger(__name__)


@dataclass
class TrainResult:
    """单配置训练结果（TrainingManager 汇总与入口打印用）。"""
    logical_name: str      # checkpoint 相对逻辑名（实验侧 AlgorithmConfig 引用）
    checkpoint_path: str   # 落盘路径
    best_epoch: int        # 选择准则命中的 epoch（1 起）
    best_metric: float     # best 的准则值
    curves: dict           # {"train_loss": [...], "valid_loss": [...]}


def _run_batches(encoder, samples, query_idx: np.ndarray, config: TrainingConfig,
                 device, optimizer=None) -> float:
    """一轮批消费（训练 = optimizer 非 None 带反传；评估 = 无梯度）。

    query_idx：本轮消费的查询序号（训练 = 洗牌后的池内有效查询；
    评估 = 有效查询顺序全量，不洗牌——评估不引入随机性）。
    批内 <2 条跳过（in-batch 负样本需要 B ≥ 2——单条批的 InfoNCE 恒为
    0，混入会稀释指标）。返回按查询数加权的平均 loss。
    """
    training = optimizer is not None
    c = config.data.context_length
    ctx = torch.enable_grad() if training else torch.no_grad()
    total, weight, batches = 0.0, 0, 0
    for b0 in range(0, len(query_idx), config.batch_size):
        idx = query_idx[b0: b0 + config.batch_size]
        if len(idx) < 2:
            continue
        # 编码器输入 = 查询 C 段 + 各查询正样本的前缀 Cr 段（Cr==C）——
        # future 绝不进入编码器（泄漏红线 1 的执行点）
        q_np = gather_windows(samples.query_seqs, samples.query_refs, idx, c)
        k_np = gather_windows(samples.cand_seqs, samples.cand_refs,
                              samples.positives[idx], c)
        q = torch.as_tensor(q_np, device=device)
        k = torch.as_tensor(k_np, device=device)
        with ctx:
            q_emb = F.normalize(encoder.embed(q), dim=1)
            k_emb = F.normalize(encoder.embed(k), dim=1)
            logits = (q_emb @ k_emb.T) / config.temperature
            loss = F.cross_entropy(logits, torch.arange(len(idx), device=device))
        if training:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total += float(loss.detach()) * len(idx)
        weight += len(idx)
        batches += 1
    if batches == 0:
        raise ValueError("无有效批（有效查询不足 2 条，无法构成 in-batch 负样本）"
                         "——检查训练/验证池规模与 batch_size 配置")
    return total / weight


def train_one(config: TrainingConfig, data: tuple, device_str: str,
              checkpoints_root: str) -> TrainResult:
    """训练一个 TrainingConfig → 训练结束一次性落盘 best checkpoint。

    data = load_data 的 (train_seqs, valid_seqs, test_seqs)；训练只消费
    train/valid，test 断言不消费（泄漏红线：测试序列不进训练闭环任何
    环节）。落盘一致性（同身份幂等覆盖 / 异身份 fail-loud）由
    checkpoint_store 承担；判重跳过逻辑归 TrainingManager 预筛，本函数
    每次调用都会完整训练并落盘。
    """
    if config.selection_metric not in ("valid_loss", "train_loss"):
        raise ValueError(
            f"未知选择准则 '{config.selection_metric}'（支持 valid_loss / train_loss）")
    # 泄漏红线：test_seqs 在训练闭环内零消费——解包仅为对齐 load_data
    # 契约形态；任何对 test 的实际使用都是缺陷（此处刻意不留占位访问）。
    train_seqs, valid_seqs, _ = data

    device = torch.device(device_str)
    torch.manual_seed(config.train_seed)                     # torch 随机源一次性固定
    rng = np.random.default_rng(config.train_seed)           # 查询洗牌专属流

    # --- ① 样本构建（含标签预计算；heavy step，日志在 sample_generator） ----
    pool: PoolSamples = build_pool_samples(train_seqs, config, device)
    valid: Optional[ValidSamples]
    try:
        valid = build_valid_samples(valid_seqs, pool, train_seqs, config, device)
    except ValueError as e:
        if config.selection_metric == "valid_loss":
            raise
        logger.warning(f"验证段不可用，selection_metric='train_loss' 豁免: {e}")
        valid = None

    trainable = np.where(pool.finite.cpu().numpy())[0]
    if len(trainable) < 2:
        raise ValueError(f"训练池有效查询不足 2 条（{len(trainable)}）"
                         f"——无法构成 in-batch 负样本，检查数据与 C/H 配置")

    # --- ② 编码器构建（model_factory 按网络族名分发；未知名 fail-loud） ------
    # 结构参数经 encoder_build_params 按族映射（决断 2026-11-30：各族词汇
    # 各自映射——cnn=channels/kernel_size，transformer=d_model/nhead/...）。
    encoder = build_window_encoder(config.encoder, **encoder_build_params(config))
    encoder = encoder.to(device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=config.learning_rate)

    # --- ③ 训练外环（best 仅内存驻留，决断 2026-11-29） ----------------------
    curves = {"train_loss": [], "valid_loss": []}
    best_metric, best_epoch, best_state = float("inf"), -1, None
    for epoch in range(1, config.epochs + 1):
        perm = rng.permutation(len(trainable))
        encoder.train()
        train_loss = _run_batches(encoder, pool, trainable[perm], config, device, optimizer)
        encoder.eval()
        valid_loss = None
        if valid is not None:
            valid_idx = np.where(valid.finite.cpu().numpy())[0]
            valid_loss = _run_batches(encoder, valid, valid_idx, config, device, None)
        curves["train_loss"].append(train_loss)
        curves["valid_loss"].append(
            valid_loss if valid_loss is not None else float("nan"))

        metric = curves[config.selection_metric][-1]
        improved = np.isfinite(metric) and metric < best_metric
        if improved:
            best_metric, best_epoch = metric, epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in encoder.state_dict().items()}
        logger.info(
            f"epoch {epoch}/{config.epochs}: train_loss={train_loss:.4f}"
            + (f" valid_loss={valid_loss:.4f}" if valid_loss is not None else "")
            + ("  *best*" if improved else ""))

    if best_state is None:
        raise RuntimeError("训练曲线全为 NaN/inf，未产生任何可用 checkpoint"
                           "（检查数据缺失与超参配置）")

    # --- ④ 唯一落盘点：最终 best（checkpoint_store 一致性校验内建） ----------
    selection = {"selection_metric": config.selection_metric,
                 "best_epoch": best_epoch, "best_metric": best_metric}
    path, logical = save_checkpoint(checkpoints_root, config, encoder.hparams(),
                                    best_state, curves, selection)
    logger.info(f"训练完成: {logical} (best_epoch={best_epoch}, "
                f"{config.selection_metric}={best_metric:.4f})")
    return TrainResult(logical_name=logical, checkpoint_path=str(path),
                       best_epoch=best_epoch, best_metric=best_metric, curves=curves)
