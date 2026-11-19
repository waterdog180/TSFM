"""trainer.py — 检索器训练共享基础设施 + 注册表落盘（算法无关）。

D6 归属重划（原 retrieval_training/trainer.py 迁移改造）：

    共享基础设施（本模块）        算法模块所有（RetrievalAlgorithm 类方法）
    ------------------------      ----------------------------------
    窗口抽取 / holdout / seed     build_training_model（构网）
    优化循环 / 日志               training_objective（损失）
    run-N 目录 / manifest 落盘    weight_identity（身份）
    init_from 解析                load_weights（推理期加载）

即：训练侧只认 RetrievalAlgorithm 协议，不感知具体算法；新 NN 检索算法
实现三个类方法即可获得完整训练链路（构网 → 目标 → 身份），共享基础设施
零改动。window_encoder 的 SimCSE/InfoNCE 目标已迁回 window_encoder.py。

落盘协议（weights_registry，与 Chronos 微调产物共用同一骨架）：
    1. run 目录 = <registry_root>/<algo>/run-N（编号最大 + 1，不覆盖）；
    2. 先写 weights.safetensors；
    3. manifest 最后写、原子写（写 .tmp 后 os.replace）——
       "manifest 存在"= 本次 run 提交；训练中途崩溃的残留目录不可见；
    4. sha256 记录权重完整性；
    5. --smoke → status="smoke"，解析器永不选中（防烟测污染 latest）。

幂等与确定性：seed 固定（torch / numpy），holdout 用同一 seed 划分。
"""

import logging
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from RAG_TSFM.config_util import DataConfig, SYS_DEVICE, retrieval_config_snapshot
from RAG_TSFM.retrieval import RETRIEVAL_ALGORITHMS
from RAG_TSFM.training.lifecycle import data_identity_dict
from RAG_TSFM.weights_registry import (
    FINAL,
    SMOKE,
    get_next_run_dir,
    registry_root,
    sha256_file,
    write_manifest,
    WeightManifest,
    WeightResolver,
)

from .config import TrainRunConfig
from .data import extract_windows, load_train_df

logger = logging.getLogger(__name__)


@torch.no_grad()
def _val_loss(algo_cls, model, val_keys, val_futures, val_widx, batch_size, train_config, device, objective_ctx=None) -> float:
    """holdout 上的损失（目标由算法提供，与训练同一目标）。

    注意保持 train 模式（dropout 等随机性开启）：对比类目标在 eval 模式下
    两个视图会退化为相同向量、损失恒为 0、毫无信息量。no_grad 只评估不更新。

    T7：batch 与训练循环同构（keys/futures/window_index 三件套 dict），
    future-label 目标在 holdout 上照常打标签（正样本从全库宇宙挖掘，
    与部署期"查询来自测试、库来自训练"的语义一致）。
    """
    model.train()
    losses = []
    for start in range(0, len(val_keys), batch_size):
        sl = slice(start, start + batch_size)
        batch = {
            "keys": torch.from_numpy(val_keys[sl]).to(device),
            "futures": torch.from_numpy(val_futures[sl]).to(device),
            "window_index": torch.from_numpy(val_widx[sl]).to(device),
        }
        losses.append(
            algo_cls.training_objective(model, batch, train_config, objective_ctx=objective_ctx).item()
        )
    return float(np.mean(losses)) if losses else float("nan")


def _load_state_dict(artifact_path: Path) -> dict:
    """加载既有 run 的权重状态。

    （存量修复：原实现 torch.load 读 safetensors 文件会直接失败，
    init_from 链路从未真正可用；safetensors 优先，.pt/.bin 兜底。）
    """
    if str(artifact_path).endswith(".safetensors"):
        return load_file(str(artifact_path))
    return torch.load(str(artifact_path), map_location="cpu")


def train_retriever(
    data_config: DataConfig,
    retrieval_config: dict,
    train_config: TrainRunConfig,
    status: str = FINAL,
    init_from: str | None = None,
    data=None,
) -> dict:
    """训练任意 needs_weights 检索算法并注册落盘（算法经注册表发现）。

    Args:
        data_config: 与测试期同一份数据配置（保证窗口宇宙同源）
        retrieval_config: 形如 {"name": "window_encoder", "window_encoder":
            WindowEncoderConfig, ...}——与实验 YAML / train_retriever.py
            CLI 同一挂载格式
        train_config: 本次训练行为参数
        status: "final"（默认）或 "smoke"（烟测，解析器跳过）
        init_from: 可选 "run-N"——从注册表既有 run 微调初始化
        data: 可选，显式注入 train_df（合成数据 / 测试场景）；
              None 时经 load_train_df(data_config) 正常加载

    Returns:
        {"run_id", "run_dir", "namespace", "n_windows", "final_train_loss",
         "val_loss", "status"}
    """
    if status not in (FINAL, SMOKE):
        raise ValueError(f"status 只允许 final/smoke，实际 {status!r}")

    # --- 算法解析（协议三件套：构网 / 目标 / 身份，全部归算法模块） ---
    name = retrieval_config.get("name")
    algo_cls = RETRIEVAL_ALGORITHMS.get(name) if name else None
    if algo_cls is None:
        raise ValueError(
            f"retrieval_config.name={name!r} 未注册（或为哨兵），可训练算法: "
            f"{sorted(RETRIEVAL_ALGORITHMS)}"
        )
    if not algo_cls.needs_weights:
        raise ValueError(f"算法 '{name}' needs_weights=False：无权重可训练")
    mounted = retrieval_config.get(name)
    if mounted is None:
        raise KeyError(f"retrieval_config 缺少挂载的算法 Config 子段 '{name}'")

    device = train_config.resolved_device(SYS_DEVICE)
    torch.manual_seed(train_config.seed)
    np.random.seed(train_config.seed)

    # --- 数据：与测试期同源的 train_df → 窗口宇宙（含 future / meta，T7） ---
    train_df = data if data is not None else load_train_df(data_config)
    keys, values, window_meta = extract_windows(
        train_df,
        key_len=data_config.max_history,
        value_len=data_config.prediction_length,
        step=train_config.window_step,
        max_windows=train_config.max_windows,
        return_meta=True,
    )
    # future = value 的后 H 步：仅打标签用（future-label 目标），
    # 永不进编码器输入（§8 防泄漏红线）。
    futures = values[:, data_config.max_history :]

    # --- holdout（val loss 用，同一 seed 可复现）---
    # order 上的位置即"全局窗口下标"——batch 的 window_index 用它做
    # 自排斥（future-label 目标排除查询自身）与同序列近邻排除。
    rng = np.random.RandomState(train_config.seed)
    order = rng.permutation(len(keys))
    n_val = int(len(keys) * train_config.holdout_ratio)
    if n_val < 1:
        n_val = 1 if len(keys) > 1 else 0
    val_keys = keys[order[:n_val]]
    val_futures = futures[order[:n_val]]
    val_widx = order[:n_val]
    train_keys = keys[order[n_val:]] if n_val < len(keys) else keys
    train_futures = futures[order[n_val:]] if n_val < len(keys) else futures
    train_widx = order[n_val:] if n_val < len(keys) else order

    # --- 模型（构网归算法；训练侧不感知网络结构） ---
    model = algo_cls.build_training_model(mounted, dropout=train_config.dropout).to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )

    if init_from is not None:
        # 微调链：从注册表既有 run 加载初始化（train() 重新打开）
        resolution = WeightResolver(name).resolve_by_ref(init_from)
        model.load_state_dict(_load_state_dict(resolution.artifact_path))
        logger.info(f"init_from={init_from} → {resolution.run_dir}")

    # --- 目标伴生数据（T7）：算法自决是否需要（SimCSE → None） ---
    # 在模型构建之后调用（ctx 需挪到训练设备）；在训练循环之前构建一次。
    objective_ctx = algo_cls.build_objective_context(
        keys, futures, train_config, window_meta, device
    )

    # --- 训练循环（目标归算法；基础设施只管优化与日志） ---
    n = len(train_keys)
    if n < 2:
        raise ValueError(f"训练窗口不足（{n} < 2）：批内对比类目标需要负样本")
    final_loss = float("nan")
    for step in range(1, train_config.max_steps + 1):
        idx = torch.randint(0, n, (min(train_config.batch_size, n),))
        sel = idx.numpy()
        batch = {
            "keys": torch.from_numpy(train_keys[sel]).to(device),
            "futures": torch.from_numpy(train_futures[sel]).to(device),
            "window_index": torch.from_numpy(train_widx[sel]).to(device),
        }
        loss = algo_cls.training_objective(model, batch, train_config, objective_ctx=objective_ctx)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        final_loss = loss.item()
        if step % train_config.log_steps == 0 or step == train_config.max_steps:
            logger.info(
                f"step {step}/{train_config.max_steps} loss={final_loss:.4f}"
                + (f"（objective={train_config.objective}）" if train_config.objective != "simcse" else "")
            )

    val_loss = (
        _val_loss(
            algo_cls, model, val_keys, val_futures, val_widx,
            train_config.batch_size, train_config, device,
            objective_ctx=objective_ctx,
        )
        if len(val_keys) >= 2
        else float("nan")
    )

    # --- 落盘：先权重，manifest 最后（提交点）---
    algo = algo_cls(mounted)  # 只为 weight_identity / config_class
    identity = algo.weight_identity(data_config)
    if identity is None:
        raise RuntimeError(f"{name} 声明 needs_weights=True 但 weight_identity 返回 None")

    namespace = name
    run_dir = get_next_run_dir(registry_root() / namespace)
    run_dir.mkdir(parents=True, exist_ok=True)
    weights_path = run_dir / "weights.safetensors"
    save_file(model.state_dict(), str(weights_path))

    manifest_payload = {
        "algo": namespace,
        "run_id": run_dir.name,
        "identity": identity,
        "config_snapshot": retrieval_config_snapshot(retrieval_config),
        "data_identity": {
            **data_identity_dict(data_config),
            "window_step": train_config.window_step,
        },
        "train_meta": {
            **train_config.meta(),
            "n_windows": len(keys),
            "final_train_loss": final_loss,
            "val_loss": val_loss,
        },
        "artifact": weights_path.name,
        "status": status,
        "sha256": sha256_file(weights_path),
        "init_from": init_from,
    }
    write_manifest(run_dir, WeightManifest(**manifest_payload))
    logger.info(
        f"run 已注册: {run_dir} (status={status}, val_loss={val_loss:.4f})"
    )

    return {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "namespace": namespace,
        "n_windows": len(keys),
        "final_train_loss": final_loss,
        "val_loss": val_loss,
        "status": status,
    }
