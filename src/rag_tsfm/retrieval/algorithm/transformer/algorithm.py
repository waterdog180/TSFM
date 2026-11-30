# src/rag_tsfm/retrieval/algorithm/transformer/algorithm.py
"""
transformer/algorithm.py —— Transformer 检索器：训练编码器低维嵌入库 +
cosine top-k 检索
==========================================================================

【定位（TODO B 阶段 5，决断 2026-11-30 用户拍板）】第 2 个训练型检索
  算法（网络族 = 小型 Transformer，见本子包 model.py）。**逐项镜像
  cnn/algorithm.py 的形态与数值口径**（低维驻留 EmbeddedLibrary + 查询
  分块编码 + 归一化点积 + numpy argmax top-1），唯一差异 = 编码器族
  （checkpoint 族校验 "transformer" + 按本族 hparams 重建）——检索形态
  与打分语义与 cnn 完全同构，四/五臂对比的同臂可比性由此保证。

【与 cnn 的形态共性】嵌入是全局池化后的 d 维向量（建库期一次性预编码
  全库并 GPU 驻留）；检索期查询分块编码 → 与全库矩阵乘 → CPU numpy
  argmax 合并 top-1。Transformer 前向逐行独立（实例归一化 / attention /
  池化均无跨行运算）——嵌入与批分组无关、分块无关的口径 a/c 与 cnn
  同样成立；打分口径 b 逐字相同。
  泄漏口径：编码器输入只有查询上下文段与库前缀段（训练口径 Cr==C），
  命中的 future 段由共享层按引用现还原（本算法不经手窗口内容交付）。

【约束与校验（fail-loud，镜像 cnn 口径）】
  - top_k 仅接受 1（论文口径 top_n=1；k>1 确定性实现留待解除时设计）；
  - Cr == C（与 cnn/naive_raf 对齐；不等长适配机制 TODO）；
  - checkpoint 结构校验（构建期）：meta 身份的网络族必须为 "transformer"
    （跨族权重不可加载）+ 编码器结构超参与当前 model.py 重建实例逐项
    全等（结构漂移即不可加载权重）；
  - 建库空引用 / 检索前未建库 / 建库状态跨单元复用 → 一律报错。
"""

import logging
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from rag_tsfm.training.checkpoint_store import load_checkpoint

from ..base import RetrievalAlgorithmBase
from ...windows import enumerate_library_windows
from ...library import EmbeddedLibrary
from .model import build_encoder

logger = logging.getLogger(__name__)


@dataclass
class TransformerRafConfig:
    """Transformer 检索器算法独立参数（挂 unit_config.algorithm；经工厂
    注册表发现）。字段语义与 CnnRafConfig 逐字同构（checkpoint 逻辑名、
    分级根目录、库窗口步长）；网络结构不进本配置——随 checkpoint 的
    meta 身份走（构建期从 meta 重建编码器并逐项校验结构超参）。"""
    checkpoint: str
    checkpoints_root: str = "checkpoints"
    step_size: int = 1


class TransformerRafAlgorithm(RetrievalAlgorithmBase):
    """Transformer 检索器：训练编码器低维嵌入库（GPU 驻留）+ cosine
    top-1 检索（镜像 CnnRafAlgorithm，唯一差异 = 编码器族）。"""

    # 系统资源参数（镜像 cnn 族思路：不影响实验结果，模块常量非配置字段）
    SCORE_BUDGET_BYTES = 4 << 30   # 4 GiB：单查询块分数矩阵（q_chunk × N fp32）
    QUERY_EMBED_BATCH = 4096       # 查询编码微批上限

    def __init__(self, config: TransformerRafConfig, top_k: int, pipeline):
        self.config = config
        self.top_k = top_k          # 每查询检索条数（RetrievalConfig 通用参数，工厂注入）
        self._pipeline = pipeline   # Chronos 管线（设备口径借其落位；编码归本算法）
        # 设备：与 Chronos 管线同设备落位（manager 为每 worker 绑定单设备）
        self._device = getattr(getattr(pipeline, "tokenizer", None), "device", None) or torch.device("cuda")
        # checkpoint 恢复（构建期 fail-loud：产物缺失/族不符/结构漂移早于
        # 建库暴露）；算法实例即单元生命周期，权重随实例装载、不跨单元复用。
        self._encoder = self._load_encoder()
        self._prefix_length = None  # Cr：检索窗口上下文段（build_library 装载校验）

    # ------------------------------------------------------------------
    # 构建：工厂入口 + checkpoint 恢复
    # ------------------------------------------------------------------
    @classmethod
    def build(cls, retrieval_config, algorithm_config, pipeline):
        """工厂构建入口：top_k 取自 RetrievalConfig 通用参数（论文口径
        top_n=1，k>1 构建期拦截——镜像 naive_raf / cnn）。"""
        top_k = getattr(retrieval_config, "top_k", None)
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"transformer 需要 RetrievalConfig.top_k >= 1，实际 {top_k}")
        if top_k != 1:
            raise ValueError(
                f"transformer 仅支持 top_k=1（论文口径 top_n=1；top_n>1 为已知"
                f"偏差，确定性 top-k 实现留待解除该口径时设计），实际 {top_k}"
            )
        return cls(algorithm_config, top_k, pipeline)

    def _load_encoder(self):
        """从 checkpoint 恢复编码器（结构校验内建；权重 CPU 加载后落位设备）。

        校验三道（镜像 cnn）：网络族 = transformer（meta 身份）→ 结构超参
        齐全 → 重建实例的 hparams 与 meta 逐项全等（结构漂移即不可加载，
        fail-loud）。"""
        loaded = load_checkpoint(self.config.checkpoints_root, self.config.checkpoint)
        meta = loaded["meta"]
        identity = (meta or {}).get("identity") or {}
        family = (identity.get("config") or {}).get("encoder")
        if family != "transformer":
            raise ValueError(
                f"checkpoint '{self.config.checkpoint}' 的网络族为 '{family}'，"
                f"transformer 算法只能加载 transformer 族训练产物（跨族权重不可加载）")
        hp = dict(identity.get("encoder_hparams") or {})
        missing = [k for k in ("embedding_dim", "d_model", "nhead", "num_layers",
                               "dim_feedforward", "dropout", "max_len") if k not in hp]
        if missing:
            raise ValueError(
                f"checkpoint meta 缺少编码器结构超参字段: {missing}")
        encoder = build_encoder(
            embedding_dim=hp["embedding_dim"], d_model=hp["d_model"],
            nhead=hp["nhead"], num_layers=hp["num_layers"],
            dim_feedforward=hp["dim_feedforward"], dropout=hp["dropout"],
            max_len=hp["max_len"],
        )
        if encoder.hparams() != hp:
            raise ValueError(
                "checkpoint 编码器结构超参与当前重建实例不一致（结构漂移，"
                f"不可加载权重）:\n  meta: {hp}\n  当前: {encoder.hparams()}")
        encoder.load_state_dict(loaded["state_dict"])
        encoder = encoder.to(self._device).eval()
        id_cfg = identity.get("config") or {}
        id_data = id_cfg.get("data") or {}
        selection = meta.get("selection") or {}
        logger.info(
            f"transformer 编码器已恢复: '{self.config.checkpoint}' "
            f"(训练溯源: dataset={id_data.get('dataset_name')}, "
            f"C={id_data.get('context_length')}, H={id_data.get('prediction_length')}, "
            f"seed={id_cfg.get('train_seed')}, best_epoch={selection.get('best_epoch')}; "
            f"hparams={encoder.hparams()}; device={self._device})")
        return encoder

    # ------------------------------------------------------------------
    # 建库：枚举引用 → 全库前缀段预编码 → L2 归一化低维嵌入库（GPU 驻留）
    # ------------------------------------------------------------------
    @torch.no_grad()
    def build_library(self, train_seqs, context_length: int, prediction_length: int, lib_build_batch_size: int):
        """建库（单元内一次）——镜像 cnn 族同名片（枚举/编码/归一化/驻留
        语义逐字同构；编码器换本族实例）。空训练库 fail-loud。"""
        self._prefix_length = context_length
        refs = enumerate_library_windows(
            train_seqs, context_length, prediction_length, self.config.step_size,
        )
        if not refs:
            raise ValueError("训练库为空：没有任何可枚举的候选窗口（检查数据集与 Cr/Hr 配置）")

        started = time.perf_counter()
        emb_rows = []
        batch = max(1, int(lib_build_batch_size))
        for i in range(0, len(refs), batch):
            chunk_refs = refs[i: i + batch]
            windows = np.stack([
                train_seqs[series_idx][start: start + context_length]
                for series_idx, start in chunk_refs
            ])
            emb = self._encoder.embed(
                torch.as_tensor(windows, dtype=torch.float32, device=self._device)
            )
            emb_rows.append(F.normalize(emb, dim=1))
        lib_emb = torch.cat(emb_rows, dim=0)        # (N, d) fp32 归一化，GPU 驻留
        elapsed = time.perf_counter() - started
        logger.info(
            f"transformer 库编码完成（低维驻留）: {len(refs)} 窗口 → "
            f"{tuple(lib_emb.shape)} fp32 归一化 GPU 驻留 "
            f"(编码微批 {batch}, 耗时 {elapsed:.1f}s)"
        )
        return EmbeddedLibrary(refs=refs, embeddings=lib_emb)

    # ------------------------------------------------------------------
    # 批检索：查询分块编码 → 与全库矩阵乘（cosine）→ numpy argmax top-1
    # ------------------------------------------------------------------
    @torch.no_grad()
    def resolve_hits(self, query_windows, library: EmbeddedLibrary) -> list:
        """全部查询的批检索（单元内一次）——镜像 cnn 族同名片（分块粒度/
        打分/平局取小引用序号口径逐字同构；编码器换本族实例）。"""
        if library is None or len(library) == 0:
            raise RuntimeError("transformer 检索前必须先 prepare 建库（管线三段式契约）")
        if self._encoder is None:
            raise RuntimeError("transformer 编码器未装载（算法实例被跨单元复用或构建异常）")
        if not query_windows:
            return []

        # 当前实验口径：Cr == C（与 cnn/naive_raf 对齐；不等长适配 TODO）。
        for qw in query_windows:
            if len(qw) != self._prefix_length:
                raise RuntimeError(
                    f"transformer 要求 Cr == C（当前实验口径），实际 "
                    f"Cr={self._prefix_length}, 查询上下文长度 C={len(qw)}；"
                    f"不等长适配机制见 TODO"
                )

        refs = library.refs
        n = len(refs)
        lib_emb = library.embeddings            # (N, d) fp32 归一化，GPU 驻留
        q = len(query_windows)
        # 查询分块粒度：打分预算 ∩ 编码微批上限（与 cnn 同式）
        q_chunk = max(1, min(q, self.QUERY_EMBED_BATCH,
                             self.SCORE_BUDGET_BYTES // (n * 4)))

        best_idx = np.full(q, -1, dtype=np.int64)
        started = time.perf_counter()
        for q0 in range(0, q, q_chunk):
            chunk = query_windows[q0: q0 + q_chunk]
            qw_t = torch.as_tensor(
                np.stack(chunk), dtype=torch.float32, device=self._device
            )
            q_emb = F.normalize(self._encoder.embed(qw_t), dim=1)   # (B, d)
            scores = q_emb @ lib_emb.T                              # (B, N) cosine
            # GPU→CPU 边界：fp32 numpy argmax（首现 = 平局取更小引用序号）
            s_np = scores.detach().float().cpu().numpy()
            best_idx[q0: q0 + s_np.shape[0]] = s_np.argmax(axis=1)
        elapsed = time.perf_counter() - started
        logger.info(
            f"transformer 批检索完成: Q={q} 查询 × 库 {n} 窗口 "
            f"(库嵌入 {tuple(lib_emb.shape)} GPU 驻留, 查询分块 {q_chunk}, "
            f"耗时 {elapsed:.1f}s, cosine top-1)"
        )

        # k=1 快路径：每查询包一层命中列表（批接口协议，同 naive_raf/cnn）
        return [[refs[i]] for i in best_idx.tolist()]
