# src/rag_tsfm/retrieval/algorithm/transformer/model.py
"""
model.py —— Transformer 检索器的网络定义（算法子包内，训练与推理共用）
======================================================================

【定位（决断 2026-11-30，用户拍板）】第 2 个网络族 = 立项书阶梯的**小型
  Transformer**（算法名 "transformer" = 训练侧 TrainingConfig.encoder
  族名 = 算法子包名 = checkpoint 分级路径 level-2 目录名，两侧同源）。
  一个算法子包只负责一类相似的神经网络；网络规模/层数由构造参数控制
  （embedding_dim / d_model / nhead / num_layers / dim_feedforward /
  dropout / max_len），经 build_encoder 暴露、hparams() 进 checkpoint
  身份；训练侧结构参数经 TrainingConfig 字段 + encoder_build_params
  按族映射透传（决断 2026-11-30）。

【结构】实例归一化 → 逐时间步标量 token 化（Linear 1→d_model）→ 学习式
  位置嵌入 → nn.TransformerEncoder（batch_first，pre-norm 默认）→ 时间
  轴均值池化 → 线性投影 d_model→d。
  - 实例归一化逐行镜像 cnn 族与 assemble._zscore 口径（有限位置统计、
    非有限位置填 0）——两族实现必须保持语义逐位一致（族内自包含复制，
    不跨族 import）；
  - 无 attention mask（镜像 cnn 口径：池内数据无缺失时与实验归一化
    逐位等价；缺失数据场景的 mask 机制留待有实验驱动时设计——不做
    无驱动的事）；
  - T > max_len fail-loud（位置嵌入表容量守卫）。
"""

import logging

import torch
import torch.nn as nn

from ..encoder_base import WindowEncoder

logger = logging.getLogger(__name__)


class TransformerWindowEncoder(WindowEncoder):
    """Transformer 族窗口编码器：实例归一化 → token 嵌入 + 位置嵌入 →
    TransformerEncoder → 时间轴均值池化 → 线性投影（未归一化输出）。"""

    def __init__(self, embedding_dim: int = 64, d_model: int = 128,
                 nhead: int = 4, num_layers: int = 2,
                 dim_feedforward: int = 256, dropout: float = 0.1,
                 max_len: int = 512):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dim_feedforward = int(dim_feedforward)
        self.dropout = float(dropout)
        self.max_len = int(max_len)
        if self.d_model % self.nhead != 0:
            raise ValueError(
                f"d_model 必须整除 nhead（multi-head attention 约束），"
                f"实际 d_model={self.d_model}, nhead={self.nhead}")
        if self.max_len < 1:
            raise ValueError(f"max_len 必须为正整数，实际 {self.max_len}")

        self.token_proj = nn.Linear(1, self.d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.max_len, self.d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=self.nhead,
            dim_feedforward=self.dim_feedforward, dropout=self.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=self.num_layers)
        self.proj = nn.Linear(self.d_model, self.embedding_dim)

    def _instance_norm(self, x: torch.Tensor) -> torch.Tensor:
        """逐行实例 z-score（统计量只取有限位置——镜像 assemble._zscore
        的 NaN mask 语义，与 cnn 族实现逐位同语义；std 含 1e-7 eps 进
        分母；全非有限行兜底全 0；非有限位置归一化输出填 0）。"""
        valid = torch.isfinite(x)
        count = valid.sum(dim=1, keepdim=True).clamp(min=1)
        x0 = torch.where(valid, x, torch.zeros_like(x))
        mean = x0.sum(dim=1, keepdim=True) / count
        diff = torch.where(valid, x - mean, torch.zeros_like(x))
        std = torch.sqrt((diff ** 2).sum(dim=1, keepdim=True) / count) + 1e-7
        return torch.where(valid, diff / std, torch.zeros_like(x))

    def embed(self, windows: torch.Tensor) -> torch.Tensor:
        x = windows.float()
        if x.shape[1] > self.max_len:
            raise RuntimeError(
                f"窗口长度 {x.shape[1]} 超出 Transformer 位置嵌入容量 "
                f"max_len={self.max_len}（调整结构参数 max_len 或窗口几何）")
        h = self._instance_norm(x).unsqueeze(-1)          # (B, T, 1)
        h = self.token_proj(h) + self.pos_emb[:, : x.shape[1], :]
        h = self.encoder(h)                                # (B, T, d_model)
        pooled = h.mean(dim=1)                             # 时间轴均值池化
        return self.proj(pooled)                           # (B, d)

    def hparams(self) -> dict:
        return {"embedding_dim": self.embedding_dim,
                "d_model": self.d_model,
                "nhead": self.nhead,
                "num_layers": self.num_layers,
                "dim_feedforward": self.dim_feedforward,
                "dropout": self.dropout,
                "max_len": self.max_len}


def build_encoder(embedding_dim: int = 64, d_model: int = 128,
                  nhead: int = 4, num_layers: int = 2,
                  dim_feedforward: int = 256, dropout: float = 0.1,
                  max_len: int = 512) -> TransformerWindowEncoder:
    """Transformer 族编码器构造入口（本族唯一构造面，参数 = 网络规模/
    层数控制；镜像 cnn 族 build_encoder 签名约定）。

    训练侧经 training/learned_retriever/model_factory 按族名分发到此处；
    推理侧（本子包 algorithm.py）直接 import 本函数并按 checkpoint meta
    的 encoder_hparams 显式重建。"""
    encoder = TransformerWindowEncoder(
        embedding_dim=embedding_dim, d_model=d_model, nhead=nhead,
        num_layers=num_layers, dim_feedforward=dim_feedforward,
        dropout=dropout, max_len=max_len)
    logger.info(f"Transformer 编码器已构建 (hparams={encoder.hparams()})")
    return encoder
