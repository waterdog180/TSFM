# src/rag_tsfm/retrieval/algorithm/cnn/model.py
"""
model.py —— CNN 检索器的网络定义（算法子包内，训练与推理共用）
================================================================

【定位（架构原则，决断 2026-11-30）】**一个检索算法子包只负责一类相似
  的神经网络**：本子包（cnn）= CNN 族——网络规模/层数由构造参数控制
  （embedding_dim / channels / kernel_size），同族变体共享一套结构与
  训练/推理协议。后续不同网络结构（立项书阶梯的小 Transformer、frozen
  Chronos encoder + projection head、LoRA 等各档）各自**新建算法子包**
  （model.py + 未来 algorithm.py）并在 training/learned_retriever/
  model_factory 登记一行——不在本子包内做跨族注册表混杂（learned_raf
  时代的单一注册表设计已按 2026-11-30 决断废弃）。

【model.py 与 algorithm.py 的分工（决断 2026-11-29）】algorithm.py 面向
  检索（RetrievalAlgorithmBase 协议实现 + 推理期权重加载调用，TODO B
  后续阶段实现）；model.py 面向模型（网络结构唯一事实来源，训练栈
  training/learned_retriever 与推理栈共同消费）。

【内容边界（硬纪律）】只放网络定义：nn.Module 子类 + 构造入口 + 结构
  超参序列化。禁混入：训练逻辑（training/learned_retriever/train_loop）、
  跨族分发（training/learned_retriever/model_factory）、检索逻辑
  （algorithm.py）、checkpoint 字节级 IO（training/checkpoint_store）。

【协议 WindowEncoder】（当前唯一实现者为 CNN 族，协议就近定义——出现
  第二个网络族时再评估上提共享）
  - embed(windows) -> (B, d)：输入原始尺度窗口 (B, T)（查询=C 段、候选=
    前缀 Cr 段共用同一编码器——共享塔）；内部完成实例归一化（有限位置
    统计，镜像 assemble._zscore 口径；CNN 无 attention mask 机制，非有限
    位置归一化后填 0——池内数据无缺失时与实验归一化逐位等价）；输出
    **未归一化**嵌入（L2 归一化是打分口径，归训练循环/推理检索统一执行）；
  - hparams() -> dict：结构超参快照（进 checkpoint meta identity——
    结构变化即身份变化，checkpoint_store 一致性校验拦截）；
  - 卷积 + 全局池化对时间轴长度不敏感 → 天然支持 Cr≠C（当前口径仍
    强制 Cr==C，与 naive_raf 对齐；不等长适配机制 TODO）。
"""

import logging
from abc import ABC, abstractmethod
from typing import Dict

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class WindowEncoder(nn.Module, ABC):
    """窗口编码器最小协议（查询/候选共享塔）：原始窗口 → 未归一化嵌入。

    统一构造约定：各族编码器必须接受 embedding_dim 关键字参数（训练侧
    分发入口的公共参数——嵌入维度 d 是检索库低维驻留的公共量纲，各族
    其余规模参数自定）。"""

    @abstractmethod
    def embed(self, windows: torch.Tensor) -> torch.Tensor:
        """(B, T) 原始尺度浮点窗口 → (B, d) 嵌入（未归一化）。

        T 可变（查询 C 段 / 候选 Cr 前缀段共用；当前口径 Cr==C）。"""

    @abstractmethod
    def hparams(self) -> Dict:
        """结构超参快照（checkpoint meta identity 的网络结构部分；
        JSON 可序列化——list/int/float/str）。"""


class CnnWindowEncoder(WindowEncoder):
    """CNN 族窗口编码器：实例归一化 → Conv1d 栈 → 时间轴全局均值池化
    → 线性投影。

    输入 (B, T) 原始尺度浮点窗口；构造参数 = 网络规模/层数控制
    （决断 2026-11-30：channels 长度即卷积层数、元素即各层宽度，
    kernel_size 为卷积核宽——均为模块构造缺省，经 hparams() 进
    checkpoint 身份；训练期如需配置面暴露再提升为 TrainingConfig 字段）。
    """

    def __init__(self, embedding_dim: int = 64,
                 channels=(32, 64, 128), kernel_size: int = 5):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.channels = tuple(int(c) for c in channels)
        self.kernel_size = int(kernel_size)
        layers = []
        in_ch = 1
        for ch in self.channels:
            layers.append(nn.Conv1d(in_ch, ch, self.kernel_size,
                                    padding=self.kernel_size // 2))
            layers.append(nn.ReLU())
            in_ch = ch
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Linear(in_ch, self.embedding_dim)

    def _instance_norm(self, x: torch.Tensor) -> torch.Tensor:
        """逐行实例 z-score（统计量只取有限位置——镜像 assemble._zscore
        的 NaN mask 语义；std 含 1e-7 eps 进分母；全非有限行兜底全 0；
        非有限位置归一化输出填 0——CNN 无 attention mask，池内数据无
        缺失时与实验归一化口径逐位等价，差异仅作用于含缺失数据的池）。"""
        valid = torch.isfinite(x)
        count = valid.sum(dim=1, keepdim=True).clamp(min=1)
        x0 = torch.where(valid, x, torch.zeros_like(x))
        mean = x0.sum(dim=1, keepdim=True) / count
        diff = torch.where(valid, x - mean, torch.zeros_like(x))
        std = torch.sqrt((diff ** 2).sum(dim=1, keepdim=True) / count) + 1e-7
        return torch.where(valid, diff / std, torch.zeros_like(x))

    def embed(self, windows: torch.Tensor) -> torch.Tensor:
        x = windows.float()
        h = self.conv(self._instance_norm(x).unsqueeze(1))   # (B, ch, T)
        pooled = h.mean(dim=2)                                # 时间轴全局均值池化
        return self.proj(pooled)                              # (B, d)

    def hparams(self) -> Dict:
        return {"channels": list(self.channels),
                "kernel_size": self.kernel_size,
                "embedding_dim": self.embedding_dim}


def build_encoder(embedding_dim: int = 64, channels=(32, 64, 128),
                  kernel_size: int = 5) -> CnnWindowEncoder:
    """CNN 族编码器构造入口（本族唯一构造面，参数 = 网络规模/层数控制）。

    训练侧经 training/learned_retriever/model_factory 按族名分发到此处；
    推理侧（本子包 algorithm.py，TODO B 后续阶段）直接 import 本函数。"""
    encoder = CnnWindowEncoder(embedding_dim=embedding_dim,
                               channels=channels, kernel_size=kernel_size)
    logger.info(f"CNN 编码器已构建 (d={embedding_dim}, channels={channels}, "
                f"kernel_size={kernel_size})")
    return encoder
