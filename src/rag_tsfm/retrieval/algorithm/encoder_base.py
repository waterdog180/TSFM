# src/rag_tsfm/retrieval/algorithm/encoder_base.py
"""
encoder_base.py —— WindowEncoder 协议（网络族共享基座）
========================================================

【定位（决断 2026-11-30，协议上提）】WindowEncoder 协议原就近定义在
  cnn/model.py（当时唯一实现者）。第二个网络族（transformer，立项书
  阶梯的小 Transformer）出现，按既定评估上提为**算法子包共享基座**：
  各族 model.py import 本协议实现 embed/hparams——协议约定与网络实现
  分离，跨族不再互相 import。

【协议 WindowEncoder】（查询/候选共享塔）
  - embed(windows) -> (B, d)：输入原始尺度窗口 (B, T)（查询=C 段、候选=
    前缀 Cr 段共用同一编码器）；内部完成实例归一化（有限位置统计，镜像
    assemble._zscore 口径——各族实现必须保持同一归一化语义）；输出
    **未归一化**嵌入（L2 归一化是打分口径，归训练循环/推理检索统一执行）；
  - hparams() -> dict：结构超参快照（进 checkpoint meta identity——结构
    变化即身份变化，checkpoint_store 一致性校验拦截）；JSON 可序列化
    （list/int/float/str）。
  - 统一构造约定：各族编码器必须接受 embedding_dim 关键字参数（检索库
    低维驻留的公共量纲，各族其余规模参数自定——经各族 build_encoder
    暴露，model_factory 按族名透传）。
"""

from abc import ABC, abstractmethod
from typing import Dict

import torch
import torch.nn as nn


class WindowEncoder(nn.Module, ABC):
    """窗口编码器最小协议（查询/候选共享塔）：原始窗口 → 未归一化嵌入。"""

    @abstractmethod
    def embed(self, windows: torch.Tensor) -> torch.Tensor:
        """(B, T) 原始尺度浮点窗口 → (B, d) 嵌入（未归一化）。

        T 可变（查询 C 段 / 候选 Cr 前缀段共用；当前口径 Cr==C）。"""

    @abstractmethod
    def hparams(self) -> Dict:
        """结构超参快照（checkpoint meta identity 的网络结构部分；
        JSON 可序列化——list/int/float/str）。"""
