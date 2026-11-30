# src/rag_tsfm/retrieval/algorithm/cnn/__init__.py
"""
cnn 子包 —— CNN 检索器（可学习 dense retriever，第 1 个网络族算法）
====================================================================

【定位（决断 2026-11-30，用户拍板）】一个检索算法子包只负责**一类相似
  的神经网络**：本子包 = CNN 族（网络规模/层数由参数控制）。后续不同
  网络结构（小 Transformer、frozen Chronos + projection head、LoRA 等）
  各自新建算法子包，不在本子包内混杂跨族注册表。

【内容】
  model.py       网络定义（WindowEncoder 协议 + CNN 编码器 + 构造入口）
                 ——训练栈（training/learned_retriever）与推理侧共用的
                 单一事实来源
  algorithm.py   检索算法接口（RetrievalAlgorithmBase 协议实现 + 推理期
                 checkpoint 加载调用）——经 retrieval/factory.py 显式登记
                 （注册名 "cnn" = 训练侧 TrainingConfig.encoder 族名，
                 两侧同源）
"""
from .algorithm import CnnRafAlgorithm, CnnRafConfig
from .model import CnnWindowEncoder, WindowEncoder, build_encoder

__all__ = ["CnnRafAlgorithm", "CnnRafConfig", "CnnWindowEncoder",
           "WindowEncoder", "build_encoder"]
