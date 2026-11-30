# src/rag_tsfm/retrieval/algorithm/transformer/__init__.py
"""
transformer 子包 —— 小型 Transformer 检索器（可学习 dense retriever，
第 2 个网络族算法）
========================================================================

【定位（决断 2026-11-30，用户拍板）】一个检索算法子包只负责**一类相似
  的神经网络**：本子包 = Transformer 族（网络规模/层数由参数控制）。
  形态与数值口径逐项镜像 cnn 族（低维驻留 + cosine top-1），唯一差异 =
  编码器族——五臂对比的同臂可比性由此保证。

【内容】
  model.py       网络定义（Transformer 编码器 + 构造入口；WindowEncoder
                 协议自共享基座 algorithm/encoder_base.py import）——
                 训练栈与推理侧共用的单一事实来源
  algorithm.py   检索算法接口（RetrievalAlgorithmBase 协议实现 + 推理期
                 checkpoint 加载调用）——经 retrieval/factory.py 显式登记
                 （注册名 "transformer" = 训练侧 TrainingConfig.encoder
                 族名，两侧同源）
"""
from .algorithm import TransformerRafAlgorithm, TransformerRafConfig
from .model import TransformerWindowEncoder, build_encoder

__all__ = ["TransformerRafAlgorithm", "TransformerRafConfig",
           "TransformerWindowEncoder", "build_encoder"]
