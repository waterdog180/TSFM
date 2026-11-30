# src/rag_tsfm/training/learned_retriever/model_factory.py
"""
model_factory.py —— 训练侧网络族分发（族名 → 算法子包 model.py 构造入口）
==========================================================================

【定位（决断 2026-11-30，用户拍板）】一个检索算法子包只负责**一类相似
  的神经网络**；训练栈按 TrainingConfig.encoder（网络族名 = 算法子包名）
  分发到对应算法子包 model.py 的构造入口——镜像 retrieval/factory.py 的
  "新增算法 = 新建子包 + 登记一行"：**新增网络族 = 新建算法子包
  （model.py）+ 本表登记一行**。

  推理侧不需要本分发——各算法子包的 algorithm.py（后续实现）直接
  import 自家 model.py（族内自包含）；跨族权重初始化（预训练+微调）
  接口已按 2026-11-30 决断移除（当前仅同数据集内训练），恢复该能力时
  再评估分发位置。

【签名约定】各族 model.py 的 build_encoder(**params) 接受该族自己的
  规模/结构参数（CNN 族：embedding_dim/channels/kernel_size；公共参数
  约定 embedding_dim——检索库低维驻留的公共量纲）。本工厂只做转发、
  不理解参数语义；结构正确性由各族 hparams() 快照进 checkpoint meta
  身份（checkpoint_store 一致性校验）保证。
"""

import logging

from rag_tsfm.retrieval.algorithm.cnn.model import WindowEncoder, build_encoder as _build_cnn
from rag_tsfm.retrieval.algorithm.transformer.model import build_encoder as _build_transformer

logger = logging.getLogger(__name__)

# 网络族登记表（族名 = 算法子包名 = checkpoint 分级路径 level-2）
_MODEL_BUILDERS = {
    "cnn": _build_cnn,
    "transformer": _build_transformer,
}


def build_window_encoder(name: str, **params) -> WindowEncoder:
    """按网络族名构建窗口编码器（未知名 fail-loud）。

    params 透传给该族 build_encoder——参数语义归各族 model.py 解释，
    本层不理解（新族的参数扩展不触碰本文件签名）。"""
    builder = _MODEL_BUILDERS.get(name)
    if builder is None:
        raise ValueError(
            f"未知网络族 '{name}'（算法子包不存在或未登记），"
            f"当前支持: {sorted(_MODEL_BUILDERS)}")
    encoder = builder(**params)
    logger.info(f"网络族 '{name}' 编码器已构建 (hparams={encoder.hparams()})")
    return encoder
