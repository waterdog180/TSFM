# src/rag_tsfm/training/learned_retriever/__init__.py
"""
learned_retriever 子包 —— 可学习检索器训练栈（TODO B，2026-11-28 立项）
========================================================================

【核心想法】固定检索（naive_raf）优化"过去形状相似"，本训练栈训练
  dense retriever 优化"对未来预测有帮助"：对比学习（InfoNCE），正样本
  = candidate future 与真实 future 各自标准化后 MSE 最小的候选
  （立项书 §4.2 口径）。检索质量与预测增益解耦评估——最重要看最终
  预测误差（检索准 ≠ 对 Chronos 有帮助）。

【模块】
  train_config.py      TrainingConfig（训练身份牌，meta.json 全量存档）
  model_factory.py     网络族分发（族名 = 算法子包名 → 各族 model.py 构造
                       入口；镜像 retrieval/factory "新族 = 新子包 +
                       登记一行"，决断 2026-11-30）
  sample_generator.py  训练池候选宇宙（复用 retrieval/windows 共享枚举）+
                       泄漏防线 gap 约束 + 标签方法注册表（按名分发）
  train_loop.py        InfoNCE 训练闭环（单设备；epoch 末 train/valid
                       双评估 + 内存 best + 训练结束一次落盘）
  网络定义按决断 2026-11-30 住各算法子包（当前
  retrieval/algorithm/cnn/model.py——**一个算法子包只负责一类相似的
  神经网络**，规模/层数由参数控制；algorithm.py 面向检索接口、
  model.py 面向模型定义）。

【泄漏防线（立项书 §8 硬规范，全部内建于本子包）】
  1. 真实 future y 只用于标签生成，绝不进入编码器输入——query encoder
     只见查询上下文 C 段，key encoder 只见候选前缀 Cr 段（不编
     candidate future）；
  2. 同序列候选与查询窗重叠者从该查询的候选池剔除（gap 约束，
     TrainingConfig.gap——立项书明示"现有代码无此机制，训练样本生成器
     必须内建"）；跨序列候选永不剔除（跨序列检索正是 RAF 语义）；
  3. 候选宇宙只含训练池窗口（valid/test 序列不进库——库不含测试预测
     窗信息）；valid_seqs 按既有划分规则与 train 独立（D7 决断
     2026-11-29：按用户拍板沿用 load_data 三重划分，取代原 TODO B
     "70% 池内部再按时间切"草案），valid 检索 = 纯跨序列检索语义。

【训练范围（决断 2026-11-30）】仅同一数据集内训练——跨数据集预训练/
  微调接口（原 D4 init_checkpoint 权重初始化选项，2026-11-29 决断）已
  随本决断移除；未来需要时以最小改动重新引入（TrainingConfig 字段 +
  train_loop 权重恢复分支）。

【推理衔接（后续实现 retrieval/algorithm/cnn/algorithm.py）】
  推理检索 = 同款编码器对库前缀段编码 → L2 归一化 → 点积 top-k——
  与训练打分口径（归一化缩放点积）排序语义一致（τ 只进训练 loss）。
"""
from .train_config import TrainingConfig

__all__ = ["TrainingConfig"]
