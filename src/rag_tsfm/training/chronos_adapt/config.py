# src/rag_tsfm/training/chronos_adapt/config.py
"""
config.py —— Chronos 微调的身份牌（FinetuneConfig）
====================================================

【定位（决断 2026-12-03，用户拍板）】检索增强基础上的 Chronos **最终预测
  部分**微调——与 learned_retriever（训练"检索"）平级的第二个训练栈：
  本栈训练"预测"。通用微调模块：marker 方案 / 参考来源策略 / 宇宙混合
  模式 / 微调参数范围全部为**配置轴**（适配任意 marker 方案——与 gap
  marker 消融功能解耦，本模块只共用 assemble_context 组装原语）。

【与既有体系的接口】
  - marker 四字段与 RetrievalConfig **同词汇**（marker_head_len/value +
    marker_tail_len/value，Optional 模式串）——经 retrieval.assemble.
    build_segment_markers 构建期解析（同一校验路径，训练=评估逐位同构）；
  - 产物经 models/registry 以 model_id = "registry:<base>|<rel>" 进入
    ChronosConfig 体系（决断 2026-12-03：微调模型通过 chronos_config
    中模型名称进入现有 config 体系——身份牌零新增轴，layout.model_dir
    显式登记 chronos1-<型号>-ft 分支）；
  - 身份 = 本 dataclass 全量 asdict（meta_identity 通用消费）+ checkpoint
    身份演进兼容比对（checkpoint_store.identity_compatible 复用）。

【首轮口径（用户拍板 2026-12-03）】universe = ETTh 单数据集 × 3 几何格
  (50,10)/(100,15)/(150,20)；reference_policy = random；tunable_scope =
  decoder_only；mix_mode = no_mix（数据集/C·H 混合策略留字符串开关，
  cross_* 值预留 fail-loud——用户仍在考量混合必要性）。
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from rag_tsfm.config.unit_config import DataConfig
from rag_tsfm.retrieval.assemble import build_segment_markers

logger = logging.getLogger(__name__)

# 三档参数量对照（2026-12-04 扩充）：bias_layernorm ≈ 1%（BitFit 风格轻量
# 适配）< decoder_only ≈ 50% < full = 100%；decoder_lm_head 为额外可选项
TUNABLE_SCOPES = ("bias_layernorm", "decoder_only", "decoder_lm_head", "full")
REFERENCE_POLICIES = ("random", "naive_raf", "mixed")
MIX_MODES_AVAILABLE = ("no_mix",)          # cross_dataset / cross_geometry 预留


@dataclass
class FinetuneConfig:
    """Chronos 微调作业身份牌（训练/存储/registry 三方共用）。

    base_model_id      基底 HF 模型名（from_pretrained 入口；registry id
                       的 base 段）
    tunable_scope      微调参数范围开关（三档参数量对照）：
                       bias_layernorm（只训 bias+LayerNorm，BitFit 风格）/
                       decoder_only（冻结 encoder，
                       推荐——"最终预测部分"字面映射）/ decoder_lm_head
                       （输出投影随调；T5 lm_head 与 shared 输入嵌入绑
                       定——激活它即连输入嵌入一起更新，固有权衡，非
                       缺陷）/ full（上限对照，遗忘风险最高）
    mix_mode           宇宙混合开关（字符串选择，用户决断 2026-12-03
                       预留）：no_mix = 只用与最终预测相同的数据集
                       （universe 单条目）；cross_* 值预留、当前
                       fail-loud（NotImplementedError，接入时在此扩展）
    universe           训练窗口来源数据集（DataConfig 列表；no_mix 下
                       恰一条目。C/H 字段为占位——采样几何由 cells 承载，
                       load_data 只消费 hf_repo/freq/split 参数）
    cells              (C, H) 几何格列表——查询/参考/future 的采样几何
                       （首轮 ETTh 三格，用户拍板）
    reference_policy   参考段来源策略：random（跨序列随机，零信息结构
                       训练）/ naive_raf（固定相似度，零训练参数、算法
                       无关的有信息参考）/ mixed（两者按 mixed_ratio
                       混合——缓解纯 random 的"忽略插入段"倾向）
    mixed_ratio        mixed 策略下 random 参考的占比
    step_size          库窗口枚举步长（镜像检索口径 D10）
    marker_scheme_id   方案名（scripts 方案表维护；进 checkpoint 路径与
                       registry 展示——与四 marker 字段的一致性由
                       scripts 侧保证，模块层只消费四字段）
    marker_*           与 RetrievalConfig 同词汇的标记规格（四字段全
                       None = 无标记，与历史行为逐位等价）
    samples_per_epoch / val_samples / epochs / batch_size / learning_rate /
    amp                训练预算（val = 选择信号，selection_metric 固定
                       val token CE——轻量、与采样口径解耦）
    amp                bf16 autocast（fp32 主权重；CPU 作业自动退化为
                       fp32——bf16 autocast 仅 CUDA 生效）
    train_seed         训练专属种子（样本采样 / shuffle / 初始化扰动
                       统一由它派生——种子按用途分离，禁止跨用途共用）
    variant            checkpoint leaf 变体后缀（轮次隔离，与检索器
                       checkpoint 同约定；空串 = 无后缀）
    checkpoints_root   分级存储根（执行资源，随身份牌走不进身份）
    """

    base_model_id: str = "amazon/chronos-t5-tiny"
    tunable_scope: str = "decoder_only"
    mix_mode: str = "no_mix"
    universe: List[DataConfig] = field(default_factory=list)
    cells: List[Tuple[int, int]] = field(default_factory=list)
    reference_policy: str = "random"
    mixed_ratio: float = 0.5
    step_size: int = 1
    marker_scheme_id: str = "none"
    marker_head_len: Optional[int] = None
    marker_head_value: Optional[str] = None
    marker_tail_len: Optional[int] = None
    marker_tail_value: Optional[str] = None
    samples_per_epoch: int = 20000
    val_samples: int = 2000
    epochs: int = 3
    batch_size: int = 64
    learning_rate: float = 1e-4
    amp: bool = True
    train_seed: int = 42
    variant: str = "v1"
    checkpoints_root: str = "checkpoints"

    def __post_init__(self):
        if self.tunable_scope not in TUNABLE_SCOPES:
            raise ValueError(
                f"未知微调范围 '{self.tunable_scope}'（支持: {TUNABLE_SCOPES}）")
        if self.reference_policy not in REFERENCE_POLICIES:
            raise ValueError(
                f"未知参考来源策略 '{self.reference_policy}'（支持: {REFERENCE_POLICIES}）")
        if self.mix_mode not in MIX_MODES_AVAILABLE:
            raise NotImplementedError(
                f"宇宙混合模式 '{self.mix_mode}' 尚未实现（当前仅支持 "
                f"{MIX_MODES_AVAILABLE}——cross_dataset/cross_geometry 为预留值，"
                "接入时在 samples.build_finetune_samples 扩展采样器）")
        if self.reference_policy == "mixed" and not (0.0 < self.mixed_ratio <= 1.0):
            raise ValueError(
                f"mixed 策略要求 mixed_ratio ∈ (0, 1]，实际 {self.mixed_ratio}")
        if not self.universe:
            raise ValueError("universe 为空（no_mix 模式要求恰好一个数据集条目）")
        if self.mix_mode == "no_mix" and len(self.universe) != 1:
            raise ValueError(
                f"no_mix 模式要求 universe 恰好一条目，实际 {len(self.universe)}")
        if not self.cells:
            raise ValueError("cells 为空（至少一个 (C, H) 几何格）")
        for c, h in self.cells:
            if not (isinstance(c, int) and c > 0 and isinstance(h, int) and h > 0):
                raise ValueError(f"cells 含非法几何格: {(c, h)!r}（须正整数对）")
        # marker 四字段经共享校验路径（与 RetrievalConfig 同构：成对/正整/
        # 枚举 fail-loud；全 None = 无标记）
        build_segment_markers(self.marker_head_len, self.marker_head_value,
                              self.marker_tail_len, self.marker_tail_value)

    def segment_markers(self):
        """构建期解析标记规格（assemble.build_segment_markers 同一入口，
        训练样本组装与评估组装逐位同构的保证）。"""
        return build_segment_markers(self.marker_head_len, self.marker_head_value,
                                     self.marker_tail_len, self.marker_tail_value)
