# src/rag_tsfm/training/chronos_adapt/__init__.py
"""
chronos_adapt 子包 —— Chronos 最终预测部分微调（第二个训练栈）
================================================================

【定位（决断 2026-12-03，用户拍板）】检索增强基础上的基底模型微调——与
  learned_retriever（训练"检索"）平级：本栈训练"预测"。通用微调模块：
  marker 方案 / 参考来源策略 / 宇宙混合模式 / 微调参数范围全部为配置轴，
  适配任意的 marker 方案（与 gap marker 消融功能独立、解耦——本子包不
  import 任何 marker 消融脚本，只共用 retrieval.assemble 的组装原语）。

【内容】
  config.py    FinetuneConfig 身份牌（marker 四字段与 RetrievalConfig
               同词汇；mix_mode 字符串开关——no_mix 先行，cross_* 预留）
  samples.py   增强样本流（assemble_context 生产同路径组装；random /
               naive_raf / mixed 三策略可选项；跨序列强制；512 防线）
  trainer.py   训练循环（vendored to_hf_format seq2seq 批协议镜像；
               tunable_scope 开关；fp32 主权重 + bf16 autocast；val CE
               选择 + 最优权重内存驻留）
  store.py     分级存储（checkpoint_store 纪律复用：finetune/ 子树 +
               identity_compatible 碰撞校验；registry 引用串拼装）
  manager.py   批量编排（TrainingManager 拓扑镜像：判重幂等 + spawn
               多卡动态分发 + 失败隔离 + 产物核对 fail-loud）

【产物引用】checkpoint 落 <root>/finetune/chronos1-<型号>/<方案>_<策略>_
  s<种子>[_<variant>]；评估侧 model_id = "registry:<base HF id>|<相对
  逻辑名>"（models/registry 解析 + loader registry 分支覆盖权重——
  微调模型通过 chronos_config 中模型名称进入现有 config 体系）。
"""
from .config import FinetuneConfig, MIX_MODES_AVAILABLE, REFERENCE_POLICIES, TUNABLE_SCOPES
from .store import finetune_rel_path, registry_model_id

__all__ = ["FinetuneConfig", "MIX_MODES_AVAILABLE", "REFERENCE_POLICIES",
           "TUNABLE_SCOPES", "finetune_rel_path", "registry_model_id"]
