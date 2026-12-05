# src/models/__init__.py
"""
models 子包 —— 模型加载与消费边界
==================================

当前内容：Chronos 推理管线的单一消费面薄封装（loader.py）+
微调权重引用解析（registry.py——"registry:" 前缀的 model_id）。

【消费边界（硬约束，详见 vendor/chronos/README）】
  - 实验域代码只允许经本包 loader 取得 ChronosPipeline；
  - 对 vendored 冻结代码只使用三个方法：from_pretrained（loader 内部）/
    predict / embed；
  - 禁止 import ChronosModel / ChronosConfig / Tokenizer 等 vendored 内部类
    （训练引擎内部自用除外）。
"""
