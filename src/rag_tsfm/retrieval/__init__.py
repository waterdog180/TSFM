# src/retrieval/__init__.py
"""
retrieval 子包 —— 检索增强的"生产者"层
======================================

【功能边界】
  做：从时序数据批次切片到拼接完整模型输入的整条生产链——
      候选窗口切片枚举 → （向量映射，仅向量型算法）→ 检索选择
      → 命中片段按索引还原 → 归一化 / 连续性对齐 / 拼接
      → 产出测试样本流（TestSample）。
      内部管理不同的检索算法（algorithm/ 子包族，含非向量策略），
      工厂（factory.py）按 RetrievalConfig.name 统一分发。
  不做：
      - 与 Chronos 的预测交互与评估记账（run_unit 职责；本包只交付
        拼接完成的输入，run_unit 对算法零分支）；
      - 检索算法的训练（训练/测试分离：本包只消费训练结果，训练侧
        由独立模块负责）；
      - 数据集的加载（run_unit 持有 load_data，train/test 序列数组传参进来）。

【对外接口】
  build_retrieval_pipeline(...)   唯一入口（factory.py）：分发算法并包装成
                                  两段式检索管线（prepare + iter_test_samples）。
  RetrievalPipeline / TestSample  管线与测试样本结构（pipeline.py）。
"""
