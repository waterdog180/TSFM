# src/retrieval/algorithm/__init__.py
"""
algorithm 子包 —— 检索算法族（每算法一个子包，自包含）
======================================================

每个算法子包对外暴露：
  - 算法配置 dataclass（算法独立参数，挂 unit_config.algorithm，Config 随
    算法走）；
  - 算法类（继承 algorithm.base.RetrievalAlgorithmBase，最小协议：
    build_library + find_hits）及其类方法 build(...)（工厂构建入口）。

本包不管理算法的训练（训练/测试分离：训练侧独立模块，本包只消费训练
结果——未来训练型算法如 window_encoder 接入时，checkpoint 加载在本层
实现，训练仍在独立模块）。
工厂（retrieval/factory.py）显式登记各算法；新增算法 = 新建子包 + 登记一行。
"""
