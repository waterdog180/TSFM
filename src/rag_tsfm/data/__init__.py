# src/data/__init__.py
"""
data 子包 —— 数据集加载与划分
==============================

【功能边界】
  做：HF 数据集加载 → 序列字段展开为"序列数组"（每条元素是一条不重合的
      长序列）→ 按 DataConfig.split_method 划分（series / series_excl /
      series_excl_strict / temporal 四种；excl 系 = 泄漏判定干预划分，
      库侧按测试查询窗覆盖时间戳并集成员剔除，TODO F）→ 返回
      (train_seqs, valid_seqs, test_seqs)。
  不做：
      - 窗口切片（测试查询窗口枚举 / 库窗口枚举在 retrieval 子包现切现用）；
      - 频率别名归一化（滞后，NOTE 备忘录 §5.7）；
      - 训练侧的数据供给（微调数据管线独立实现）。

【对外接口】
  load_data(config)                          唯一入口（data_loader.py；
                                            config = UnitConfig | DataConfig；
                                            series_excl* 仅接受 UnitConfig）。
  SPLIT_METHOD_SERIES / _SERIES_EXCL / _SERIES_EXCL_STRICT / _TEMPORAL
                                            划分方式取值常量。
"""
from .data_loader import (
    load_data,
    SPLIT_METHOD_SERIES,
    SPLIT_METHOD_SERIES_EXCL,
    SPLIT_METHOD_SERIES_EXCL_STRICT,
    SPLIT_METHOD_TEMPORAL,
)

__all__ = ["load_data", "SPLIT_METHOD_SERIES", "SPLIT_METHOD_SERIES_EXCL",
           "SPLIT_METHOD_SERIES_EXCL_STRICT", "SPLIT_METHOD_TEMPORAL"]
