# src/retrieval/algorithm/base.py
"""
base.py —— 检索算法最小协议（基类）
====================================

【要点提示】
  - 算法只需回答两件事：
      1. build_library：给我训练长序列，我建我自己的库（向量型建嵌入库、
         非向量型建引用集合、无检索型返回 None）；
      2. resolve_hits：给我全部查询窗口（单元级批接口），按枚举顺序返回
         每查询的命中引用列表（WindowRef）——嵌入、打分、批处理与设备
         策略等算法内部细节完全由算法自行决定，协议层不感知；
  - 批接口动机（性能优化决断 2026-11-21，库外环翻转）：检索打分改为
    "每个库块对全部查询算一次距离"，PCIe 流量从 查询数×库大小 压到
    1×库大小——这要求算法一次拿到全部查询，旧逐查询 find_hits 接口作废；
    嵌入的归属也在算法内（run_unit 保持零检索感知）；
  - 切片枚举 / 命中还原 / 拼接由共享层承担（windows.py / assemble.py /
    pipeline.py），算法不重复实现——"怎么选"是算法的，"怎么切、怎么拼"
    是协议的；
  - 库内容不保存：算法的库只存引用（+ 算法私有嵌入表示），命中后由共享层
    按引用现还原（引用式存储协议）；
  - 协议层不依赖 torch（嵌入与打分细节封装在各算法子包内），保持轻量可测。
"""

from abc import ABC, abstractmethod


class RetrievalAlgorithmBase(ABC):
    """检索算法最小协议基类。

    【可选能力标志（协议扩展，2026-12-05 自泄露探针）】LEAK_SELF_HIT：
    置 True 时（当前仅 leak_self 探针臂），管线阶段三对该臂的每个查询用
    "查询上下文 ⊕ 其真值未来"合成命中窗口（占据标准命中槽位，主动数据
    泄露刺探参考通道信道容量），命中引用内容不消费。默认 False——普通
    算法不感知本标志。泄露必须由管线层执行：真值未来被协议隔离在算法
    可见域之外（resolve_hits 只收查询窗口，防泄露既有设计）。
    """

    LEAK_SELF_HIT: bool = False

    @abstractmethod
    def build_library(self, train_seqs, context_length: int, prediction_length: int, lib_build_batch_size: int):
        """建库（单元内一次，管线 prepare 阶段调用）。

        返回库对象（形态算法自定：引用集合 / 嵌入库）或 None（无库，
        no_retrieval）。lib_build_batch_size 为系统资源参数，仅嵌入类
        算法建库阶段消费（GPU 前向微批口径）；检索打分的批粒度由算法
        按显存预算自行推导，不消费本参数。
        """

    @abstractmethod
    def resolve_hits(self, query_windows, library) -> list:
        """批检索（单元内一次，管线 resolve_hits 阶段调用）。

        入参 query_windows = 测试流全部查询窗口（按枚举顺序排列）；返回
        与输入顺序一一对齐的命中引用列表的列表
        [[(series_idx, window_start), ...], ...]，无命中的查询返回空列表
        （no_retrieval）。命中内容不在此还原，由共享层按引用现切。
        """
