# src/retrieval/library.py
"""
library.py —— 检索库的两层共享结构（只存"引用"，内容现还原）
============================================================

【要点提示】
  - 库不可跨算法复用：嵌入表示因算法而异，可共享的只有候选窗口引用集合；
    库生命周期 = 单元内 prepare 一次，随管线实例释放（全部内存驻留，不落盘，
    不跨单元缓存）；
  - CandidateWindows：仅引用集合——random 等非向量算法的库形态；
  - EmbeddedLibrary：引用集合 + 算法私有嵌入表示——向量型算法（naive_raf）
    的库形态；嵌入的内部结构（张量形状 / 精度）由算法决定并注释在算法内，
    本模块不约定，只约束"refs 与嵌入一一对应"的对位关系。
"""

from dataclasses import dataclass

from .windows import WindowRef


@dataclass
class CandidateWindows:
    """候选窗口引用集合：库窗口宇宙的"仅索引"形态（无内容、无向量）。

    random 等非向量算法的库：检索 = 在引用集合上做与内容无关的选择。
    """
    refs: list[WindowRef]

    def __len__(self) -> int:
        return len(self.refs)


@dataclass
class EmbeddedLibrary:
    """嵌入库：候选窗口引用 + 与之一一对应的算法私有嵌入集合。

    refs[i] 与 embeddings 的第 i 个嵌入一一对应；命中后由共享层按引用
    还原窗口内容（还原与嵌入对象解耦——嵌入只服务相似度计算）。
    """
    refs: list[WindowRef]
    embeddings: object   # 算法私有表示（naive_raf 为 (N, T, D) 编码器张量）

    def __len__(self) -> int:
        return len(self.refs)
