# src/rag_tsfm/retrieval/assemble.py
"""
assemble.py —— 共享拼接协议：归一化 → 连续性对齐 → 拼接（RAF 核心口径）
======================================================================

【要点提示】
  - 全算法统一出口：无论检索命中多少条（含 0 条），都经 assemble_context
    产出（增强上下文, 查询 mean, 查询 std）——run_unit 的反归一化只依赖
    这组返回值，对全部算法保持不变。no_retrieval 与检索方法"并列统一"
    的落点就在这里：空命中自动退化为"仅归一化"基线（原仓库
    transforms.normalize_context 的口径）；
  - 归一化统计量取"查询自身"：命中片段的统计量只参与拼接期归一化，
    绝不外溢到预测还原（论文口径——预测用查询的统计量反归一化）；
  - **NaN mask 分支（2026-11-28 B1 审计补齐）**：镜像原仓库
    normalize_context/augment 的 `mask = ~torch.isnan(...)` 口径——统计量
    只取非 NaN 位置，NaN 位置在归一化输出中保留（原样传给 Chronos 的
    attention mask，部分上下文照常预测）；连续性对齐锚点取查询归一化后
    的**首个非 NaN 值**（全 NaN 兜底 0）。此前朴素 mean/std 会被单个 NaN
    毒化整窗（NN5/Covid 预测报废的根源）；
  - eps 口径对齐原仓库 transforms：std = sqrt(mean((x−mean)²)) + 1e-7
    进分母，且 _zscore **返回含 eps 的 std**（原仓库 mean_std_values 存的
    就是含 eps 的 std，denormalize 用它对称还原——2026-11-28 审计修正，
    此前反归一化用裸 std，与归一化分母不对称）；
  - 多命中（top_k > 1）按论文 D.3 拼接全部命中段；原仓库 TSFM 为逐点
    平均并自注为已知偏差——k=1 时两者等价，本重构取拼接口径。
"""

import numpy as np
from dataclasses import dataclass


# 段间标记值模式（拼接域绝对值；决断 2026-11-23）：
#   zero      —— 0.0：查询段归一化域的均值水平，最温和的间隔标记；
#   float_max —— float32 最大值：量纲极端标记（对抗性口径：Chronos 内部
#                mean-abs 缩放会被拉爆、真实值塌缩进低分桶——预期行为，
#                单独解读，不与 zero 混淆）；
#   float_min —— float32 最小值：同上，负向极端。
# 取 float32 极值（而非 float64）：预测输入最终转 float32，float64 极值
# 转型会溢出为 inf、污染 mean-abs 缩放（NaN 化）。
MARKER_VALUE_MODES = {
    "zero": 0.0,
    "float_max": float(np.finfo(np.float32).max),
    "float_min": float(np.finfo(np.float32).min),
}


@dataclass(frozen=True)
class SegmentMarkers:
    """段间标记规格（构建期由工厂从 RetrievalConfig 解析产出，值对象）。

    head/tail 彻底解耦：长度与值各自独立。携带的是已解析的绝对数值
    （模式串 → 常数的转换发生在构建期，拼装层不做字符串分发）。
    len=0 表示该侧不插入；head_len=0 且 tail_len=0 即无标记（与历史
    行为逐位等价）。
    """
    head_len: int = 0
    head_value: float = 0.0
    tail_len: int = 0
    tail_value: float = 0.0


SEGMENT_MARKERS_NONE = SegmentMarkers()   # 无标记单例（默认口径）


def build_segment_markers(head_len, head_value_mode, tail_len, tail_value_mode) -> SegmentMarkers:
    """从 RetrievalConfig 的四个 marker 字段构建标记规格（构建期 fail-loud）。

    校验规则（不带病进建库，镜像工厂"构建期拦截配置错误"约定）：
      - len 与 value 必须成对出现（一个为 None 另一个非 None → 报错）；
      - len 非 None 时必须为正整数（0 无意义，直接报错防呆）；
      - value 必须在 MARKER_VALUE_MODES 枚举内（未知模式报错）。
    四字段全 None → SEGMENT_MARKERS_NONE（默认无标记）。
    """
    resolved = []
    for len_v, mode_v, side in ((head_len, head_value_mode, "head"),
                                (tail_len, tail_value_mode, "tail")):
        if (len_v is None) != (mode_v is None):
            raise ValueError(
                f"marker_{side}_len 与 marker_{side}_value 必须成对设置"
                f"（实际 len={len_v!r}, value={mode_v!r}）")
        if len_v is None:
            resolved.append((0, 0.0))
            continue
        if not isinstance(len_v, int) or len_v < 1:
            raise ValueError(f"marker_{side}_len 应为正整数，实际 {len_v!r}")
        if mode_v not in MARKER_VALUE_MODES:
            raise ValueError(
                f"marker_{side}_value 未知模式 '{mode_v}'，当前支持: {sorted(MARKER_VALUE_MODES)}")
        resolved.append((int(len_v), MARKER_VALUE_MODES[mode_v]))
    return SegmentMarkers(head_len=resolved[0][0], head_value=resolved[0][1],
                          tail_len=resolved[1][0], tail_value=resolved[1][1])


def _zscore(x: np.ndarray) -> tuple:
    """实例归一化原语（原仓库 normalize_context/augment 逐行镜像，含 NaN mask）。

    统计量只取非 NaN 位置（原仓库 `mask = ~torch.isnan(...)` 口径——
    2026-11-28 审计补齐）；std = sqrt(mean((x−mean)²)) + 1e-7 进分母，
    且**返回含 eps 的 std**（原仓库 mean_std_values 即含 eps 的 std，
    反归一化对称还原）；NaN 位置在归一化输出中保留（原样进入 Chronos
    的 attention mask）。全 NaN 输入 → mean/std = NaN（原仓库同行为，
    无兜底；下游反归一化 NaN→0 消费）。
    """
    valid = ~np.isnan(x)
    if valid.any():
        mean = float(x[valid].mean())
        std = float(np.sqrt(((x[valid] - mean) ** 2).mean())) + 1e-7
    else:
        mean = float("nan")
        std = float("nan")
    return (x - mean) / std, mean, std


def assemble_context(query_window, hit_windows: list,
                     markers: SegmentMarkers = SEGMENT_MARKERS_NONE) -> tuple:
    """检索命中段 → 增强上下文（全算法统一出口）。

    步骤（顺序固定，镜像原仓库 augment 口径）：
      1. 查询窗口与每个命中片段"各自"实例归一化（互不污染统计量），
         归一化使拼接处的量纲对齐，是跨序列分布漂移的主要缓解手段；
      2. 连续性对齐：命中片段整体平移，使其"末值"锚定查询窗口"首值"
         （消除 [命中段 | 查询] 拼接处的断点，避免模型被突变干扰）；
      3. 拼接 [命中片段(C+H) × k | 查询(C)]；
      4. 段间标记（可选，markers.active 时）：在归一化与对齐完成之后的
         拼接域按绝对值插入——每段头部插 head 标记、尾部插 tail 标记；
         末段（查询段）的尾部 = 预测起点，结构上禁插尾标（决断
         2026-11-23："片段间"语义 + 保护预测起点）。标记不参与任何
         统计量计算（mean/std 只取查询段，反归一化与评估数学不受影响），
         也不影响检索评分（标记发生在命中解析之后）。
    hit_windows 为空（no_retrieval）时跳过 2/3/4——返回值即"仅归一化"的
    查询上下文，与检索路径共用同一反归一化接口（评测口径一致）；标记
    属检索增强组装语义，无片段间边界即无标记（工厂构建期已禁止
    no_retrieval 携带 marker_* 配置）。markers = SEGMENT_MARKERS_NONE
    时第 4 步为精确 no-op（拼接结果与历史实现逐位一致）。

    返回（增强上下文 ndarray, 查询 mean, 查询 std）。
    """
    q = np.asarray(query_window, dtype=np.float64)
    q_norm, mean, std = _zscore(q)

    # 连续性对齐锚点（原仓库口径，2026-11-28 审计补齐 NaN 分支）：
    # 查询归一化后的首个非 NaN 值（np.isnan(q_norm[0]) 时向后找第一个
    # 有限值）；全 NaN 兜底 0（原仓库 `if torch.isnan(all): 0`）
    valid_q = ~np.isnan(q_norm)
    if valid_q.any():
        context_start = float(q_norm[np.argmax(valid_q)])
    else:
        context_start = 0.0

    pieces = []
    for hit in hit_windows:
        h = np.asarray(hit, dtype=np.float64)
        h_norm, _, _ = _zscore(h)
        # 平移对齐：命中片段整体加 (查询锚点 - 命中末值)
        pieces.append(h_norm + (context_start - h_norm[-1]))

    if not pieces:
        return q_norm, mean, std

    segs = [*pieces, q_norm]
    if markers.head_len == 0 and markers.tail_len == 0:
        augmented = np.concatenate(segs)            # 无标记：与历史实现逐位一致
        return augmented, mean, std

    out = []
    last = len(segs) - 1
    for i, seg in enumerate(segs):
        if markers.head_len > 0:
            out.append(np.full(markers.head_len, markers.head_value, dtype=np.float64))
        out.append(seg)
        if markers.tail_len > 0 and i < last:       # 末段（查询段）无尾标
            out.append(np.full(markers.tail_len, markers.tail_value, dtype=np.float64))
    augmented = np.concatenate(out)
    return augmented, mean, std
