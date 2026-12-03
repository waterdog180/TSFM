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


# 段间标记取值模式（拼接域；决断 2026-11-23 原始三模式，2026-11-30 消融扩展）：
#
# 【标量模式】（np.full 常数填充，拼接域绝对值）：
#   zero      —— 0.0：查询段归一化域的均值水平，最温和的间隔标记；
#   nan       —— NaN：**隐形标记**——Chronos 分词器把 NaN 位置转为
#                attention mask=0（不参与 attention、不参与 mean-abs 缩放、
#                token 替换为 pad）——语义 = "结构占位而不携带值信息"，
#                预期与无标记基线几乎一致（残余差异仅相对位置分桶平移），
#                定位为机制对照而非候选；
#   p1/p2/p3  —— +1/+2/+3σ：查询归一化域合理值域内的冒牌值（常见 → 稀有，
#                模型无法辨真假）；
#   m3        —— −3σ：负向稀有冒牌值（负侧代表）；
#   p10       —— +10σ：近饱和（scaled ≈ 12.5 < 15，未饱和高桶）；
#   p15       —— +15σ：恰好饱和（scaled ≈ 18.75 > 15 → 顶桶 token——
#                与任何更大值同 token，但全局缩放完好——"异常 token
#                无灾难"版）；
#   float_max —— float32 最大值：对抗性口径（全局 mean-abs 缩放被拉爆、
#                真实值塌缩——预期行为，单独解读，不与 zero 混淆）；
#   float_min —— float32 最小值：同上，负向极端。
# 取 float32 极值（而非 float64）：预测输入最终转 float32，float64 极值
# 转型会溢出为 inf、污染 mean-abs 缩放（NaN 化）。分桶饱和边界依据：
# vendored 分词器 boundaries = linspace(-15, 15)（scaled 域）+ ±1e20 外哨兵
# ——查询归一化域（σ=1）中 |值| ≳ 12 全部饱和为同一顶桶，"更大"无区分度。
#
# 【组合/自适应模式】（依赖逐样本上下文，拼装期生成；见 _marker_pattern）：
#   maxabs2/maxabs5 —— 查询归一化域最大绝对值 ×k：数据自适应有界极值；
#   carry           —— 值延续：重复标记左侧内容末值（无左侧则取右侧首值）；
#   ramp            —— 趋势延续：按左侧内容末两点斜率线性外推（无法估计
#                      斜率时退化为 carry）；
#   sparse          —— 稀疏点状：NaN 框架内嵌 1 个可见 0 点（最小可见足迹
#                      + 位置平移）；
#   altsigma        —— 交替 ±1σ；
#   sine            —— 单周期正弦（幅值 1σ，首尾归零）；
#   sandwich        —— 0 夹核三明治：[zero×a, p10×b, zero×c]，a+b+c = len
#                      （base = len//3，余数依次分配 a→b→c；零长段省略；
#                      len=1 退化为纯 zero，len=2 = zero+p10 各 1 点）。
#                      核取 p10（近饱和）而非 float_max——机制证明：单个
#                      float_max 点即把全局缩放拉爆（缩放是全局的，0 帧
#                      救不了核），字面"0 夹 float_max"与 float_max 单值
#                      臂同塌缩；有界核保留三明治结构语义且不与对抗臂冗余。
MARKER_SCALAR_MODES = {
    "zero": 0.0,
    "nan": float("nan"),
    "p1": 1.0, "p2": 2.0, "p3": 3.0, "m3": -3.0,
    "p10": 10.0, "p15": 15.0,
    "float_max": float(np.finfo(np.float32).max),
    "float_min": float(np.finfo(np.float32).min),
}
MARKER_PATTERN_MODES = ("maxabs2", "maxabs5", "carry", "ramp",
                        "sparse", "altsigma", "sine", "sandwich")
MARKER_MODES = tuple(MARKER_SCALAR_MODES) + MARKER_PATTERN_MODES
# 兼容别名：2026-11-23 决断的原始三模式收拢于标量表（历史引用不断链）
MARKER_VALUE_MODES = MARKER_SCALAR_MODES


def _marker_pattern(mode, length, *, q_norm, prev_tail, next_first) -> np.ndarray:
    """单侧标记的模式生成（拼装期逐插入点调用）。

    length ≥ 1（构建期已校验）。q_norm = 查询归一化数组（maxabs 的自适应
    依据）；prev_tail = 标记左侧内容的末两点（carry/ramp 的延续依据，无
    左侧内容为 None）；next_first = 右侧内容首值（carry 的左缺兜底）。
    返回 float64 一维数组，长度恒等于 length。
    """
    if mode in MARKER_SCALAR_MODES:
        return np.full(length, MARKER_SCALAR_MODES[mode], dtype=np.float64)

    if mode in ("maxabs2", "maxabs5"):
        k = 2.0 if mode == "maxabs2" else 5.0
        valid = q_norm[np.isfinite(q_norm)]
        ref = float(np.max(np.abs(valid))) if valid.size else 0.0
        return np.full(length, ref * k, dtype=np.float64)

    if mode == "carry":
        # 值延续：取左侧内容末个**有限**值；无左侧/全非有限 → 右侧首有限值；
        # 两侧皆无有限值 → 0.0（均值水平兜底——绝不产出 NaN 标记位）
        if prev_tail is not None and np.isfinite(prev_tail).any():
            v = float(prev_tail[np.isfinite(prev_tail)][-1])
        elif np.isfinite(next_first):
            v = float(next_first)
        else:
            v = 0.0
        return np.full(length, v, dtype=np.float64)

    if mode == "ramp":
        # 趋势延续：斜率取左侧内容末两个**有限**值；不可估（无左侧/不足
        # 两点/步长非有限）→ 退化为 carry（平推）。基值同理取有限值兜底
        # ——绝不产出 NaN 标记位。
        finite = prev_tail[np.isfinite(prev_tail)] if prev_tail is not None else np.empty(0)
        if finite.size >= 2:
            base, step = float(finite[-1]), float(finite[-1] - finite[-2])
        elif finite.size == 1:
            base, step = float(finite[-1]), 0.0
        elif np.isfinite(next_first):
            base, step = float(next_first), 0.0
        else:
            base, step = 0.0, 0.0
        if not np.isfinite(base):
            base = 0.0
        if not np.isfinite(step):
            step = 0.0
        return base + step * np.arange(1, length + 1, dtype=np.float64)

    if mode == "sparse":
        pat = np.full(length, float("nan"), dtype=np.float64)
        pat[length // 2] = 0.0                    # 唯一可见点 = 0（均值水平）
        return pat

    if mode == "altsigma":
        return np.where(np.arange(length) % 2 == 0, 1.0, -1.0).astype(np.float64)

    if mode == "sine":
        return np.sin(2.0 * np.pi * np.arange(length) / length).astype(np.float64)

    if mode == "sandwich":
        a = length // 3 + (1 if length % 3 >= 1 else 0)
        b = length // 3 + (1 if length % 3 >= 2 else 0)
        c = length // 3
        parts = []
        if a:
            parts.append(np.zeros(a, dtype=np.float64))
        if b:
            parts.append(np.full(b, MARKER_SCALAR_MODES["p10"], dtype=np.float64))
        if c:
            parts.append(np.zeros(c, dtype=np.float64))
        return np.concatenate(parts)

    raise ValueError(f"未知标记模式 '{mode}'（当前支持: {sorted(MARKER_MODES)}）")


@dataclass(frozen=True)
class SegmentMarkers:
    """段间标记规格（构建期由工厂从 RetrievalConfig 解析产出，值对象）。

    head/tail 彻底解耦：长度与模式各自独立。携带**模式字符串**——解析为
    具体数值/形状发生在拼装期（自适应模式 maxabs/carry/ramp 等依赖逐样本
    上下文，构建期无法解析为常数）。len=0 表示该侧不插入；head_len=0 且
    tail_len=0 即无标记（与历史行为逐位等价）。
    """
    head_len: int = 0
    head_mode: str = ""
    tail_len: int = 0
    tail_mode: str = ""


SEGMENT_MARKERS_NONE = SegmentMarkers()   # 无标记单例（默认口径）


def build_segment_markers(head_len, head_value_mode, tail_len, tail_value_mode) -> SegmentMarkers:
    """从 RetrievalConfig 的四个 marker 字段构建标记规格（构建期 fail-loud）。

    校验规则（不带病进建库，镜像工厂"构建期拦截配置错误"约定）：
      - len 与 value 必须成对出现（一个为 None 另一个非 None → 报错）；
      - len 非 None 时必须为正整数（0 无意义，直接报错防呆）；
      - value 必须在 MARKER_MODES 枚举内（未知模式报错）。
    四字段全 None → SEGMENT_MARKERS_NONE 单例（默认无标记）。
    """
    if (head_len is None and head_value_mode is None
            and tail_len is None and tail_value_mode is None):
        return SEGMENT_MARKERS_NONE
    resolved = []
    for len_v, mode_v, side in ((head_len, head_value_mode, "head"),
                                (tail_len, tail_value_mode, "tail")):
        if (len_v is None) != (mode_v is None):
            raise ValueError(
                f"marker_{side}_len 与 marker_{side}_value 必须成对设置"
                f"（实际 len={len_v!r}, value={mode_v!r}）")
        if len_v is None:
            resolved.append((0, ""))
            continue
        if not isinstance(len_v, int) or len_v < 1:
            raise ValueError(f"marker_{side}_len 应为正整数，实际 {len_v!r}")
        if mode_v not in MARKER_MODES:
            raise ValueError(
                f"marker_{side}_value 未知模式 '{mode_v}'，当前支持: {sorted(MARKER_MODES)}")
        resolved.append((int(len_v), mode_v))
    return SegmentMarkers(head_len=resolved[0][0], head_mode=resolved[0][1],
                          tail_len=resolved[1][0], tail_mode=resolved[1][1])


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
            out.append(_marker_pattern(
                markers.head_mode, markers.head_len,
                q_norm=q_norm,
                prev_tail=segs[i - 1][-2:] if i > 0 else None,
                next_first=seg[0]))
        out.append(seg)
        if markers.tail_len > 0 and i < last:       # 末段（查询段）无尾标
            out.append(_marker_pattern(
                markers.tail_mode, markers.tail_len,
                q_norm=q_norm,
                prev_tail=seg[-2:],
                next_first=segs[i + 1][0]))
    augmented = np.concatenate(out)
    return augmented, mean, std
