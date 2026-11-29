# src/rag_tsfm/training/learned_retriever/sample_generator.py
"""
sample_generator.py —— 训练样本生成：候选宇宙 + gap 防线 + 标签方法注册表
==========================================================================

【功能边界】
  做：① 训练池候选窗口宇宙枚举（复用 retrieval/windows.enumerate_library_
        windows 共享口径——训练候选宇宙与推理建库宇宙同枚举函数同几何）；
      ② 泄漏防线 gap 约束（同序列候选与查询窗重叠剔除——立项书 §8 硬
        规范"现有代码无此机制，训练样本生成器必须内建"；跨序列候选
        永不剔除——跨序列检索正是 RAF 语义）；
      ③ 标签方法注册表（TrainingConfig.label_method 按名分发；当前唯一
        实现 future_mse = 立项书 §4.2）；
      ④ 验证池样本（valid_seqs 查询 + 训练池候选——valid 与 train 序列
        独立（既有划分规则，D7 决断），验证检索 = 纯跨序列语义，gap
        排除经序列编号偏移天然空转）；
      ⑤ 批组装原语（按引用现切查询 C 段 / 正样本前缀 Cr 段）。
  不做：编码器与打分（cnn/model.py + train_loop）；数据加载
        （入口/worker 侧 load_data）；checkpoint 落盘（checkpoint_store）。

【泄漏防线（立项书 §8，本模块是主要执行点）】
  1. 真实 future y 只进标签矩阵（_extract_futures 的产物仅服务标注），
     绝不进入编码器输入——gather_windows 只切查询 C 段与候选前缀 Cr 段；
  2. gap 约束：同序列候选 start ∈ (q_start−gap−window, q_start+gap+window)
     开区间 → 从该查询的候选池剔除（等价于候选窗与查询扩展窗相交；
     gap=0 即窗口有任何重叠剔除——平凡正样本"检索自己/相邻平移副本"
     的防御，见 _label_future_mse）；
  3. 候选宇宙只含训练池窗口（valid/test 序列不进库）。

【数值口径】
  - future 标准化：逐行 z-score（有限位置统计 + eps 分母，镜像
    assemble._zscore 口径）；含非有限值的行整体标记无效——无效候选
    距离 = inf 永不为正样本，无效查询不可作查询（双双剔除而非填 0
    混算）；
  - 标注 = 展开式 ||a−b||² = ||a||²+||b||²−2a·b 分块矩阵乘（避免
    (Bq, Bc, H) 三维广播的显存爆炸）；分块不影响结果——逐对距离独立，
    跨块"严格小于才替换"、块内 numpy argmin 首现 → 全局 (距离, 候选
    序号) 字典序（平局取更小序号，镜像 naive_raf 口径）；
  - 标注精度 = device fp32 矩阵乘 + fp32 numpy argmin（同设备同形状
    确定性；跨设备架构的归约顺序差异可能在近平局上翻转个别标签——
    标签属训练数据非实验结果，容忍并备案）。
"""

import logging
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np
import torch

from rag_tsfm.retrieval.windows import enumerate_library_windows

from .train_config import TrainingConfig

logger = logging.getLogger(__name__)

# 标注分块常量（系统资源参数，不影响任何数值——分块无关性见模块头）：
LABEL_QUERY_CHUNK = 2048    # 每块查询数
LABEL_CAND_CHUNK = 8192     # 每块候选数（(Bq×Bc) 分数矩阵 fp32 ≈ 64MB/块）


# ---------------------------------------------------------------------------
# 样本集结构（训练/验证两个形态共用统一批消费接口）
# ---------------------------------------------------------------------------
@dataclass
class PoolSamples:
    """训练池样本集（训练期一次性预计算）。

    queries = 候选宇宙本身：每个候选窗口以自己的 C 段为查询、H 段为
    标签来源（future）——query_refs 与 cand_refs 同一引用集合。"""
    refs: list                 # 候选宇宙 [(series_idx, start), ...]（= 推理建库宇宙）
    seqs: list                 # 训练池长序列（查询与正样本前缀的现切来源）
    query_refs: list           # = refs（查询窗引用）
    cand_refs: list            # = refs（正样本前缀引用）
    query_seqs: list           # = seqs
    cand_seqs: list            # = seqs
    futures_norm: torch.Tensor # (N, H) device：逐行标准化的候选 future（标签矩阵）
    finite: torch.Tensor       # (N,) device bool：future 全有限（可作查询/正样本）
    positives: np.ndarray      # (N,) int64：每查询正样本的全局候选序号（无效查询 = -1）
    positive_dist: np.ndarray  # (N,) float64：正样本距离（未来相似度诊断读数；无效 = inf）


@dataclass
class ValidSamples:
    """验证池样本集（valid_seqs 查询 + 训练池候选）。

    序列编号空间统一：valid 序列号整体偏移 len(train_seqs)（series 划分
    下 valid 与 train 序列身份互斥，偏移保证编号不碰撞）→ gap 排除
    天然空转——验证检索 = 纯跨序列检索语义，与测试期一致。"""
    query_refs: list           # valid_seqs 上的 C+H 查询窗引用
    query_seqs: list           # valid_seqs
    cand_refs: list            # = pool.refs（候选 = 训练池宇宙）
    cand_seqs: list            # = train_seqs
    futures_norm: torch.Tensor # (Q, H) device：查询 future 标准化
    finite: torch.Tensor       # (Q,) device bool：查询 future 全有限
    positives: np.ndarray      # (Q,) int64：指向 pool.refs 的全局序号
    positive_dist: np.ndarray  # (Q,) float64


# ---------------------------------------------------------------------------
# 标签方法注册表（TrainingConfig.label_method 按名分发）
# ---------------------------------------------------------------------------
LABEL_METHODS: Dict[str, Callable] = {}


def register_label_method(name: str) -> Callable:
    """标签方法注册装饰器（镜像 factory 注册表思路：新方法 = 同签名
    函数 + 注册一行——立项书后续"预测效果标签"等方法由此扩展）。"""
    def deco(fn):
        if name in LABEL_METHODS:
            raise ValueError(f"标签方法重复注册: {name}")
        LABEL_METHODS[name] = fn
        return fn
    return deco


def resolve_label_method(name: str) -> Callable:
    fn = LABEL_METHODS.get(name)
    if fn is None:
        raise ValueError(f"未知标签方法 '{name}'，当前支持: {sorted(LABEL_METHODS)}")
    return fn


@dataclass
class LabelTask:
    """标签计算的统一输入（注册表函数的统一签名——未来标签方法只消费
    本结构的不同子集；序列号使用统一编号空间，跨池场景由构建方偏移）。"""
    query_future_norm: torch.Tensor  # (Q, H) device：查询 future 标准化
    cand_future_norm: torch.Tensor   # (N, H) device：候选 future 标准化
    query_finite: torch.Tensor       # (Q,) device bool：查询 future 全有限
    cand_finite: torch.Tensor        # (N,) device bool：候选 future 全有限
    query_series: np.ndarray         # (Q,) int64：查询序列号（统一编号空间）
    cand_series: np.ndarray          # (N,) int64
    query_start: np.ndarray          # (Q,) int64：查询窗起点
    cand_start: np.ndarray           # (N,) int64
    gap: int                         # 同序列重叠剔除的扩展距离（0 = 相交即剔除）
    window: int                      # 窗口总长 C+H（gap 排除区间推导）


@register_label_method("future_mse")
def _label_future_mse(task: LabelTask) -> Tuple[np.ndarray, np.ndarray]:
    """立项书 §4.2：d(v_j, y) = MSE(Norm(v_j), Norm(y))，最小者为正样本，
    距离较大者为负样本（InfoNCE 下负样本由批内其他查询的正样本承担）。

    排除规则（gap 约束，同序列 only）：候选 start ∈
    (q_start − gap − window, q_start + gap + window) 开区间 → 剔除，
    即候选窗 [start, start+window) 与查询扩展窗
    [q_start−gap, q_start+window+gap) 相交即剔（gap=0 = 有任何重叠剔；
    查询自身窗口因自相交必被剔除——平凡正样本防御）。

    返回 (positives (Q,) int64, dists (Q,) float64)；非有限 future 的
    查询行正样本 = -1、距离 = inf（调用方以 finite 掩码消费）。有效查询
    若无可选候选（全部被 gap 排除或候选 future 非有限）→ fail-loud。
    """
    q = task.query_future_norm
    cands = task.cand_future_norm
    n_c = cands.shape[0]
    h = q.shape[1]
    device = q.device

    positives = np.full(q.shape[0], -1, dtype=np.int64)
    dists = np.full(q.shape[0], np.inf, dtype=np.float64)

    cand_norm2 = (cands ** 2).sum(dim=1)                    # (N,) fp32
    cand_start_t = torch.as_tensor(task.cand_start, device=device)
    cand_series_t = torch.as_tensor(task.cand_series, device=device)
    cand_fin_row = task.cand_finite.unsqueeze(0)            # (1, N) 广播行

    finite_rows = np.where(task.query_finite.cpu().numpy())[0]
    q_start_sel = task.query_start[finite_rows]
    q_series_sel = task.query_series[finite_rows]
    lo = q_start_sel - task.gap - task.window + 1           # 排除区间闭形式 [lo, hi]
    hi = q_start_sel + task.gap + task.window - 1
    # 以下三个张量与 finite_rows **按位置对齐**（第 i 行对应 finite_rows[i]
    # 的查询）——分块循环内必须按位置 [q0, q0+len(rows)) 切片，不得用
    # 全局序号 rows 索引（2026-11-30 修复：未切片导致掩码 (N, Bc) 与分数
    # (Bq, Bc) 维度错配，四个训练作业全部失败）。
    lo_t = torch.as_tensor(lo, device=device).unsqueeze(1)  # (Nf, 1)
    hi_t = torch.as_tensor(hi, device=device).unsqueeze(1)
    q_ser_t = torch.as_tensor(q_series_sel, device=device).unsqueeze(1)

    logger.info(f"future_mse 标注开始: {len(finite_rows)} 查询 × {n_c} 候选 "
                f"(gap={task.gap}, 分块 {LABEL_QUERY_CHUNK}×{LABEL_CAND_CHUNK})")
    for q0 in range(0, len(finite_rows), LABEL_QUERY_CHUNK):
        rows = finite_rows[q0: q0 + LABEL_QUERY_CHUNK]
        n_rows = len(rows)
        qf = q[rows]                                        # (Bq, H)
        qn2 = (qf ** 2).sum(dim=1)                          # (Bq,)
        lo_c = lo_t[q0: q0 + n_rows]                        # (Bq, 1) 按位置切片
        hi_c = hi_t[q0: q0 + n_rows]
        qs_c = q_ser_t[q0: q0 + n_rows]
        best_val = np.full(n_rows, np.inf)
        best_idx = np.full(n_rows, -1, dtype=np.int64)
        for c0 in range(0, n_c, LABEL_CAND_CHUNK):
            cf = cands[c0: c0 + LABEL_CAND_CHUNK]           # (Bc, H)
            # (Bq, Bc) = (||a||² + ||b||² − 2a·b) / H，clamp 消浮点负尾
            scores = (qn2[:, None] + cand_norm2[c0: c0 + LABEL_CAND_CHUNK][None, :]
                      - 2.0 * (qf @ cf.T)) / h
            scores = torch.clamp_min(scores, 0.0)
            cs = cand_start_t[c0: c0 + LABEL_CAND_CHUNK].unsqueeze(0)   # (1, Bc)
            cser = cand_series_t[c0: c0 + LABEL_CAND_CHUNK].unsqueeze(0)
            excl = (cser == qs_c) & (cs >= lo_c) & (cs <= hi_c)
            scores = scores.masked_fill(
                excl | ~cand_fin_row[:, c0: c0 + LABEL_CAND_CHUNK], float("inf"))
            s_np = scores.detach().cpu().numpy()
            local = np.argmin(s_np, axis=1)                 # 首现 = 块内平局取更小序号
            local_val = s_np[np.arange(n_rows), local]
            improve = local_val < best_val                  # 严格小于 → 跨块平局取更小序号
            upd = np.where(improve)[0]
            best_val[upd] = local_val[upd]
            best_idx[upd] = c0 + local[upd]
        positives[rows] = best_idx
        dists[rows] = best_val
        logger.info(f"future_mse 标注进度: {min(q0 + LABEL_QUERY_CHUNK, len(finite_rows))}"
                    f"/{len(finite_rows)} 查询完成")

    if np.isinf(dists[finite_rows]).any():
        raise ValueError(
            "存在有效查询无可选候选（全部候选被 gap 排除或候选 future 非有限）"
            "——检查训练池规模 / gap 配置 / 数据缺失情况")
    return positives, dists


# ---------------------------------------------------------------------------
# 构建入口
# ---------------------------------------------------------------------------
def _row_zscore(x: torch.Tensor) -> torch.Tensor:
    """逐行标准化（有限位置统计 + eps 分母，镜像 assemble._zscore 口径；
    非有限位置输出 0——行有效性由调用方以 finite 掩码另行剔除，本函数
    只保证无 NaN/inf 传播）。"""
    valid = torch.isfinite(x)
    count = valid.sum(dim=1, keepdim=True).clamp(min=1)
    x0 = torch.where(valid, x, torch.zeros_like(x))
    mean = x0.sum(dim=1, keepdim=True) / count
    diff = torch.where(valid, x - mean, torch.zeros_like(x))
    std = torch.sqrt((diff ** 2).sum(dim=1, keepdim=True) / count) + 1e-7
    return torch.where(valid, diff / std, torch.zeros_like(x))


def _extract_futures(seqs, refs, c: int, h: int) -> np.ndarray:
    """按引用切出全部 future 段 → (N, H) float32 矩阵（引用式现切；
    **仅服务标签计算，绝不进入编码器输入**——泄漏红线 1）。"""
    out = np.empty((len(refs), h), dtype=np.float32)
    for i, (s, start) in enumerate(refs):
        out[i] = seqs[s][start + c: start + c + h]
    return out


def _normalize_futures(seqs, refs, c: int, h: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
    """future 矩阵 → (标准化矩阵, 有限掩码)（device 上）。"""
    raw = torch.as_tensor(_extract_futures(seqs, refs, c, h), device=device)
    finite = torch.isfinite(raw).all(dim=1)
    futures_norm = _row_zscore(torch.where(finite[:, None], raw, torch.zeros_like(raw)))
    return futures_norm, finite


def _series_start_arrays(refs) -> Tuple[np.ndarray, np.ndarray]:
    """引用集合 → (序列号数组, 起点数组)（标注掩码的向量化输入）。"""
    return (np.array([s for s, _ in refs], dtype=np.int64),
            np.array([t for _, t in refs], dtype=np.int64))


def build_pool_samples(train_seqs, config: TrainingConfig, device) -> PoolSamples:
    """训练池样本集构建：候选宇宙枚举 → future 标注（按 label_method 分发）。

    候选宇宙 = enumerate_library_windows(train_seqs, C, H, step_size)——
    与推理建库同一枚举函数同几何（训练分布 = 推理分布的构造性保证）。
    查询 = 候选宇宙自身（每个窗口既是候选也是查询）。"""
    c = config.data.context_length
    h = config.data.prediction_length
    refs = enumerate_library_windows(train_seqs, c, h, config.step_size)
    if not refs:
        raise ValueError("训练池为空：没有任何可枚举的候选窗口（检查数据集与 C/H 配置）")

    futures_norm, finite = _normalize_futures(train_seqs, refs, c, h, device)
    label_fn = resolve_label_method(config.label_method)
    ref_series, ref_start = _series_start_arrays(refs)
    positives, dists = label_fn(LabelTask(
        query_future_norm=futures_norm, cand_future_norm=futures_norm,
        query_finite=finite, cand_finite=finite,
        query_series=ref_series, cand_series=ref_series,
        query_start=ref_start, cand_start=ref_start,
        gap=config.gap, window=c + h,
    ))

    n_invalid = int((~finite.cpu().numpy()).sum())
    if n_invalid:
        logger.warning(f"训练池 {n_invalid}/{len(refs)} 窗口 future 含非有限值，"
                       f"已从查询/正样本中剔除")
    valid_dists = dists[np.isfinite(dists)]
    logger.info(
        f"训练池样本就绪: {len(refs)} 窗口 (step={config.step_size}, gap={config.gap}, "
        f"标签={config.label_method}); 正样本距离 mean={valid_dists.mean():.4f} / "
        f"median={np.median(valid_dists):.4f}（标准化 future MSE，越小越相似）")
    return PoolSamples(
        refs=refs, seqs=train_seqs,
        query_refs=refs, cand_refs=refs, query_seqs=train_seqs, cand_seqs=train_seqs,
        futures_norm=futures_norm, finite=finite,
        positives=positives, positive_dist=dists,
    )


def build_valid_samples(valid_seqs, pool: PoolSamples, train_seqs,
                        config: TrainingConfig, device) -> ValidSamples:
    """验证池样本集构建：valid_seqs 查询 + 训练池候选（纯跨序列语义）。

    valid 为空/过短（无 C+H 完整窗口）→ fail-loud（selection_metric=
    'valid_loss' 时致命；'train_loss' 时由调用方决定是否豁免——见
    train_loop.train_one 的降级分支）。"""
    c = config.data.context_length
    h = config.data.prediction_length
    query_refs = enumerate_library_windows(valid_seqs, c, h, config.step_size)
    if not query_refs:
        raise ValueError(
            "验证池为空：valid_seqs 没有任何 C+H 完整窗口"
            f"（selection_metric='valid_loss' 需要验证段；无验证段的数据配置"
            f"应改用 selection_metric='train_loss'）")
    futures_norm, finite = _normalize_futures(valid_seqs, query_refs, c, h, device)
    label_fn = resolve_label_method(config.label_method)
    offset = len(train_seqs)          # 序列编号空间偏移（见 ValidSamples docstring）
    q_series = np.array([s + offset for s, _ in query_refs], dtype=np.int64)
    q_start = np.array([t for _, t in query_refs], dtype=np.int64)
    pool_series, pool_start = _series_start_arrays(pool.refs)
    positives, dists = label_fn(LabelTask(
        query_future_norm=futures_norm, cand_future_norm=pool.futures_norm,
        query_finite=finite, cand_finite=pool.finite,
        query_series=q_series, cand_series=pool_series,
        query_start=q_start, cand_start=pool_start,
        gap=config.gap, window=c + h,
    ))
    logger.info(f"验证池样本就绪: {len(query_refs)} 查询（候选 = 训练池 {len(pool.refs)} 窗，"
                f"纯跨序列检索语义）")
    return ValidSamples(
        query_refs=query_refs, query_seqs=valid_seqs,
        cand_refs=pool.refs, cand_seqs=train_seqs,
        futures_norm=futures_norm, finite=finite,
        positives=positives, positive_dist=dists,
    )


def gather_windows(seqs, refs, indices, length: int) -> np.ndarray:
    """按引用批量现切窗口前缀（indices → (B, length) float32）。

    查询段（C）与正样本前缀段（Cr，当前 Cr==C）共用本原语——编码器
    输入绝不含 future（泄漏红线 1 的执行点；交付 future 属推理期命中
    还原，见 retrieval/windows.restore_window，不归训练栈）。"""
    out = np.empty((len(indices), length), dtype=np.float32)
    for row, i in enumerate(indices):
        s, start = refs[i]
        out[row] = seqs[s][start: start + length]
    return out
