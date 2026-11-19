"""retrieval_metrics.py — 检索质量指标（T5：Recall@k / future-MSE 距离）。

研究思路 §6 的两层指标体系：
    第一层（本模块）：检索质量——检索器命中的候选，其真实 future 与查询
    真值 future 的接近程度，回答"检索本身准不准"（研究问题 1/3）；
    第二层（既有 evaluate_forecasts）：最终预测质量（MASE / WQL），
    回答"更准的检索是否帮到 Chronos"（研究问题 2）。
    文档明言两层结论可能背离（检索准 ≠ 预测好），必须分开报告。

"好"的检索的 ground truth（研究思路 §4.2 标签协议，与训练侧 T7 同源）：
    v_j 与 y 各自 z-score 标准化后的 MSE 最小。
    数值捷径：z-score 后每行均值 0 / 方差 1，故 ||u||² = H，
    MSE = 2(1 - cos)——距离矩阵一次矩阵乘完成，且与逐元素 MSE 严格相等
    （不是近似），免除 (B, N, H) 广播中间张量。

指标定义：
    recall@k   = 查询中"算法 top-k 命中 ∩ future-MSE top-k 真值"非空的比例；
    mse_top1   = 算法 top-1 命中候选的 future-MSE 的均值（越小越好）；
    mse_oracle = 每查询 future-MSE 最小值的均值（任何检索器的下界）；
    recall_floor@k = k / N_cand（随机检索的期望 recall，作 sanity 参照）。

接线协议：run_unit 在 evaluation_config 之外、retrieval_config 段携带
    retrieval_metrics: true 开关（自由键，随 config 快照参与 skip 全等
    匹配——开开关 = 该单元失效重跑，指标与同次预测同链路落盘）。
    算法侧经 retrieve_match_indices 协议提供检索决策（naive_raf /
    window_encoder / random_retrieval 已实现）。

防泄漏：y（查询真值 future）只在本模块做评估、永不进任何编码器输入；
    候选库全部来自 train_df（与预测侧同一份库）。
"""

import logging

import numpy as np
import torch

from RAG_TSFM.config_util import SYS_DEVICE
from RAG_TSFM.retrieval.base import enumerate_library_windows

logger = logging.getLogger(__name__)

_DEFAULT_RECALL_KS = (1, 5)
_DEFAULT_QUERY_BATCH = 256


# ---------------------------------------------------------------------------
# 标准化：z-score（nan-aware）→ 单位 L2 范数
# ---------------------------------------------------------------------------
def _zscore_unit_normalize(x: torch.Tensor) -> torch.Tensor:
    """行标准化：各自 z-score 后归一到单位范数（研究思路 §4.2 的"先各自
    标准化再算距离"）。

    - z-score 后 MSE = 2(1 - cos)（见模块 docstring 的推导）；
    - 常数行（std=0）标准化后为 0 向量，范数按 1 处理（不引入 NaN，
      距离退化为常数 2，语义 = "与任何东西都不相似也不奇异"）；
    - NaN 位置（个别数据集 label 含 NaN）：统计量用有限值掩码手算、
      标准化后 NaN 位置补 0（对 dot 只贡献 0，记录 warning 由调用方负责）；
    - 仅用老版本 torch 可用的基础 API（isfinite / where / sqrt / norm）——
      不依赖 torch.nanstd（1.11+）/ torch.linalg.vector_norm（1.10+）。
    """
    valid = torch.isfinite(x)
    count = valid.sum(dim=-1, keepdim=True).clamp(min=1).to(x.dtype)
    mu = torch.where(valid, x, torch.zeros_like(x)).sum(dim=-1, keepdim=True) / count
    diff = torch.where(valid, x - mu, torch.zeros_like(x))
    sd = torch.sqrt((diff * diff).sum(dim=-1, keepdim=True) / count)
    sd = torch.where(sd > 0, sd, torch.ones_like(sd))
    z = torch.where(valid, (x - mu) / sd, torch.zeros_like(x))
    norm = torch.norm(z, dim=-1, keepdim=True)
    norm = torch.where(norm > 0, norm, torch.ones_like(norm))
    return z / norm


# ---------------------------------------------------------------------------
# 真值 future 收集（与 test_data.input 按位置配对）
# ---------------------------------------------------------------------------
def _collect_query_futures(test_data, prediction_length: int):
    """收集 (input 条目列表, 每条查询的真值 future 数组)。

    gluonts 的 generate_instances 返回 TestDataset：.input 逐条给出
    截断到查询上下文的条目，.label 与之一一配对、其 target 含真值
    （本函数取末尾 H 段）。两侧顺序由 gluonts 成对生成保证一致，
    长度不一致 / label 缺失 → fail-loud（版本差异防不胜防，宁可炸）。
    """
    label_iter = getattr(test_data, "label", None)
    if label_iter is None:
        raise RuntimeError(
            "test_data 不提供 .label 迭代器（gluonts 版本差异？）——"
            "检索质量指标需要与 input 同序的真值 future，请检查 "
            "gluonts.dataset.split 的 generate_instances 返回类型"
        )
    inputs = list(test_data.input)
    labels = list(label_iter)
    if len(labels) != len(inputs):
        raise RuntimeError(
            f"test_data 的 input/label 条目数不一致：{len(inputs)} vs {len(labels)}"
            "（配对假设被破坏，拒绝猜测对应关系）"
        )
    futures = []
    for i, label in enumerate(labels):
        tgt = np.asarray(label["target"], dtype=np.float32)
        if len(tgt) < prediction_length:
            raise RuntimeError(
                f"label[{i}] 的 target 长度 {len(tgt)} < prediction_length="
                f"{prediction_length}——真值 future 不完整，无法评估检索质量"
            )
        futures.append(tgt[-prediction_length:])
    return inputs, futures


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_retrieval_quality_metrics(
    algo,
    train_df,
    pipeline,
    test_data,
    data_config,
    recall_ks: tuple = _DEFAULT_RECALL_KS,
    query_batch_size: int = _DEFAULT_QUERY_BATCH,
    device: str = SYS_DEVICE,
) -> dict:
    """对一个已构好的检索算法实例计算检索质量指标。

    Args:
        algo: build_algorithm 的产物（权重已加载）；须实现
            retrieve_match_indices 协议，库口径 = algo.config.step_size；
        train_df: 与预测侧同一份检索库（load_and_split_dataset 的 train）；
        pipeline: Chronos pipeline（naive_raf 嵌入需要；随机 / NN 算法忽略）；
        test_data: gluonts TestDataset（.input / .label 配对取查询与真值）；
        data_config: 取 prediction_length（H）；
        recall_ks: Recall@k 的 k 列表（默认 (1, 5)）。

    Returns:
        {"retrieval_n_queries", "retrieval_n_candidates",
         "retrieval_recall@k"(每个 k), "retrieval_recall_floor@k",
         "retrieval_future_mse_top1", "retrieval_future_mse_oracle"}
        ——键名带 retrieval_ 前缀，与预测指标（MASE / WQL）同 dict 落盘。
    """
    h = int(data_config.prediction_length)
    inputs, query_futures = _collect_query_futures(test_data, h)
    n_queries = len(inputs)
    if n_queries == 0:
        raise RuntimeError("test_data.input 为空——无查询可评估")

    contexts = [torch.tensor(e["target"]) for e in inputs]
    c = len(contexts[0])
    if any(len(ctx) != c for ctx in contexts):
        raise RuntimeError("查询上下文长度不一致（max_history 截断失效？）")

    # --- 候选宇宙：与算法自己的建库口径对表（口径漂移在此 fail-loud） ---
    step_size = getattr(algo.config, "step_size", None)
    if step_size is None:
        raise RuntimeError(
            f"{type(algo).__name__}.config 无 step_size 字段——指标模块无法"
            "复现其建库口径（请算法实现者对齐字段命名）"
        )
    candidates = enumerate_library_windows(train_df, c, h, step_size)
    n_cand = len(candidates)
    if n_cand == 0:
        raise RuntimeError(
            f"检索库为空（C={c}, H={h}, step={step_size}）——训练集无完整窗口"
        )

    # --- 候选 future 矩阵 (N, H) → 标准化 → 驻留 GPU ---
    cand_futures = np.empty((n_cand, h), dtype=np.float32)
    for j, (series_idx, start) in enumerate(candidates):
        target = train_df[series_idx]["target"]
        cand_futures[j] = np.asarray(target[start + c : start + c + h], dtype=np.float32)
    if np.isnan(cand_futures).any():
        logger.warning("检索库候选 future 含 NaN（训练集本不应有）——nan-aware 标准化兜底")
    f_mat = _zscore_unit_normalize(torch.from_numpy(cand_futures).to(device))

    index_of = {pair: j for j, pair in enumerate(candidates)}

    k_max = max(recall_ks)
    k_eff = min(k_max, n_cand)
    if k_eff < k_max:
        logger.warning(f"候选数 {n_cand} < k={k_max}，recall@{k_max} 按 top-{k_eff} 口径计算")

    # --- 逐查询块：算法检索决策 × future-MSE 真值 ---
    recall_hits = {k: 0 for k in recall_ks}
    mse_top1_sum, mse_oracle_sum = 0.0, 0.0
    for qstart in range(0, n_queries, query_batch_size):
        qend = min(qstart + query_batch_size, n_queries)
        block_ctx = contexts[qstart:qend]
        y_block = np.stack(query_futures[qstart:qend])
        if np.isnan(y_block).any():
            logger.warning(f"查询真值 future[{qstart}:{qend}] 含 NaN——nan-aware 标准化兜底")
        y_mat = _zscore_unit_normalize(torch.from_numpy(y_block).to(device))

        # (B, N)：z-scored future 的严格 MSE = 2(1 - cos)
        dist = 2.0 - 2.0 * (y_mat @ f_mat.T)

        # 算法侧检索决策（flat：查询主序、每查询 k_eff 条）
        hits = algo.retrieve_match_indices(
            train_df, pipeline, block_ctx, h, k=k_eff
        )
        expected = (qend - qstart) * k_eff
        if len(hits) != expected:
            raise RuntimeError(
                f"retrieve_match_indices 返回 {len(hits)} 条，期望 {expected}"
                f"（{qend - qstart} 查询 × top-{k_eff}）——协议违约"
            )
        try:
            hit_idx = [index_of[pair] for pair in hits]
        except KeyError as e:
            raise RuntimeError(
                f"算法命中的库窗口 {e} 不在指标模块的候选宇宙中——两侧建库"
                f"口径漂移（step_size / 窗口长度），必须对齐后重评"
            ) from e

        oracle_vals, _ = torch.min(dist, dim=1)
        mse_oracle_sum += float(oracle_vals.sum())

        for row in range(qend - qstart):
            retrieved = hit_idx[row * k_eff : (row + 1) * k_eff]
            mse_top1_sum += float(dist[row, retrieved[0]])
            # 真值 top-k：future-MSE 最小的 k 条
            for k in recall_ks:
                kk = min(k, k_eff)
                gt = set(torch.topk(dist[row], kk, largest=False).indices.tolist())
                if gt.intersection(retrieved[:kk]):
                    recall_hits[k] += 1

    result = {
        "retrieval_n_queries": n_queries,
        "retrieval_n_candidates": n_cand,
    }
    for k in recall_ks:
        result[f"retrieval_recall@{k}"] = recall_hits[k] / n_queries
        result[f"retrieval_recall_floor@{k}"] = min(k, n_cand) / n_cand
    result["retrieval_future_mse_top1"] = mse_top1_sum / n_queries
    result["retrieval_future_mse_oracle"] = mse_oracle_sum / n_queries
    logger.info(
        "检索质量指标: " + ", ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in result.items()
        )
    )
    return result
