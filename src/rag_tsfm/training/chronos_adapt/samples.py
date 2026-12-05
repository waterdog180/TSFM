# src/rag_tsfm/training/chronos_adapt/samples.py
"""
samples.py —— 增强样本流（微调训练对的构造；两路线的唯一差异面）
================================================================

【定位】FinetuneConfig → 预组装 (增强上下文, future) 训练对。四条口径：

  a. **组装走生产同一路径**：每个样本经 retrieval.assemble.assemble_context
     （归一化 → 连续性对齐 → 拼接 → 段间标记）产出——与评估组装逐位
     同构（"训练分布=推理分布"纪律的微调版）；归一化统计量取查询段
     （assemble 口径），token 化时 tokenizer 的全局 mean-abs 缩放由
     trainer 借 vendored context_input_transform 完成（与评估
     pipeline.predict 内部路径一致）；
  b. **参考池恒取 train split**（评估口径镜像：检索库建于训练宇宙，
     查询来自其他 split——2026-12-03 冒烟修正：此前 val 流查询与参考
     同取 valid 段，series 划分下 valid 仅 1 条序列，跨序列约束必然
     失败）。train 流查询 = train 池窗口；val 流查询 = valid 段窗口
     （series 划分下与 train 宇宙天然不相交；valid 为空时回退 train 池
     并显式告警——选择信号仍在训练宇宙内、跨序列口径保持）；
  c. **跨序列强制**（random 与 naive_raf 同口径）：参考窗口排除与查询
     同序列的条目——查询取自宇宙自身窗口，若允许同序列，自检（相似度
     1.0）与相邻重叠窗口构成"假强参考"，破坏结构训练纯度。序号比对
     说明：val 查询（valid 段枚举）与参考池（train 段枚举）的序列号
     分属两个索引空间——series 划分下两空间序列本不相交，按序号比对
     属保守排除（无害偏严）；temporal 划分下同序号即同序列，排除精确；
  d. **确定性**：样本集一次性预生成（rng 由 train_seed + 格序号 + 流
     序号派生），同身份重训的样本流逐位一致（判重幂等的样本侧基础）。

【参考来源策略】（决断 2026-12-03：三策略做成可选项，首轮验证只用
  random）
  - random        参考窗口 = 参考池内跨序列均匀随机（零信息，纯结构
                  训练——用户"混合数据集×随机检索构造通用权重"的设想）；
  - naive_raf     参考窗口 = Chronos encoder 嵌入（pipeline.embed，评估
                  同源）cosine top-1 的池内最相似窗口（零训练参数、算法
                  无关的有信息参考）；
  - mixed         逐样本按 mixed_ratio 掷币在两者间选择（缓解纯 random
                  的"忽略插入段"倾向）。
  可学习算法（cnn/transformer）的命中不进微调样本——通用权重不得绑死
  特定检索器（用户决断：与具体检索算法无关）。

【512 防线】augmented 长度 = (C+H)+C+标记 ≤ CHRONOS_MAX_CONTEXT 构建期
  断言（镜像 run_marker_ablation 的同名防线；超限 fail-loud）。
"""

import logging
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from rag_tsfm.data.data_loader import load_data
from rag_tsfm.retrieval.assemble import assemble_context
from rag_tsfm.retrieval.windows import enumerate_library_windows

logger = logging.getLogger(__name__)

CHRONOS_MAX_CONTEXT = 512   # vendored Chronos 位置上限（augmented 总长防线）


@dataclass
class FinetuneSample:
    """单个微调训练对（预组装数组；训练循环只做 token 化与批对齐）。"""
    cell: Tuple[int, int]        # (C, H) 几何格（溯源/日志用）
    augmented: np.ndarray        # 增强上下文（assemble_context 产出；含标记）
    future: np.ndarray           # future 段（查询段后的 H 点，原始尺度）
    ref_series: int              # 参考段来源序列号（参考池审计字段）
    query_series: int            # 查询段来源序列号（跨序列口径审计字段）


def _pool_for_cell(seqs: list, c: int, h: int, step_size: int) -> List[Tuple[int, int]]:
    """窗口宇宙枚举（与检索建库同函数同几何——"训练池 = 实验建库宇宙"
    纪律的微调复用）。返回 [(series_idx, start), ...]，窗口 = 序列的
    [s : s+C+H] 段（前缀 C+H 即参考段形态，前缀 C 即查询形态）。"""
    refs = enumerate_library_windows(seqs, c, h, step_size)
    if not refs:
        raise ValueError(f"窗口宇宙为空：C={c}, H={h} 无可枚举窗口（序列过短？）")
    return refs


def _pick_random_ref(rng: np.random.Generator, ref_pool: List[Tuple[int, int]],
                     q_si: int) -> int:
    """跨序列随机参考（排除与查询同序列的全部条目；无合法参考 fail-loud
    ——cross-series 口径下不可行即配置/数据错误）。"""
    candidates = [i for i, (si, _) in enumerate(ref_pool) if si != q_si]
    if not candidates:
        raise ValueError(
            f"random 参考策略要求跨序列采样，但参考池 {len(ref_pool)} 个窗口"
            f"全部与查询同序列（series_idx={q_si}）——检查数据集划分口径")
    return int(candidates[rng.integers(len(candidates))])


def _embed_windows(pipeline, windows: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """窗口批嵌入（Chronos encoder，评估同源）→ (N, d) L2 归一化。

    windows 为 (N, L) float 数组（NaN 左填充对齐到批内最长——与
    pipeline.predict 的上下文对齐口径一致）。mean-pool 取有效位置。"""
    import torch
    embs = []
    for i in range(0, len(windows), batch_size):
        chunk = windows[i: i + batch_size]
        emb, _ = pipeline.embed(torch.as_tensor(chunk, dtype=torch.float32))
        # emb: (B, T, d)——T 轴 mean-pool（NaN 位置已被 attention mask 排除）
        valid = torch.isfinite(emb).all(dim=-1, keepdim=True)
        pooled = (emb * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
        embs.append(torch.nn.functional.normalize(pooled, dim=1).cpu())
    return torch.cat(embs, dim=0).numpy()


def _pick_similarity_refs(pipeline, ref_pool: List[Tuple[int, int]], ref_seqs: list,
                          queries: List[Tuple[int, Tuple[int, int], np.ndarray]],
                          c: int, h: int) -> List[int]:
    """naive_raf 参考：参考池前缀 (C+H) 窗口嵌入库一次构建 → 每查询
    cosine top-1（排除同序列条目——置 -inf；numpy argmax 首现 = 平局取
    更小引用序号，镜像检索打分口径）。queries = [(q_si, q_ref, C窗口)]。"""
    pool_arr = np.stack([
        ref_seqs[si][s: s + c + h] for (si, s) in ref_pool])
    pool_emb = _embed_windows(pipeline, pool_arr)             # (N, d) 归一化
    q_arr = np.stack([w for _, _, w in queries])
    q_emb = _embed_windows(pipeline, q_arr)                   # (M, d) 归一化
    scores = q_emb @ pool_emb.T                               # (M, N) cosine
    for mi, (q_si, _, _) in enumerate(queries):
        same_series = np.array([si == q_si for si, _ in ref_pool])
        scores[mi, same_series] = -np.inf
    chosen = []
    for mi in range(len(queries)):
        row = scores[mi]
        if not np.isfinite(row).any():
            raise ValueError(
                "naive_raf 参考采样：整行分数非有限（参考池与查询序列完全"
                "同源且被同序列排除——检查数据集划分口径）")
        chosen.append(int(np.argmax(row)))
    return chosen


def build_finetune_samples(config, device: str, pipeline=None) -> dict:
    """FinetuneConfig → 预组装样本流 {"train": [...], "val": [...],
    "cell_stats": [...]}。

    mix_mode = no_mix：universe 单条目（cross_* 预留值在 config 层已
    fail-loud，接入时在此扩展多集采样器）。参考池恒取 train split
    （口径 b）；train 流查询 = train 池窗口，val 流查询 = valid 段窗口
    （series 划分下与 train 宇宙不相交；valid 为空回退 train 池 + 显式
    告警）。marker 经 config.segment_markers()（build_segment_markers
    共享路径）。"""
    if config.mix_mode != "no_mix":                        # 双保险（config 层已拦）
        raise NotImplementedError(f"mix_mode='{config.mix_mode}' 未实现")
    dc = config.universe[0]
    train_seqs, valid_seqs, _ = load_data(dc)
    markers = config.segment_markers()

    per_cell_train = max(1, config.samples_per_epoch // len(config.cells))
    per_cell_val = max(1, config.val_samples // len(config.cells))

    # 参考池恒取 train split（口径 b——评估口径镜像：库建于训练宇宙）
    ref_pool_by_cell = {cell: _pool_for_cell(train_seqs, cell[0], cell[1], config.step_size)
                        for cell in config.cells}
    # val 查询流：valid 段优先（与 train 宇宙不相交 = 真留出选择信号）；
    # valid 为空（数据集无 valid 段）→ 回退 train 池 + 显式告警。
    val_fallback = not valid_seqs
    query_seqs_by_stream = {"train": train_seqs,
                            "val": valid_seqs if valid_seqs else train_seqs}
    if val_fallback:
        logger.warning(
            "valid 段为空（数据集划分未产出留出序列）——val 选择信号回退"
            " train 池窗口（跨序列口径保持，与 train 流窗口可能相邻）")

    streams = {}
    for split_name, query_seqs in query_seqs_by_stream.items():
        quota = per_cell_train if split_name == "train" else per_cell_val
        samples: List[FinetuneSample] = []
        cell_stats = []
        for ci, (c, h) in enumerate(config.cells):
            query_refs = _pool_for_cell(query_seqs, c, h, config.step_size)
            ref_pool = ref_pool_by_cell[(c, h)]
            rng = np.random.default_rng([config.train_seed, ci,
                                         0 if split_name == "train" else 1])
            query_idx = rng.integers(len(query_refs), size=quota)

            # 参考索引解算（按策略；q_si = 查询的序列号，供跨序列排除）。
            # 查询构造按 query_idx **索引取窗**（严禁 zip 配对——quota 超过
            # 池大小时 zip 会错位并截断样本，2026-12-03 场景仿真捕获）。
            def _similarity_queries():
                qs = []
                for qi in query_idx:
                    si, s = query_refs[int(qi)]
                    qs.append((si, (si, s), query_seqs[si][s: s + c]))
                return qs

            ref_idx: List[int]
            if config.reference_policy == "random":
                ref_idx = [_pick_random_ref(rng, ref_pool, query_refs[int(qi)][0])
                           for qi in query_idx]
            elif config.reference_policy == "naive_raf":
                if pipeline is None:
                    raise ValueError("naive_raf 参考策略需要 pipeline（Chronos encoder）")
                ref_idx = _pick_similarity_refs(
                    pipeline, ref_pool, train_seqs, _similarity_queries(), c, h)
            else:  # mixed
                if pipeline is None:
                    raise ValueError("mixed 参考策略需要 pipeline（naive_raf 分支依赖）")
                naf_idx = _pick_similarity_refs(
                    pipeline, ref_pool, train_seqs, _similarity_queries(), c, h)
                ref_idx = []
                for qi in query_idx:
                    q_si = query_refs[int(qi)][0]
                    ref_idx.append(
                        naf_idx[len(ref_idx)] if rng.random() > config.mixed_ratio
                        else _pick_random_ref(rng, ref_pool, q_si))

            for qi, ri in zip(query_idx, ref_idx):
                si, s = query_refs[int(qi)]
                rsi, rs = ref_pool[ri]
                query_window = query_seqs[si][s: s + c]
                future = query_seqs[si][s + c: s + c + h]
                ref_window = train_seqs[rsi][rs: rs + c + h]
                augmented, mean, std = assemble_context(query_window, [ref_window], markers)
                if len(augmented) > CHRONOS_MAX_CONTEXT:
                    raise ValueError(
                        f"增强上下文长度 {len(augmented)} 超出 Chronos 位置上限 "
                        f"{CHRONOS_MAX_CONTEXT}（C={c}, H={h}, markers="
                        f"{config.marker_scheme_id}——调整几何或标记长度）")
                samples.append(FinetuneSample(
                    cell=(c, h), augmented=augmented, future=future,
                    ref_series=rsi, query_series=si))
            cell_stats.append({"cell": (c, h), "query_pool": len(query_refs),
                               "ref_pool": len(ref_pool), "quota": quota})
        streams[split_name] = samples
        if split_name == "train":
            streams["cell_stats"] = cell_stats
    logger.info(
        f"微调样本流构建完成: train={len(streams['train'])}, "
        f"val={len(streams['val'])}, policy={config.reference_policy}, "
        f"scheme={config.marker_scheme_id}, universe={dc.dataset_name}, "
        f"cells={config.cells}, val_fallback={val_fallback}")
    return streams
