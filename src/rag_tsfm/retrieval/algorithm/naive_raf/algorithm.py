# src/rag_tsfm/retrieval/algorithm/naive_raf/algorithm.py
"""
naive_raf/algorithm.py —— Naive RAF：Chronos 编码器嵌入 + 逐 token L2 检索
==========================================================================

【要求（镜像原仓库 naive_raf.py）】
  1. 建库：库窗口按 step_size 枚举；相似度嵌入只取窗口"前缀 Cr 段"
     （原仓库 build_library_embed_cache：segment_values = target[i:i+Cr]）。
     **零驻留改造（2026-11-21 晚，用户分阶段检索提议 + monash_weather 压测
     800GB 边界定案）**：建库阶段只枚举引用、不预嵌入库——嵌入挪到检索期
     "现切现嵌现销"（见 resolve_hits）。动机：嵌入全量 CPU 驻留在
     monash_weather×base 实测 ~403GB（N≈260 万窗口），拼接瞬时双倍峰值
     ~806GB 触发主机 OOM-killed；本算法库窗口单元内只被顺序消费一次，
     嵌入时点可无损后移——总算力不变（每窗口仍只嵌一次），内存峰值从
     O(库大小) 降到 O(块)，并省去 1×库大小的 PCIe 搬运。硬盘暂存仍被
     硬性禁止（决断 2026-11-21）——本方案不需要任何暂存；
  2. 检索（库外环翻转 + 零驻留）：查询批量嵌入一次 → 库分块外环——每块
     窗口按引用现场切片、微批嵌入（微批边界全局对齐 lib_build_batch_size，
     与旧驻留建库的嵌入批分组逐位一致）、攒块上 GPU 对全部查询算逐 token
     L2，CPU 侧逐查询合并运行 top-k，块用完即弃；块大小由显存预算推导
     （SCORE_BUDGET_BYTES，不使用建库批大小）；GPU 流量 = 0（嵌入与打分
     同设备，旧"库驻留 CPU + 逐块 PCIe 搬运"形态作废）；
  3. 命中交付 Cr+Hr 全窗（相似过去 + 其真实未来），还原与拼接归共享层；
  4. 无自有权重（即插即用）；训练型编码器算法（window_encoder 等）届时
     以独立子包接入并消费训练 checkpoint。

【已知口径说明】
  - top_k 为 RetrievalConfig 通用参数（自原仓库的每算法 top_n 上提）；
    论文口径 top_n=1，top_n>1 为已知偏差禁用（原仓库复现配置注明）——
    本算法构建期 fail-loud 仅接受 top_k=1，库外环的运行 top-k 只实现
    k=1 快路径；
  - 零驻留（决断 2026-11-21 晚）：库 = 仅引用集合（CandidateWindows），
    嵌入在检索期现嵌现销，峰值显存 O(块)、无 CPU 库驻留；建库失败暴露点
    后移（嵌入错误延后到检索段，仍在推理之前，manager 失败隔离不变）；
    嵌入批分组的全局对齐保证现嵌张量与旧预嵌张量逐位相同——已写入结果
    全部有效，无需重跑；
  - **Cr == C 约束**：本算法的相似度比对是查询上下文（C）嵌入 × 库前缀
    （Cr）嵌入的逐 token L2，要求 token 轴对齐，故当前 Cr 必须等于 C，
    长度不匹配直接报错（resolve_hits 内逐查询校验）；**不等长的额外处理
    机制 TODO**（池化/投影/分段比较等，留待适配其它算法时设计——Cr/Hr
    拆分正是为该类算法预留）。
"""

import logging
import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from ..base import RetrievalAlgorithmBase
from ...windows import enumerate_library_windows
from ...library import CandidateWindows
from .progress import ChunkedProgress

logger = logging.getLogger(__name__)


@dataclass
class NaiveRafConfig:
    """Naive RAF 算法独立参数（挂 unit_config.algorithm；镜像原仓库同名字段）。

    step_size 库窗口枚举步长（镜像原仓库 NaiveRAFConfig；
              原论文实验取 8，默认 1 镜像原仓库缺省）。
    """
    step_size: int = 1


class NaiveRafAlgorithm(RetrievalAlgorithmBase):
    """即插即用的 Naive RAF：Chronos 编码器嵌入 + 逐 token L2 距离 top-k。"""

    # 打分阶段显存预算（字节）：约束单次驻留 GPU 的库块 + 广播差值张量。
    # 系统资源参数（不影响实验结果，故为模块常量而非配置字段）；块大小与
    # 查询组大小由预算与嵌入形状联合推导——打分块的粒度标准是"一次上 GPU
    # 的库块字节量"，与现嵌微批（lib_build_batch_size）是两件事。
    # 槽位字节按 fp32 估算（实际 bf16 减半）——刻意保守，预算天然有余量。
    SCORE_BUDGET_BYTES = 4 << 30   # 4 GiB

    def __init__(self, config: NaiveRafConfig, top_k: int, pipeline):
        self.config = config
        self.top_k = top_k          # 每查询检索条数（RetrievalConfig 通用参数，工厂注入）
        self._pipeline = pipeline   # Chronos 管线（嵌入侧借其编码器；预测侧归 run_unit）
        # 零驻留建库的检索期依赖（build_library 装载，算法实例即单元生命周期）：
        self._train_seqs = None            # 库长序列（检索期按引用现切窗口内容）
        self._lib_build_batch_size = None  # 现嵌微批粒度（全局对齐，嵌入批分组
                                           # 与旧驻留建库逐位一致）
        self._prefix_length = None         # Cr：检索窗口上下文段（相似度输入长度）

    @classmethod
    def build(cls, retrieval_config, algorithm_config, pipeline):
        """工厂构建入口：top_k 取自 RetrievalConfig 通用参数；校验 fail-loud。

        论文口径 top_n=1：top_n>1 为已知偏差（原仓库复现配置禁用），库外环
        的运行 top-k 也只实现 k=1 快路径——构建期直接拦截。
        """
        top_k = getattr(retrieval_config, "top_k", None)
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"naive_raf 需要 RetrievalConfig.top_k >= 1，实际 {top_k}")
        if top_k != 1:
            raise ValueError(
                f"naive_raf 仅支持 top_k=1（论文口径 top_n=1；top_n>1 为已知偏差，"
                f"禁用），实际 {top_k}"
            )
        return cls(algorithm_config, top_k, pipeline)

    # ------------------------------------------------------------------
    # 建库：仅枚举引用（零驻留；嵌入挪至检索期现嵌现销）
    # ------------------------------------------------------------------
    @torch.no_grad()
    def build_library(self, train_seqs, context_length: int, prediction_length: int, lib_build_batch_size: int):
        """枚举候选窗口 → 返回"仅引用"库（零驻留，不预嵌）。

        入参 context_length / prediction_length 为检索窗口几何（Cr/Hr，
        管线从 RetrievalConfig 注入，与数据域 C/H 解耦）。train_seqs 与
        微批粒度在此装载（算法实例即单元生命周期，检索期按引用现切）。
        空训练库属配置/数据错误，fail-loud（不带病进测试流）。
        """
        self._prefix_length = context_length
        self._train_seqs = train_seqs
        self._lib_build_batch_size = lib_build_batch_size
        refs = enumerate_library_windows(
            train_seqs, context_length, prediction_length, self.config.step_size,
        )
        if not refs:
            raise ValueError("训练库为空：没有任何可枚举的候选窗口（检查数据集与 Cr/Hr 配置）")

        logger.info(
            f"naive_raf 库窗口枚举完成（零驻留）: {len(refs)} 个窗口 "
            f"(不预嵌——检索期现切现嵌现销, 内存峰值 O(块))"
        )
        return CandidateWindows(refs=refs)

    # ------------------------------------------------------------------
    # 批检索：查询批量嵌入 → 库分段"现嵌现销"（攒块打分 × CPU 合并）
    # ------------------------------------------------------------------
    @torch.no_grad()
    def resolve_hits(self, query_windows, library: CandidateWindows) -> list:
        """全部查询的批检索：零驻留流式实现，数值与旧驻留实现逐位一致。

        数值口径三条保证（可与旧记录对拍的依据）：
          a. 嵌入逐位一致——微批边界全局对齐 lib_build_batch_size，每个
             窗口的嵌入都在与旧驻留建库完全相同的批分组内计算（编码器
             前向确定性、批内逐行独立），现嵌张量与旧预嵌张量逐位相同；
          b. 距离与 top-k 逐位一致——逐 token L2 是"逐窗口独立归约"（D 轴
             norm → T 轴求和，窗口之间无跨轴运算），批/块维度只增加并行
             度，不改变每个窗口的归约序列；平局取更小引用序号：候选引用
             按枚举升序入块、块内 argmin 取首现、跨块"严格小于才替换"，
             两者共同等价于 (距离, 序号) 字典序；不依赖 torch.topk（其
             平局行为无保证）；
          c. 块大小无关——分块只影响启动次数与显存峰值，不影响任何数值
             （块边界 = block_size 整倍数，与旧驻留实现相同的分块）。

        流式组装：外环 = 全局对齐微批（按引用现切前缀 Cr 段 → pipeline.embed
        → GPU 张量），按块边界攒齐即打分现销；微批跨块边界时按行切分入块
        （行独立，切分不影响任何数值）。块大小推导同旧实现：t/d 取自查询
        嵌入（与库嵌入同编码器、Cr==C 已校验，形状必然一致）——
        slots = 预算 // (T·D·4)，qg = min(Q, 64)，b = slots // (qg+1)，
        预算同时覆盖库块（b 个槽位）与广播差值张量（qg·b 个槽位）。
        NaN 说明：原仓库依赖 topk 对 NaN 取最大值的性质绕开退化窗口；本
        重构数据域为干净序列数组（无 NaN），口径不受影响。
        """
        if library is None or len(library) == 0:
            raise RuntimeError("naive_raf 检索前必须先 prepare 建库（管线三段式契约）")
        if self._train_seqs is None or self._lib_build_batch_size is None:
            raise RuntimeError("naive_raf 建库状态缺失（prepare 未调用或算法实例被跨单元复用）")
        if not query_windows:
            return []

        # 当前算法要求查询上下文长度（C）与检索窗口上下文段（Cr）等长：
        # 逐 token L2 距离要求查询嵌入与库前缀嵌入 token 轴对齐。
        # TODO：不等长的额外处理机制（池化/投影/分段比较等）留待适配
        # 其它算法时设计（Cr/Hr 拆分即为该类算法预留）。
        for qw in query_windows:
            if len(qw) != self._prefix_length:
                raise RuntimeError(
                    f"naive_raf 要求 Cr == C（token 轴对齐），实际 "
                    f"Cr={self._prefix_length}, 查询上下文长度 C={len(qw)}；"
                    f"不等长适配机制见 TODO"
                )

        refs = library.refs
        n = len(refs)
        batch = self._lib_build_batch_size
        cr = self._prefix_length

        # ① 全部查询一次性批量嵌入（(Q, T, D)，设备在模型侧）
        q_emb, _ = self._pipeline.embed(
            torch.as_tensor(np.stack(query_windows), dtype=torch.float32)
        )
        q = q_emb.shape[0]
        t, d = q_emb.shape[1], q_emb.shape[2]   # 库嵌入形状必然相同（同编码器、Cr==C）

        # ② 块大小与查询组大小推导（显存预算：库块 + 广播差值张量）
        slot_bytes = t * d * 4                  # 单"窗口槽位"的 fp32 字节量（保守）
        slots = max(2, self.SCORE_BUDGET_BYTES // slot_bytes)
        q_group = min(q, 64)
        block_size = max(1, slots // (q_group + 1))

        # 逐查询运行 top-k 状态（CPU，k=1）：best_dist 初值 inf、best_idx
        # 初值 -1；跨块"严格小于才替换"保证平局取更小引用序号（先到块序号
        # 更小），与 (距离, 序号) 字典序一致。
        best_dist = np.full(q, np.inf)
        best_idx = np.full(q, -1, dtype=np.int64)

        # ③ 零驻留流式攒块：全局对齐微批嵌入 → 块边界攒齐打分现销
        started = time.perf_counter()
        # 进度行（仅 log 行为）：非 tty / RAF_PROGRESS_LINES=0 时降级为原日志。
        # 标签取 tokenizer.device（__post_init__ 同步的模型落位设备，含编号）——
        # ChronosPipeline 本体无 .device 属性，V2e 误取默认值只显示 [cuda]。
        progress = ChunkedProgress.create(
            logger,
            str(getattr(getattr(self._pipeline, "tokenizer", None), "device", None)
                or "cuda"),
        )
        n_blocks = math.ceil(n / block_size)
        done_blocks = 0
        buf, buf_len = [], 0        # 当前块的嵌入行（GPU 视图，攒齐即打分）
        next_flush = 0              # 当前待打分块的全局起始窗号
        for i in range(0, n, batch):
            chunk_refs = refs[i: i + batch]
            prefix_windows = [
                self._train_seqs[series_idx][start: start + cr]
                for series_idx, start in chunk_refs
            ]
            # pipeline.embed 内部完成分词与设备搬迁；返回 (B, T, D) 编码器嵌入
            chunk_emb, _ = self._pipeline.embed(
                torch.as_tensor(np.stack(prefix_windows), dtype=torch.float32)
            )
            # 微批行按块边界切分入块（行独立，切分不影响任何数值）
            row, rows = 0, chunk_emb.shape[0]
            while row < rows:
                take = min(rows - row, block_size - buf_len)
                buf.append(chunk_emb[row: row + take])
                buf_len += take
                row += take
                if buf_len == block_size:
                    block = buf[0] if len(buf) == 1 else torch.cat(buf, dim=0)
                    self._score_block(block, next_flush, q_emb, q_group, best_dist, best_idx)
                    next_flush += block_size
                    done_blocks += 1
                    buf, buf_len = [], 0
                    del block
                    progress.block_done(done_blocks, n_blocks)
            del chunk_emb   # 已消费行入块（视图持有所需部分），即时释放本地引用
        if buf_len:         # 末块不足 block_size
            block = buf[0] if len(buf) == 1 else torch.cat(buf, dim=0)
            self._score_block(block, next_flush, q_emb, q_group, best_dist, best_idx)
            done_blocks += 1
            del block
            progress.block_done(done_blocks, n_blocks)
        progress.finish()

        elapsed = time.perf_counter() - started
        logger.info(
            f"naive_raf 批检索完成: Q={q} 查询 × 库 {n} 窗口 "
            f"(现嵌 {n}×{t}×{d}, 微批 {batch}, 块大小 {block_size}, "
            f"块数 {done_blocks}, 耗时 {elapsed:.1f}s, 零驻留/PCIe=0)"
        )

        # ④ k=1 快路径：运行 top-k 已收敛为全局最小距离引用；每查询包一层
        # 命中列表（批接口协议：返回值与查询一一对齐的"列表的列表"，扁平
        # 返回会让消费方把元组解包成标量——已踩坑修复）
        return [[refs[i]] for i in best_idx.tolist()]

    def _score_block(self, block, block_start: int, q_emb, q_group: int, best_dist, best_idx) -> None:
        """单块打分 + 逐查询运行 top-k 合并（与旧驻留实现逐字同口径）。"""
        for q0 in range(0, q_emb.shape[0], q_group):
            q_chunk = q_emb[q0: q0 + q_group]
            # (qg,1,T,D) vs (1,nb,T,D) → token 维 L2 → token 轴求和 → (qg, nb)
            dist = torch.norm(
                q_chunk.unsqueeze(1) - block.unsqueeze(0), dim=3, p=2
            ).sum(dim=2)
            # GPU→CPU 边界转换：打分域保持 bf16（与旧逐查询实现的 topk
            # 计算域一致，逐位对拍前提）；numpy 不支持 BFloat16，在边界
            # 处先 .float() 转 fp32——bf16→fp32 为无损表示转换，argmin
            # 选择与旧实现逐位一致。
            d_np = dist.detach().float().cpu().numpy()
            rows = np.arange(d_np.shape[0])
            local = d_np.argmin(axis=1)            # 块内最小（首现 = 引用序号更小）
            local_val = d_np[rows, local]
            improve = local_val < best_dist[q0: q0 + d_np.shape[0]]
            r_idx = q0 + np.where(improve)[0]
            best_idx[r_idx] = block_start + local[improve]
            best_dist[r_idx] = local_val[improve]
        # 块用完即弃（调用方 del）
