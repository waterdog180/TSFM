# src/rag_tsfm/retrieval/algorithm/cnn/algorithm.py
"""
cnn/algorithm.py —— CNN 检索器：训练编码器低维嵌入库 + cosine top-k 检索
==========================================================================

【定位（TODO B 阶段 3）】第 1 个训练型检索算法（网络族 = CNN，见本子包
  model.py 的"一个算法子包只负责一类相似的神经网络"原则）。消费训练产物
  checkpoint（training/checkpoint_store 分级存储，逻辑名由
  run_learned_retriever_training.py 产物清单打印），推理期把库前缀段
  预编码为 L2 归一化 d 维嵌入（GPU 驻留），检索 = 归一化点积（cosine）
  top-k——与训练打分口径（归一化缩放点积）排序语义一致（τ 只进训练
  loss，归一化点积的排序对 τ 不敏感）。

【与 naive_raf 的形态差异（低维驻留 vs 零驻留现嵌）】
  naive_raf：库 = 仅引用，检索期"现切现嵌现销"——动机是 Chronos 编码器
    的嵌入是 (T, D) 逐 token 高维张量（全量 CPU 驻留在 monash_weather×base
    实测 ~403GB 触发 OOM 边界）；
  cnn：嵌入是全局池化后的 d 维向量（d=64 → ETTh C100 的 15.6 万窗口
    ≈ 40MB fp32），**建库期一次性预编码全库并 GPU 驻留**（EmbeddedLibrary
    形态——library.py 预留的向量库形态的首个消费方）；检索期查询分块
    编码 → 与全库矩阵乘 → CPU numpy argmax 合并 top-1。库编码单元内只算
    一次，检索打分零重复编码——低维驻留相对零驻留现嵌的算力优势。
  泄漏口径：编码器输入只有查询上下文段与库前缀段（训练口径 Cr==C），
  命中的 future 段由共享层按引用现还原（本算法不经手窗口内容交付）。

【数值口径（对拍依据，镜像 naive_raf 三条保证的 cnn 版）】
  a. 嵌入与批分组无关——CNN 前向逐行独立（实例归一化 / 卷积 / 全局池化
     均无跨行运算），建库与检索的嵌入批分组不影响任何数值（比 naive_raf
     的 bf16 微批对齐约束更弱：本算法编码全程 fp32）；权重来自 checkpoint
     一次性恢复（确定性加载，无随机源）；
  b. 打分与 top-1——归一化点积 fp32（GPU 矩阵乘）→ 分块 .float().cpu()
     → numpy argmax（首现 = 平局取更小引用序号；不依赖 torch.topk/argmax
     ——其平局行为无保证）；每查询对全库一次完整打分（查询分块、库不
     分块），块内 argmax 即全局 top-1，无跨块合并语义；
  c. 分块无关——查询分块只影响显存峰值与启动次数，不影响任何数值。

【约束与校验（fail-loud，镜像 naive_raf 口径）】
  - top_k 仅接受 1（RetrievalConfig 通用参数，论文口径 top_n=1；k>1 的
    确定性 top-k 实现留待解除该口径时设计）；
  - Cr == C（查询上下文与库前缀等长——当前实验口径，与 naive_raf 对齐；
    CNN 全局池化本可支持不等长输入，不等长适配机制 TODO）；
  - checkpoint 结构校验（构建期，早于建库暴露）：meta 身份的网络族必须
    为 "cnn"（跨族权重不可加载）+ 编码器结构超参与当前 model.py 重建
    实例逐项全等（结构漂移即不可加载权重）；
  - 建库空引用 / 检索前未建库 / 建库状态跨单元复用 → 一律报错。
"""

import logging
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from rag_tsfm.training.checkpoint_store import load_checkpoint

from ..base import RetrievalAlgorithmBase
from ...windows import enumerate_library_windows
from ...library import EmbeddedLibrary
from .model import build_encoder

logger = logging.getLogger(__name__)


@dataclass
class CnnRafConfig:
    """CNN 检索器算法独立参数（挂 unit_config.algorithm；经工厂注册表发现）。

    checkpoint        训练产物的相对逻辑名（training/checkpoint_store 分级
                      目录相对路径，如 "ETTh/cnn/C100_H10_seed42"——训练
                      入口结束时打印产物清单）。网络结构（规模/层数）**不进
                      本配置**——随 checkpoint 的 meta 身份走：构建期从
                      meta 重建编码器并逐项校验结构超参（决断 2026-11-30：
                      参数控网络规模的配置面在训练侧，推理配置只点名产物）
    checkpoints_root  checkpoint 分级存储根目录（执行存储资源，随身份牌走，
                      同 result_path 语义：相对路径按进程 CWD 解析——从
                      仓库根运行时与训练入口默认 <仓库根>/checkpoints 一致；
                      更换 root 不搬移已有产物）
    step_size         库窗口枚举步长（镜像 naive_raf 同名字段；训练候选
                      宇宙默认 step=1，检索库默认同口径）
    """
    checkpoint: str
    checkpoints_root: str = "checkpoints"
    step_size: int = 1


class CnnRafAlgorithm(RetrievalAlgorithmBase):
    """CNN 检索器：训练编码器低维嵌入库（GPU 驻留）+ cosine top-1 检索。"""

    # 打分阶段显存预算（字节）：约束单查询块的分数矩阵（q_chunk × N fp32）。
    # 系统资源参数（不影响实验结果，模块常量而非配置字段；镜像
    # naive_raf.SCORE_BUDGET_BYTES 的预算思路，槽位口径 = 每查询一行分数）。
    SCORE_BUDGET_BYTES = 4 << 30   # 4 GiB
    # 查询编码微批上限（系统资源参数）：CNN 前向激活随批线性增长，上限
    # 防止超大查询流一次编码爆显存；与打分预算取交集作为查询分块粒度。
    QUERY_EMBED_BATCH = 4096

    def __init__(self, config: CnnRafConfig, top_k: int, pipeline):
        self.config = config
        self.top_k = top_k          # 每查询检索条数（RetrievalConfig 通用参数，工厂注入）
        self._pipeline = pipeline   # Chronos 管线（设备口径借其落位；编码归本算法）
        # 设备：与 Chronos 管线同设备落位（manager 为每 worker 绑定单设备、
        # Chronos 落位其上——本算法零新设备参数，多卡拓扑天然适配）。
        self._device = getattr(getattr(pipeline, "tokenizer", None), "device", None) or torch.device("cuda")
        # checkpoint 恢复（构建期 fail-loud：产物缺失/族不符/结构漂移早于
        # 建库暴露）；算法实例即单元生命周期，权重随实例装载、不跨单元复用。
        self._encoder = self._load_encoder()
        self._prefix_length = None  # Cr：检索窗口上下文段（build_library 装载校验）

    # ------------------------------------------------------------------
    # 构建：工厂入口 + checkpoint 恢复
    # ------------------------------------------------------------------
    @classmethod
    def build(cls, retrieval_config, algorithm_config, pipeline):
        """工厂构建入口：top_k 取自 RetrievalConfig 通用参数；校验 fail-loud。

        论文口径 top_n=1：k>1 的确定性 top-k（平局行为可复现）留待解除
        该口径时设计——构建期直接拦截（镜像 naive_raf）。"""
        top_k = getattr(retrieval_config, "top_k", None)
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"cnn 需要 RetrievalConfig.top_k >= 1，实际 {top_k}")
        if top_k != 1:
            raise ValueError(
                f"cnn 仅支持 top_k=1（论文口径 top_n=1；top_n>1 为已知偏差，"
                f"确定性 top-k 实现留待解除该口径时设计），实际 {top_k}"
            )
        return cls(algorithm_config, top_k, pipeline)

    def _load_encoder(self):
        """从 checkpoint 恢复编码器（结构校验内建；权重 CPU 加载后落位设备）。

        校验三道：网络族 = cnn（meta 身份）→ 结构超参齐全 → 重建实例的
        hparams 与 meta 逐项全等（结构漂移即不可加载，fail-loud）。训练侧
        诊断信息（数据集/窗口几何/种子/best_epoch）随日志输出做溯源。"""
        loaded = load_checkpoint(self.config.checkpoints_root, self.config.checkpoint)
        meta = loaded["meta"]
        identity = (meta or {}).get("identity") or {}
        family = (identity.get("config") or {}).get("encoder")
        if family != "cnn":
            raise ValueError(
                f"checkpoint '{self.config.checkpoint}' 的网络族为 '{family}'，"
                f"cnn 算法只能加载 cnn 族训练产物（跨族权重不可加载）")
        hp = dict(identity.get("encoder_hparams") or {})
        missing = [k for k in ("embedding_dim", "channels", "kernel_size") if k not in hp]
        if missing:
            raise ValueError(
                f"checkpoint meta 缺少编码器结构超参字段: {missing}")
        encoder = build_encoder(
            embedding_dim=hp["embedding_dim"],
            channels=hp["channels"],
            kernel_size=hp["kernel_size"],
        )
        if encoder.hparams() != hp:
            raise ValueError(
                "checkpoint 编码器结构超参与当前重建实例不一致（结构漂移，"
                f"不可加载权重）:\n  meta: {hp}\n  当前: {encoder.hparams()}")
        encoder.load_state_dict(loaded["state_dict"])
        encoder = encoder.to(self._device).eval()
        id_cfg = identity.get("config") or {}
        id_data = id_cfg.get("data") or {}
        selection = meta.get("selection") or {}
        logger.info(
            f"cnn 编码器已恢复: '{self.config.checkpoint}' "
            f"(训练溯源: dataset={id_data.get('dataset_name')}, "
            f"C={id_data.get('context_length')}, H={id_data.get('prediction_length')}, "
            f"seed={id_cfg.get('train_seed')}, best_epoch={selection.get('best_epoch')}; "
            f"hparams={encoder.hparams()}; device={self._device})")
        return encoder

    # ------------------------------------------------------------------
    # 建库：枚举引用 → 全库前缀段预编码 → L2 归一化低维嵌入库（GPU 驻留）
    # ------------------------------------------------------------------
    @torch.no_grad()
    def build_library(self, train_seqs, context_length: int, prediction_length: int, lib_build_batch_size: int):
        """建库（单元内一次）：候选宇宙枚举（与训练池同枚举函数同几何）→
        全库前缀 Cr 段编码 → L2 归一化 → EmbeddedLibrary（refs 与嵌入
        一一对应）。

        入参 context_length / prediction_length 为检索域 Cr/Hr（管线自
        RetrievalConfig 注入）；lib_build_batch_size 为编码微批粒度（系统
        资源参数——CNN 前向逐行独立，批分组不影响数值，见模块头口径 a）。
        嵌入库形态：(N, d) fp32 归一化张量 GPU 驻留（d=64 时 ETTh C100 的
        15.6 万窗口 ≈ 40MB——低维驻留量级依据）。训练池长序列不驻留
        （命中还原按引用由共享层现切，本算法不经手窗口内容交付）。
        空训练库属配置/数据错误，fail-loud（不带病进测试流）。
        """
        self._prefix_length = context_length
        refs = enumerate_library_windows(
            train_seqs, context_length, prediction_length, self.config.step_size,
        )
        if not refs:
            raise ValueError("训练库为空：没有任何可枚举的候选窗口（检查数据集与 Cr/Hr 配置）")

        started = time.perf_counter()
        emb_rows = []
        batch = max(1, int(lib_build_batch_size))
        for i in range(0, len(refs), batch):
            chunk_refs = refs[i: i + batch]
            windows = np.stack([
                train_seqs[series_idx][start: start + context_length]
                for series_idx, start in chunk_refs
            ])
            emb = self._encoder.embed(
                torch.as_tensor(windows, dtype=torch.float32, device=self._device)
            )
            emb_rows.append(F.normalize(emb, dim=1))
        lib_emb = torch.cat(emb_rows, dim=0)        # (N, d) fp32 归一化，GPU 驻留
        elapsed = time.perf_counter() - started
        logger.info(
            f"cnn 库编码完成（低维驻留）: {len(refs)} 窗口 → "
            f"{tuple(lib_emb.shape)} fp32 归一化 GPU 驻留 "
            f"(编码微批 {batch}, 耗时 {elapsed:.1f}s)"
        )
        return EmbeddedLibrary(refs=refs, embeddings=lib_emb)

    # ------------------------------------------------------------------
    # 批检索：查询分块编码 → 与全库矩阵乘（cosine）→ numpy argmax top-1
    # ------------------------------------------------------------------
    @torch.no_grad()
    def resolve_hits(self, query_windows, library: EmbeddedLibrary) -> list:
        """全部查询的批检索（单元内一次）：查询分块编码（块粒度 = 编码微批
        上限与打分显存预算取交集）→ 与全库归一化嵌入矩阵乘得 cosine 分数 →
        块内 numpy argmax（首现 = 平局取更小引用序号）即全局 top-1。

        每查询对全库一次完整打分（查询分块、库不分块）——无跨块合并语义，
        分块只影响显存峰值（模块头口径 b/c）。返回与查询一一对齐的命中
        列表的列表（批接口协议：扁平返回会让消费方把元组解包成标量——
        naive_raf 已踩坑修复，此处直接按列表的列表交付）。
        """
        if library is None or len(library) == 0:
            raise RuntimeError("cnn 检索前必须先 prepare 建库（管线三段式契约）")
        if self._encoder is None:
            raise RuntimeError("cnn 编码器未装载（算法实例被跨单元复用或构建异常）")
        if not query_windows:
            return []

        # 当前实验口径：查询上下文长度（C）与检索窗口上下文段（Cr）等长
        # （与 naive_raf 对齐；CNN 全局池化本可支持不等长，适配机制 TODO）。
        for qw in query_windows:
            if len(qw) != self._prefix_length:
                raise RuntimeError(
                    f"cnn 要求 Cr == C（当前实验口径），实际 "
                    f"Cr={self._prefix_length}, 查询上下文长度 C={len(qw)}；"
                    f"不等长适配机制见 TODO"
                )

        refs = library.refs
        n = len(refs)
        lib_emb = library.embeddings            # (N, d) fp32 归一化，GPU 驻留
        q = len(query_windows)
        # 查询分块粒度：打分预算（q_chunk×N fp32 ≤ 预算）∩ 编码微批上限
        q_chunk = max(1, min(q, self.QUERY_EMBED_BATCH,
                             self.SCORE_BUDGET_BYTES // (n * 4)))

        best_idx = np.full(q, -1, dtype=np.int64)
        started = time.perf_counter()
        for q0 in range(0, q, q_chunk):
            chunk = query_windows[q0: q0 + q_chunk]
            qw_t = torch.as_tensor(
                np.stack(chunk), dtype=torch.float32, device=self._device
            )
            q_emb = F.normalize(self._encoder.embed(qw_t), dim=1)   # (B, d)
            scores = q_emb @ lib_emb.T                              # (B, N) cosine
            # GPU→CPU 边界：fp32 numpy argmax（首现 = 平局取更小引用序号；
            # 不依赖 torch.topk/argmax——其平局行为无保证，镜像 naive_raf 口径）
            s_np = scores.detach().float().cpu().numpy()
            best_idx[q0: q0 + s_np.shape[0]] = s_np.argmax(axis=1)
        elapsed = time.perf_counter() - started
        logger.info(
            f"cnn 批检索完成: Q={q} 查询 × 库 {n} 窗口 "
            f"(库嵌入 {tuple(lib_emb.shape)} GPU 驻留, 查询分块 {q_chunk}, "
            f"耗时 {elapsed:.1f}s, cosine top-1)"
        )

        # k=1 快路径：每查询包一层命中列表（批接口协议，同 naive_raf）
        return [[refs[i]] for i in best_idx.tolist()]
