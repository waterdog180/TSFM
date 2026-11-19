"""window_encoder.py — 最小 NN 检索算法：可训练的窗口编码器。

定位：新训练框架的第一个 NN 消费方，验证全生命周期链路
（训练 → manifest 注册 → 提交时解析冻结 → 执行期加载 → 结果溯源）。

算法语义（与 naive_raf 同构，仅"相似度"换成可学习的）：
1. 编码器把长度 C 的窗口映射为 embed_dim 维归一化向量；
2. DB = 训练集滑窗（起点 i 满足 i + C + H <= 序列长，步长 step_size），
   与 naive 的建库口径完全一致；
3. 查询上下文与 DB 窗口都过同一编码器，余弦距离取 top_n；
4. 命中段 (C+H) 走共享的 assemble_augmented_context（归一化/对齐/拼接
   与 naive 逐字同口径）——检索可学，拼接协议不可学。

身份（weight_identity）与运行时字段的二分：
- 身份：algo / input_dim / embed_dim / depth / kernel_size / input_len(=data_config.max_history)。
  其中 input_len 是跨包身份依赖的示范：编码器输入长度长在权重里，
  改 max_history = 换权重，但该字段来自 data_config 而非本 Config；
- 运行时：top_n / step_size / batch_size / embed_batch_size —— 扫参自由。

NaN 约定：编码前 nan_to_num(0)。含 NaN 的查询通常是短序列左填充，
0 填充 + 因果卷积 + 全局均值池化可容忍；DB 窗口选段时已尽量避开 NaN
（窗口必须完整落在序列内，天然不含左填充 NaN）。
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from RAG_TSFM.config_util import SYS_DEVICE
from RAG_TSFM.config_util.primitives import _check
from .base import RetrievalAlgorithm, register_retrieval
from .naive_raf import assemble_augmented_context


# ---------------------------------------------------------------------------
# Config（身份字段 + 运行时字段，二分见模块 docstring）
# ---------------------------------------------------------------------------
@dataclass
class WindowEncoderConfig:
    """窗口编码器检索算法参数。"""
    # ---- 身份字段（改任何一个 = 需要另一份已训练权重） ----
    input_dim: int = 1        # 单变量时序，固定 1
    embed_dim: int = 64       # 嵌入维度
    depth: int = 2            # 因果卷积块数
    kernel_size: int = 3      # 卷积核宽
    # ---- 运行时字段（扫参自由，不参与权重身份） ----
    top_n: int = 1
    step_size: int = 1
    batch_size: int = 10        # DB 扫描的外层序列块大小（与 naive 同名同义）
    embed_batch_size: int = 2048  # 编码器前向的窗口微批大小
    name: str = "window_encoder"

    def __post_init__(self) -> None:
        if self.name != "window_encoder":
            raise ValueError(
                f"WindowEncoderConfig.name 必须为 'window_encoder'，实际为 {self.name!r}"
            )
        for field_name in (
            "input_dim", "embed_dim", "depth", "kernel_size",
            "top_n", "step_size", "batch_size", "embed_batch_size",
        ):
            _check(f"window_encoder.{field_name}", getattr(self, field_name), int)
        for field_name in ("input_dim", "embed_dim", "depth", "kernel_size",
                           "top_n", "step_size", "batch_size", "embed_batch_size"):
            if getattr(self, field_name) < 1:
                raise ValueError(
                    f"window_encoder.{field_name} 必须 >= 1，实际为 {getattr(self, field_name)}"
                )


# ---------------------------------------------------------------------------
# 模型（架构归检索侧定义，训练侧只 import，保证加载/训练构网同源）
# ---------------------------------------------------------------------------
class CausalConvEncoder(nn.Module):
    """因果卷积 + 全局均值池化 + 线性投影，输出 L2 归一化嵌入。

    输入 (B, L)（内部 unsqueeze 成 (B, 1, L)）→ 输出 (B, embed_dim)。
    因果性：卷积只看左文，池化前每个位置都只依赖历史——
    与时序预测的因果口径一致，也保证 padding 语义无未来泄漏。
    """

    def __init__(self, input_dim: int, embed_dim: int, depth: int, kernel_size: int, dropout: float = 0.1):
        super().__init__()
        hidden = max(embed_dim, 32)
        self.input_proj = nn.Conv1d(input_dim, hidden, kernel_size=1)
        self.blocks = nn.ModuleList()
        for k in range(depth):
            self.blocks.append(
                nn.Sequential(
                    nn.Conv1d(hidden, hidden, kernel_size=kernel_size),
                    nn.Dropout(dropout),
                    nn.ReLU(),
                )
            )
        self.out_proj = nn.Linear(hidden, embed_dim)
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B, L) -> (B, 1, L)
        x = torch.nan_to_num(x, nan=0.0)
        h = self.input_proj(x)
        for block in self.blocks:
            pad = self.kernel_size - 1
            h_padded = F.pad(h, (pad, 0))  # 左填充 → 因果
            h = h + block(h_padded)        # 残差连接，稳定深度训练
        pooled = h.mean(dim=2)             # (B, hidden)
        z = self.out_proj(pooled)
        return F.normalize(z, p=2, dim=1)  # 余弦空间


def build_window_encoder(config: WindowEncoderConfig, dropout: float = 0.1) -> CausalConvEncoder:
    """由 Config 构网（训练侧与加载侧共用，保证身份→形状一致）。"""
    return CausalConvEncoder(
        input_dim=config.input_dim,
        embed_dim=config.embed_dim,
        depth=config.depth,
        kernel_size=config.kernel_size,
        dropout=dropout,
    )


# ---------------------------------------------------------------------------
# future-label 标签协议的标准化辅助（T7；与训练/评估两侧口径同源）
# ---------------------------------------------------------------------------
def _zscore_unit_rows(x: torch.Tensor) -> torch.Tensor:
    """行标准化：各自 z-score（nan-aware）→ 单位 L2 范数。

    z-score 后每行均值 0 / 方差 1（||u||² = H），于是两个标准化 future
    的 MSE = 2(1 - cos)——距离矩阵可用矩阵乘完成，且与逐元素 MSE 严格
    相等。常数行（std=0）标准化后为 0 向量，范数按 1 处理（距离退化为
    常数 2，不引入 NaN）；NaN 位置统计量用有限值掩码手算、标准化后补 0。
    仅用老版本 torch 可用的基础 API（isfinite / where / sqrt / norm）——
    不依赖 torch.nanstd（1.11+）/ torch.linalg.vector_norm（1.10+），
    与 pipeline.retrieval_metrics 的同名口径逐字一致。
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
# 算法类（注册框架入口）
# ---------------------------------------------------------------------------
@register_retrieval("window_encoder")
class WindowEncoderAlgorithm(RetrievalAlgorithm):
    """NN 检索算法：needs_weights=True，走全生命周期协议。"""

    config_class = WindowEncoderConfig
    needs_weights = True
    supports_augment = True  # 增强上下文与 naive 同口径（assemble 共享，2C+H）

    def __init__(self, config):
        super().__init__(config)
        self._model: CausalConvEncoder | None = None

    # ---- 检索器训练协议（D6：目标归算法模块，从共享 trainer 原样迁入） ----

    @classmethod
    def build_training_model(cls, config, dropout: float) -> CausalConvEncoder:
        """训练构网与加载侧同源（build_window_encoder），保证身份→形状一致。"""
        return build_window_encoder(config, dropout=dropout)

    @classmethod
    def build_objective_context(cls, keys, futures, train_config, window_meta, device: str):
        """future-label 目标的伴生数据（T7）；objective=simcse 时返回 None。

        预计算一次全库"标准化 future"矩阵（z-score → 单位范数，训练期
        标签协议），连同全库 keys / series / start 驻留训练设备：
        - dist = 2 - 2·cos 与逐元素标准化 MSE 严格相等（z-score 行的
          范数恒为 √H），(B, N) 距离一次矩阵乘完成；
        - keys 全库副本供正样本候选的二次编码（z_k = model(候选 key)）。
        内存：N×(C+H) fp32，N=2 万时约 6 MiB——可忽略。
        """
        if train_config.objective != "future_mse":
            return None
        keys_t = torch.as_tensor(np.asarray(keys), dtype=torch.float32, device=device)
        futures_t = torch.as_tensor(np.asarray(futures), dtype=torch.float32, device=device)
        series_t = torch.as_tensor(np.asarray(window_meta)[:, 0], dtype=torch.long, device=device)
        start_t = torch.as_tensor(np.asarray(window_meta)[:, 1], dtype=torch.long, device=device)
        return {
            "keys": keys_t,                      # (N, C)
            "futures": _zscore_unit_rows(futures_t),  # (N, H) 标准化
            "series": series_t,                  # (N,)
            "start": start_t,                    # (N,)
        }

    @classmethod
    def training_objective(cls, model, batch, train_config, objective_ctx=None) -> torch.Tensor:
        """训练目标：由 train_config.objective 分发（T7）。

        ① simcse（默认，run-1 语义）：
        同一窗口两次过带 dropout 的编码器 → 两个视图；批内其余窗口为
        负样本；余弦相似度 / 温度 → 交叉熵对角标签。效果 = 相似窗口在
        嵌入空间靠近 → 学到"历史形状相似"（研究问题 3 的对照组）。
        注意：两个视图分别前向（不在 batch 维拼接），因为归一化在
        模型 forward 内完成，拼接会改变批统计口径。

        ② future_mse（T7，研究思路 §4.2 标签协议）：
        正样本 = 与查询 future 标准化 MSE 最近的库窗口（排除自身与
        同序列近邻，见下）；logits[i,j] = 查询 i 的嵌入 × 查询 j 的
        正样本候选的嵌入 / 温度，对角线为正样本 → 交叉熵。批内其余
        查询的正样本候选充当负样本（监督对比学习标准批内负样本形式）。
        学到的是"未来变化规律相似"——修正训练目标错位。
        已知噪声（接受并记录）：两个查询可能挖到同一正样本候选，
        logits 上互为"假负样本"——批内随机采样下概率低，且不引入
        系统偏差；显式处理需按候选去重，本期不做。

        防泄漏（§8）：y 只用于打标签——编码器输入恒为 batch["keys"]，
        futures/window_index 不进任何前向。
        """
        if train_config.objective == "future_mse":
            return cls._future_mse_objective(model, batch, train_config, objective_ctx)

        # ---- ① SimCSE（batch["keys"]，旧语义） ----
        keys = batch["keys"] if isinstance(batch, dict) else batch
        z1 = model(keys)
        z2 = model(keys)
        logits = (F.normalize(z1, dim=-1) @ F.normalize(z2, dim=-1).T) / train_config.temperature
        labels = torch.arange(logits.size(0), device=logits.device)
        return F.cross_entropy(logits, labels)

    @classmethod
    def _future_mse_objective(cls, model, batch, train_config, objective_ctx) -> torch.Tensor:
        """② future-label InfoNCE（T7 核心增量）。"""
        if objective_ctx is None:
            raise ValueError(
                "objective=future_mse 但 objective_ctx 为 None——"
                "trainer 应先调 build_objective_context（本算法已实现，"
                "检查 training_objective 的调用链是否绕过了共享 trainer）"
            )
        keys = batch["keys"]                      # (B, C) 编码器输入
        y = batch["futures"]                      # (B, H) 仅打标签
        widx = batch["window_index"]              # (B,) 全库下标，自排斥用

        n = objective_ctx["keys"].shape[0]
        if n < 2:
            raise ValueError(f"窗口宇宙不足（{n} < 2）：future-label 目标需要候选")
        # 距离矩阵 (B, N)：z-score 后 MSE = 2(1-cos)，与逐元素口径严格相等
        dist = 2.0 - 2.0 * (_zscore_unit_rows(y) @ objective_ctx["futures"].T)

        # 无效候选屏蔽（§8 标签卫生）：
        # - 自身：候选 == 查询窗口（"找自己"是泄漏式捷径，必须排除）；
        # - 同序列近邻：|start_i - start_j| < gap 且同序列——future 高度
        #   重叠的"自己旁边"窗口（gap = H 即 future 不重叠的最小间隔）。
        gap = train_config.resolved_label_min_gap(y.shape[1])
        series_ctx = objective_ctx["series"]      # (N,)
        start_ctx = objective_ctx["start"]        # (N,)
        same_series = series_ctx[None, :] == series_ctx[widx][:, None]   # (B, N)
        close_start = torch.abs(start_ctx[None, :] - start_ctx[widx][:, None]) < max(gap, 1)
        invalid = same_series & close_start
        # 自身无条件排除（与 gap 无关——"找自己"是泄漏捷径，不是可调参数）
        invalid.scatter_(1, widx.view(-1, 1), True)
        if bool(invalid.all()):
            raise ValueError(
                "future-label 正样本挖掘：全部候选被自排斥/近邻排除屏蔽"
                "（窗口宇宙太小或 gap 过大？）"
            )
        dist = dist.masked_fill(invalid, float("inf"))

        pos = dist.argmin(dim=1)                  # (B,) 每查询的正样本候选下标

        # 双塔打分：查询嵌入 × 正样本候选的 key 嵌入（候选 key 需过编码器）
        z_q = model(keys)                         # (B, D)
        z_c = model(objective_ctx["keys"][pos])   # (B, D)
        logits = (F.normalize(z_q, dim=-1) @ F.normalize(z_c, dim=-1).T) / train_config.temperature
        labels = torch.arange(logits.size(0), device=logits.device)
        return F.cross_entropy(logits, labels)

    def weight_identity(self, data_config) -> dict:
        # input_len 来自 data_config.max_history：编码器输入长度长在权重里
        # （跨包身份依赖；改 max_history = 身份变化 = 必须换权重）。
        return {
            "algo": "window_encoder",
            "input_dim": self.config.input_dim,
            "embed_dim": self.config.embed_dim,
            "depth": self.config.depth,
            "kernel_size": self.config.kernel_size,
            "input_len": data_config.max_history,
        }

    def load_weights(self, resolution) -> None:
        """resolution 为冻结解析的 summary dict（run_id / artifact_path / ...）。

        幂等：重复调用（同一实验单元内）只加载一次。
        """
        if self._model is not None:
            return
        from safetensors.torch import load_file  # 局部 import：仅 NN 算法需要

        artifact_path = str(resolution["artifact_path"])
        model = build_window_encoder(self.config, dropout=0.0)  # 推理期关闭 dropout
        state = load_file(artifact_path)  # safetensors：加载天然只读，无 pickle 风险
        model.load_state_dict(state)
        model.to(SYS_DEVICE)
        model.eval()
        self._model = model

    # ---- 检索 ----
    def _embed(self, batch: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self._model(batch.to(SYS_DEVICE))

    def _retrieve_match_indices(self, train_df, context_tensor_matrix, test_length, prediction_length, top_n=None):
        """检索核心（T5 拆分）：建库 + 余弦最近邻，返回命中 (series_idx, start)。

        与 naive 的 find_best_match_indices 同构（flat 列表、查询主序、
        每查询 top_n 条距离升序）；top_n 参数化后同一核心服务
        augment（top_n=config.top_n）与检索质量评估（k>top_n）。
        """
        top_n = top_n or self.config.top_n
        step_size = self.config.step_size

        # ① 查询嵌入 (B_q, D)
        query_tensor = torch.stack(
            [torch.as_tensor(c, dtype=torch.float32) for c in context_tensor_matrix]
        )
        query_emb = self._embed(query_tensor)  # 已 L2 归一化

        all_errors = []
        all_indices = []
        idx = 0
        # ② DB 滑窗（建库口径与 naive 完全一致：i + C + H <= 序列长）
        for start_idx in tqdm(range(0, len(train_df), self.config.batch_size),
                              total=int(len(train_df) / self.config.batch_size)):
            end_idx = min(start_idx + self.config.batch_size, len(train_df))
            segment_list = []
            indices_list = []
            for series in train_df[start_idx:end_idx]:
                series_values = series["target"]
                series_length = len(series_values)
                for i in range(0, series_length - test_length - prediction_length + 1, step_size):
                    segment_list.append(
                        torch.tensor(series_values[i:i + test_length].astype(float), dtype=torch.float32)
                    )
                    indices_list.append((idx, i))
                idx += 1
            if not segment_list:
                continue

            # ③ 窗口微批编码 + 余弦距离（余弦距离 = 1 - 相似度，嵌入已归一化）
            for wstart in range(0, len(segment_list), self.config.embed_batch_size):
                wend = min(wstart + self.config.embed_batch_size, len(segment_list))
                chunk = torch.stack(segment_list[wstart:wend])
                db_emb = self._embed(chunk)                     # (N, D)，L2 归一化
                sim = query_emb @ db_emb.T                      # (B_q, N)
                all_errors.append((1.0 - sim).cpu())
            all_indices.extend(indices_list)

        if not all_errors:
            return []

        # ④ 逐查询 topk 距离最小 → 反查 (序列号, 起点)
        all_errors = torch.cat(all_errors, dim=1)
        match_indices = []
        for target_errors in all_errors:
            _top_n_errors, top_n_indices = torch.topk(
                target_errors, top_n, largest=False
            )
            for i in range(top_n):
                min_error_idx = top_n_indices[i].item()
                series_idx, index = all_indices[min_error_idx]
                match_indices.append((series_idx, index))
        return match_indices

    def _retrieve_segments(self, train_df, context_tensor_matrix, test_length, prediction_length):
        """检索核心 + 切 (C+H) 命中段（augment 的旧语义，数值行为不变）。"""
        match_indices = self._retrieve_match_indices(
            train_df, context_tensor_matrix, test_length, prediction_length
        )
        future_and_last_segment = test_length + prediction_length
        best_match_segments = []
        for series_idx, index in match_indices:
            matching_series = train_df[series_idx]["target"]
            best_match_segments.append(
                matching_series[index:(index + future_and_last_segment)]
            )
        return best_match_segments

    def retrieve_match_indices(
        self, train_df, pipeline, context_tensor_matrix, prediction_length: int, k: int | None = None
    ):
        """T5 检索质量评估协议：返回每查询 top-k 命中的 (series_idx, start)。"""
        if self._model is None:
            raise RuntimeError(
                "window_encoder 权重未加载：load_weights 必须先于检索质量评估被调用"
            )
        test_length = len(context_tensor_matrix[0])
        return self._retrieve_match_indices(
            train_df, context_tensor_matrix, test_length, prediction_length, top_n=k
        )

    def augment(self, train_df, pipeline, context_tensor_matrix, prediction_length: int):
        if self._model is None:
            raise RuntimeError(
                "window_encoder 权重未加载：load_weights 必须先于 augment 被调用"
                "（正常路径由 ExperimentManager 在提交时解析冻结，run_unit 执行期加载）"
            )
        test_length = len(context_tensor_matrix[0])
        best_match_segments = self._retrieve_segments(
            train_df, context_tensor_matrix, test_length, prediction_length
        )
        # 拼接协议与 naive 逐字同口径（归一化/对齐/2C+H）
        return assemble_augmented_context(
            best_match_segments, context_tensor_matrix, self.config.top_n
        )
