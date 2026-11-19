"""
naive_raf.py
============
Naive Retrieval-Augmented Forecasting（Naive RAF）算法实现。
对应论文 §4（retrieval database & similarity search + instance normalization & query formation）。

核心流程：
1. embed 查询上下文
2. 对训练库中每条序列按 step 滑窗 embed（库嵌入缓存：算一次、驻留 CPU、按需上 GPU）
3. 逐 token L2 距离求和 → topk 取距离最小的 top_n 条
4. 检索段与查询各自做实例归一化 → 连续性对齐 → 拼接为 2C+H 长度的增强输入

全程不更新权重，即"即插即用"的检索增强推理。

重构说明（决策①A + 注册框架）：
- NaiveRAFConfig 从 config_loader 移入本模块（Config 随算法走），
  字段与校验逻辑逐字保留；config_loader 经 retrieval 注册表动态发现；
- 新增 NaiveRafAlgorithm 类（needs_weights=False），
  augment() 委托给本模块的 augment_time_series，数值行为不变；
- 拼接/归一化/对齐段抽为 assemble_augmented_context，
  供后续 NN 检索算法（window_encoder 等）复用同一口径。

库嵌入缓存（性能优化，2026-11：只改性能不改数值）：
- 旧实现"每批查询重嵌全库"：N_q 个查询批 × 全库滑窗编码 ≈ N_q 倍重复
  前向（monash_weather base_raf 实测 8h+），且 (B_q, W, T, D) 广播
  中间张量在 bf16、embed_batch_size=2048 下单笔 ≈ 14.3 GiB；
- 现实现：库嵌入只算一次（首个 augment 调用时构建），结果驻留 CPU
  内存（尽量 pin_memory，支持异步 H2D），检索时按 embed_batch_size
  块流式上 GPU 复用；查询侧按 _QUERY_CHUNK_SIZE 分片广播，中间张量
  缩小为原来的 1/8；
- 数值口径逐位不变：嵌入值同模型同窗口同精度（缓存往返 CPU/GPU 与
  pin 均为位级无损拷贝）；查询维分片不改变任何单条查询的计算路径，
  距离、topk、命中段、增强样本、arrow 产物与旧实现逐位一致——
  data_dir 复用校验（retrieval.config snapshot）不受影响；
- 缓存挂在算法实例上：单元内全部查询批复用（微调制备 211 批 /
  评估侧逐测试批），跨单元由实例重建天然隔离（run_unit 与
  data_prep 每单元各建一个算法实例）；augment 入参（库 / pipeline /
  几何）身份变化时自动重建，不将错就错。
"""

import logging
from dataclasses import dataclass

import numpy as np
import torch
from tqdm import tqdm

from RAG_TSFM.config_util import SYS_DEVICE
from RAG_TSFM.config_util.primitives import _check
from .base import RetrievalAlgorithm, register_retrieval
from .transforms import normalize

logger = logging.getLogger(__name__)

# 查询分片大小（性能参数，刻意不进 NaiveRAFConfig）：
# 广播中间张量形状 (query_chunk, W, T, D)——旧实现一次广播全部 B_q 条查询，
# bf16 下 (64, 2048, 76, 768) ≈ 14.3 GiB；按 8 分片后 ≈ 1.8 GiB。
# 只沿查询维切片：每条查询的计算路径与旧实现逐位一致，距离值不变。
# 不放 Config 的原因：NaiveRAFConfig 参与实验全等匹配与 data_dir 复用
# 校验（retrieval_config_snapshot 全字段进 meta），新增字段会让旧已制备
# 数据的 meta 校验漂移、被判"数据与 Spec 漂移"。
_QUERY_CHUNK_SIZE = 8


# ---------------------------------------------------------------------------
# Config（随算法走，字段与校验逻辑与旧版 config_loader 逐字一致）
# ---------------------------------------------------------------------------
@dataclass
class NaiveRAFConfig:
    """Naive RAF 检索增强参数。

    对应论文 §4（retrieval database & similarity search）。
    top_n: 每个查询上下文检索的最近邻数量。
           默认 1 时与论文口径一致；
           top_n>1 时当前实现中是逐点求平均（已知偏差，
           论文 D.3 要求拼接或加权聚合，待后续修正）。
    step_size: 检索库滑窗步长。
    batch_size: 检索库扫描时每批处理的序列数（外层序列块大小）。
    embed_batch_size: 每次编码器前向喂入的窗口数（内层窗口微批大小）。
           与 batch_size 解耦：前者控制显存峰值，后者控制序列扫描粒度。
           普通算法参数，参与实验全等匹配；不做 OOM 自适应。
    """
    top_n: int = 1
    step_size: int = 1
    batch_size: int = 10
    embed_batch_size: int = 512
    name: str = "naive_raf"  # 固定为 "naive_raf"，与字典键一致（子段可不写，写错则报错）

    def __post_init__(self) -> None:
        if self.name != "naive_raf":
            raise ValueError(
                f"NaiveRAFConfig.name 必须为 'naive_raf'，实际为 {self.name!r}"
            )
        _check("naive_raf.top_n", self.top_n, int)
        if self.top_n < 1:
            raise ValueError(f"naive_raf.top_n 必须 >= 1，实际为 {self.top_n}")
        _check("naive_raf.step_size", self.step_size, int)
        if self.step_size < 1:
            raise ValueError(f"naive_raf.step_size 必须 >= 1，实际为 {self.step_size}")
        _check("naive_raf.batch_size", self.batch_size, int)
        if self.batch_size < 1:
            raise ValueError(f"naive_raf.batch_size 必须 >= 1，实际为 {self.batch_size}")
        _check("naive_raf.embed_batch_size", self.embed_batch_size, int)
        if self.embed_batch_size < 1:
            raise ValueError(f"naive_raf.embed_batch_size 必须 >= 1，实际为 {self.embed_batch_size}")


# ---------------------------------------------------------------------------
# 库嵌入缓存：全库滑窗嵌入"算一次"，驻留 CPU，检索时流式上 GPU
# ---------------------------------------------------------------------------
@dataclass
class _LibraryEmbedCache:
    """全库滑窗嵌入缓存（CPU 驻留，算一次复用到底）。

    embeddings: (N_win, T, D)——T 含 tokenizer 的 EOS token，与
    pipeline.embed 输出形状一致；dtype 跟随 pipeline（bf16 时为 bf16）。
    indices: [(series_idx, window_start), ...]——与 embeddings 第 0 维
    一一对应；topk 命中后据此回 train_df 切 (C+H) 检索段，替代旧实现
    每批重建 segment_list 的重复劳动。
    key: 身份键（库对象 / pipeline 对象 / 几何）——不匹配即重建。
    pinned: embeddings 是否成功 pin_memory（失败自动降级分页内存：
    H2D 上传从异步退化为同步，速度受影响，数值不受影响）。
    """
    embeddings: torch.Tensor
    indices: list
    key: tuple
    pinned: bool = False


def _library_cache_key(train_df, pipeline, test_length, prediction_length, step_size):
    """缓存身份键：库内容句柄 + 编码模型 + 检索几何。

    id(train_df) / id(pipeline) 取对象身份——库与 pipeline 由调用方
    （run_unit / data_prep）在单元生命周期内持续持有，同一实例的连续
    augment 调用传入的是同一批对象；换了对象 = 换库 / 换模型，缓存必须
    重建。len/几何字段是轻量兜底，防同地址复用等极端情况。若真需要跨
    进程 / 跨会话复用，应升级为磁盘缓存 + 内容指纹（本期未做）。
    """
    return (
        id(train_df), len(train_df),
        id(pipeline),
        test_length, prediction_length, step_size,
    )

@torch.no_grad()
def build_library_embed_cache(
    train_df, pipeline, test_length, prediction_length,
    *, step_size, batch_size, embed_batch_size,
) -> _LibraryEmbedCache:
    """全库滑窗嵌入，算一次，落 CPU（尽量 pinned）。

    编码路径与旧实现完全一致（同样的滑窗口径、同样的 embed_batch_size
    微批、同样的 pipeline.embed 调用、同样的 dtype），只是结果驻留 CPU
    复用而不是用完即弃——嵌入值与旧实现逐位相同。
    """
    device = SYS_DEVICE

    # 窗口总数预点（滑窗口径与检索时逐字一致），用于一次性预分配 CPU
    # 缓存，避免分块 cat 的双倍内存峰值（RAM 宽松也不浪费）。
    n_windows = 0
    for series in train_df:
        series_length = len(series["target"])
        n_windows += len(range(0, series_length - test_length - prediction_length + 1, step_size))

    embeddings = None  # 首块 embed 后确定 (T, D) 再分配
    indices = []
    cursor = 0
    idx = 0
    for start_idx in tqdm(
        range(0, len(train_df), batch_size),
        total=int(len(train_df) / batch_size),
        desc="naive_raf 库嵌入缓存构建(一次性)",
    ):
        end_idx = min(start_idx + batch_size, len(train_df))
        current_series_batch = train_df[start_idx:end_idx].copy()
        segment_list = []
        indices_list = []
        for series in current_series_batch:
            series_values = series["target"].copy()
            series_length = len(series_values)
            for i in range(0, series_length - test_length - prediction_length + 1, step_size):
                segment_values = series_values[i:i + test_length].copy()
                segment_values = segment_values.astype(float)
                segment_list.append(torch.tensor(segment_values))  # 留在 CPU，微批时再上 GPU
                indices_list.append((idx, i))
            idx += 1
        if not segment_list:
            continue

        # 内层窗口微批：每片 embed_batch_size 个窗口上 GPU 编码，结果
        # 立刻落 CPU 缓存（copy_ 跨设备直拷，省一次中转）。
        for wstart in range(0, len(segment_list), embed_batch_size):
            wend = min(wstart + embed_batch_size, len(segment_list))
            chunk_tensor = torch.stack(segment_list[wstart:wend]).to(device)
            chunk_emb, _ = pipeline.embed(chunk_tensor)
            del chunk_tensor
            n_chunk = chunk_emb.shape[0]
            if embeddings is None:
                embeddings = torch.empty(
                    (n_windows, *chunk_emb.shape[1:]), dtype=chunk_emb.dtype
                )
            embeddings[cursor:cursor + n_chunk].copy_(chunk_emb)
            cursor += n_chunk
            del chunk_emb
        indices.extend(indices_list)
        del segment_list

    if embeddings is None:
        embeddings = torch.empty((0, 0, 0))
    if cursor != embeddings.shape[0]:
        # 预点数与实写数不一致（滑窗口径被并发修改等）——fail-loud：
        # 静默截断的缓存会让 topk 命中错段，数据全错。
        raise RuntimeError(
            f"库嵌入缓存长度不一致: 预分配 {embeddings.shape[0]} vs 实写 {cursor}"
        )

    pinned = False
    try:
        embeddings = embeddings.pin_memory()
        pinned = True
    except RuntimeError as e:
        # 常见原因：ulimit -l（memlock 锁定内存上限）低于缓存体积。
        # 降级为分页内存——上传退化为同步拷贝，仅影响速度不影响数值。
        logger.warning(
            f"pin_memory 失败（{e}；可检查 `ulimit -l`）——库嵌入缓存降级为"
            f"分页内存，H2D 上传退化为同步拷贝，数值不受影响"
        )
    size_gib = embeddings.numel() * embeddings.element_size() / (1024 ** 3)
    logger.info(
        f"库嵌入缓存就绪: shape={tuple(embeddings.shape)} dtype={embeddings.dtype}"
        f"（{size_gib:.2f} GiB CPU 内存，{'pinned' if pinned else 'pageable'}；"
        f"后续 {len(indices)} 个窗口的查询直接复用，不再重嵌全库）"
    )
    return _LibraryEmbedCache(
        embeddings=embeddings,
        indices=indices,
        key=_library_cache_key(train_df, pipeline, test_length, prediction_length, step_size),
        pinned=pinned,
    )


# ---------------------------------------------------------------------------
# 检索核心
# ---------------------------------------------------------------------------
# ===== 为每个查询上下文从检索库中找 top_n 个最近邻窗口 =====
# 对应论文 §4（retrieval database & similarity search）。
# 流程：① embed 查询上下文 → ② 库嵌入（优先 CPU 缓存；无缓存现场构建，
#       保持外部直调本函数的旧语义）→ ③ 逐 token L2 距离求和
#       （查询分片 × 库分块流式）→ ④ topk。
# 返回 best_match_segments：[(C+H) 长的命中检索段数组, ...]，按查询顺序、
# 每查询 top_n 条（距离升序）——augment_time_series 里按 cnt 连续切
# top_n 条即对应每个查询。
# ⚠ 仍是"全窗口扫描"，论文称近似最近邻；库嵌入经缓存只算一次
# （旧实现为每批查询重算全库，N_q 倍重复）。
@torch.no_grad()
def find_best_match_indices(
    train_df, context_tensor_matrix, test_length, prediction_length, pipeline, top_n,
    step_size, batch_size, embed_batch_size,
    embed_cache: _LibraryEmbedCache | None = None,
    query_chunk_size: int = _QUERY_CHUNK_SIZE,
):
    """检索核心（T5 拆分）：距离计算 + topk，返回命中索引而非检索段。

    返回 flat 列表 [(series_idx, distance, window_start)]，查询主序、
    每查询 top_n 条距离升序——与旧 find_best_matches_full_series_batch
    的计算路径逐字相同，只是把"切 (C+H) 检索段"挪到包装函数里。
    检索质量评估（pipeline.retrieval_metrics）经
    NaiveRafAlgorithm.retrieve_match_indices 复用本核心。
    """
    device = SYS_DEVICE

    # Prepare context embeddings.
    context_batch_tensor = torch.stack(context_tensor_matrix).to(device)
    target_embeddings, _ = pipeline.embed(context_batch_tensor)
    del context_batch_tensor
    torch.cuda.empty_cache()
    target_embeddings = target_embeddings.unsqueeze(1)  # (B_q, 1, T, D)

    # 库嵌入：缓存命中直接复用（CPU 驻留）；无缓存现场构建（老路径，
    # 逐调用重嵌全库——保持模块级函数直调者的旧语义不变）。
    if embed_cache is not None:
        lib_embeddings = embed_cache.embeddings
        all_indices = embed_cache.indices
        lib_pinned = embed_cache.pinned
    else:
        cache = build_library_embed_cache(
            train_df, pipeline, test_length, prediction_length,
            step_size=step_size, batch_size=batch_size, embed_batch_size=embed_batch_size,
        )
        lib_embeddings, all_indices, lib_pinned = cache.embeddings, cache.indices, cache.pinned

    n_windows = lib_embeddings.shape[0]
    if n_windows == 0:
        return []

    all_errors = []
    # 内层窗口微批：每片 embed_batch_size 个库窗口嵌入从 CPU 缓存上 GPU
    # （pinned 时 non_blocking 异步上传），与查询嵌入广播算 L2 距离，
    # 算完即落 CPU——避免一次物化整库 (B_q, N_win, C+1, D) 的巨大中间张量。
    # 距离口径与原实现逐位一致：逐 token L2 后沿 token 维求和。
    # 查询维按 query_chunk_size 分片：广播中间张量从 (B_q, W, T, D) 缩为
    # (query_chunk, W, T, D)（bf16、W=2048、T=76、D=768 时 14.3 → 1.8 GiB），
    # 单条查询的计算路径不变 → 距离逐位一致。
    # 注：含 NaN 的库窗口，其 masked 位置编码器输出非零，会向距离注入噪声。
    for wstart in range(0, n_windows, embed_batch_size):
        wend = min(wstart + embed_batch_size, n_windows)
        #chunk_emb = lib_embeddings[wstart:wend].to(device, non_blocking=lib_pinned).unsqueeze(0)  # (1, W, T, D)
        chunk_cpu = lib_embeddings[wstart:wend]
        if lib_pinned:
            chunk_emb = chunk_cpu.to(device, non_blocking=True).unsqueeze(0)
        else:
            # 分页缓存 → 逐块临时 pin（每块 ~30MB，远低于 memlock 配额；整库
            # 一次性 pin 对百 GB 级缓存必然失败）→ 异步 H2D。pinned CPU 拷贝
            # 带宽比同步分页直传高一个量级；共享环境内存紧张时偶发失败自动
            # 回退同步直传——只影响速度，数值逐位不变。
            try:
                chunk_emb = chunk_cpu.pin_memory().to(
                    device, non_blocking=True
                ).unsqueeze(0)  # (1, W, T, D)
            except RuntimeError:
                chunk_emb = chunk_cpu.to(device).unsqueeze(0)  # (1, W, T, D)

        chunk_errors = []
        for qstart in range(0, target_embeddings.shape[0], query_chunk_size):
            qend = min(qstart + query_chunk_size, target_embeddings.shape[0])
            q_emb = target_embeddings[qstart:qend]  # (b, 1, T, D)
            error_matrix = torch.norm(q_emb - chunk_emb, dim=3, p=2)
            chunk_errors.append(error_matrix.sum(dim=2))
        # 与旧实现同序：本库块内全部查询的 (B_q, W) 距离落 CPU 累积
        all_errors.append(torch.cat(chunk_errors, dim=0).cpu())
        del chunk_emb, chunk_errors
        if (wstart // embed_batch_size) % 512 == 511:
            torch.cuda.empty_cache()
    # 一次性归还上传/计算缓冲（不逐块 empty_cache，避免分配器抖动拖慢）
    torch.cuda.empty_cache()

    # all_errors 拼接成 (B_q, N_db 总窗口数) 后逐查询 topk：largest=False 取距离最小。
    # torch.topk 中 NaN 会被当作"最大"排到末尾，因此含 NaN 的窗口天然不易被选中（B7 的兜底）。
    # best_matches 按查询顺序、距离升序排列——augment_time_series 里按 cnt 连续切 top_n 条即对应每个查询。
    all_errors = torch.cat(all_errors, dim=1)
    best_matches = []
    for target_idx, target_errors in enumerate(all_errors):
        top_n_errors, top_n_indices = torch.topk(target_errors, top_n, largest=False)
        for i in range(top_n):
            min_error_idx = top_n_indices[i].item()
            min_error = top_n_errors[i].item()
            series_idx, index = all_indices[min_error_idx]
            best_matches.append((series_idx, min_error, index))
    del target_embeddings
    return best_matches


def find_best_matches_full_series_batch(
    train_df, context_tensor_matrix, test_length, prediction_length, pipeline, top_n,
    step_size, batch_size, embed_batch_size,
    embed_cache: _LibraryEmbedCache | None = None,
    query_chunk_size: int = _QUERY_CHUNK_SIZE,
):
    """旧公共名（直调者的旧语义原样保留）：检索核心 + 切 (C+H) 检索段。

    T5 拆分：本函数 = find_best_match_indices + 段切片；计算路径逐字
    保留，数值行为与重构前逐位一致（模块级直调者零改动）。
    """
    best_matches = find_best_match_indices(
        train_df, context_tensor_matrix, test_length, prediction_length, pipeline, top_n,
        step_size, batch_size, embed_batch_size,
        embed_cache=embed_cache, query_chunk_size=query_chunk_size,
    )
    if not best_matches:
        return []

    # 命中的检索段 = [检索上下文 C, 检索未来 H]（长度 test_length + prediction_length）。
    # 这正是论文 retrieval query formation 的要点：模型不仅要"相似的过去"，还要"该过去之后真实发生的未来"，
    # 消融证明去掉检索未来（w/o R.F.）后增益基本消失（论文表 10/11）。
    future_and_last_segment = test_length + prediction_length
    best_match_segments = []
    for series_idx, min_distance, best_match_index in best_matches:
        matching_series = train_df[series_idx]["target"]
        best_match_segment = matching_series[best_match_index:(best_match_index + future_and_last_segment)]
        best_match_segments.append(best_match_segment)
    return best_match_segments


# ---------------------------------------------------------------------------
# 拼接/归一化/对齐（从 augment_time_series 逐字抽出，供全部检索算法共用）
# ---------------------------------------------------------------------------
def assemble_augmented_context(best_match_segments, context_tensor_matrix, top_n):
    """检索命中段 → 增强上下文批。与旧 augment_time_series 的后半段逐字一致。

    Args:
        best_match_segments: [(C+H) 数组, ...]，按查询顺序、每查询 top_n 条（距离升序）。
        context_tensor_matrix: 查询上下文批 [(C,), ...]。

    Returns:
        (augmented_matrix, mean_std_values)：增强上下文每条 2C+H；
        mean_std 与增强上下文一一对应，由调用方传给 denormalize_predictions 还原真实尺度。
    """
    cnt = 0
    augmented_matrix = []
    mean_std_values = []
    for context_tensor in context_tensor_matrix:
        #context_tensor = torch.tensor(context_tensor, dtype=torch.float32)
        context_tensor = context_tensor.detach().clone().to(dtype=torch.float32)
        elements = best_match_segments[cnt:cnt + top_n]
        # ⚠ top_n>1 时这里是"对 k 条检索段逐点求平均"；论文 D.3 的口径是"拼接 k 条"。
        # 默认 top_n=1 二者等价；做 k 融合检索算法时，请按论文改为拼接或加权聚合（如 rank-order centroid）。
        avg_best_segment = np.mean(elements, axis=0)
        avg_segment_tensor = torch.tensor(avg_best_segment)

        # 检索段与查询"各自"做零均值单位方差归一化（互不污染统计量）；NaN 位置用 mask 排除出 mean/std。
        # 归一化使拼接处的量纲对齐，是跨序列分布漂移的主要缓解手段。
        mask = ~torch.isnan(avg_segment_tensor)
        avg_mean = avg_segment_tensor[mask].mean()
        avg_std = torch.sqrt(((avg_segment_tensor[mask] - avg_mean) ** 2).mean()) + 1e-7
        avg_segment_tensor = normalize(avg_segment_tensor, avg_mean, avg_std)

        # 查询上下文同样独立归一化，并保存 (context_mean, context_std)——
        # 最终预测用这组统计量反归一化（论文规定用查询的统计量，而非检索段的）。
        mask = ~torch.isnan(context_tensor)
        context_mean = context_tensor[mask].mean()
        context_std = torch.sqrt(((context_tensor[mask] - context_mean) ** 2).mean()) + 1e-7
        context_tensor = normalize(context_tensor, context_mean, context_std)

        # 连续性对齐：把检索段整体平移，使其"末值"= 查询上下文"首值"（difference 为平移量），
        # 消除 [检索段 | 查询] 拼接处的断点，避免模型被突变干扰。
        # 若查询首值为 NaN（短序列左填充），退化为用第一个非 NaN 值做锚点。
        # cat 后输入长度 = C + H + C = 2C+H（论文的联合输入形式）。
        if np.isnan(context_tensor[0].numpy()):
            for elem in context_tensor[1:]:
                if not np.isnan(elem):
                    context_start = elem
                    break
        else:
            context_start = context_tensor[0]
        if torch.isnan(context_tensor).all():
            context_start = 0

        best_segment_start = avg_segment_tensor[-1].numpy()
        difference = context_start - best_segment_start
        avg_segment_tensor += difference
        augmented_tensor = torch.cat((avg_segment_tensor, context_tensor))
        augmented_matrix.append(augmented_tensor)
        mean_std_values.append((context_mean, context_std))  # mean_std_values 与增强上下文一一对应，由调用方传给 denormalize_predictions 还原真实尺度。
        cnt += top_n
    return augmented_matrix, mean_std_values


# ===== Naive RAF 的核心：检索 → 实例归一化 → 对齐 → 拼接 =====
# 对应论文 §4（instance normalization & query formation）。
# 输入：查询上下文批 (B, C)；输出：增强上下文批 (B, 2C+H) + 每个查询的 (mean, std)（供反归一化）。
# 全程不更新权重，即"即插即用"的检索增强推理。
@torch.no_grad()
def augment_time_series(
    train_df, pipeline, context_tensor_matrix, prediction_length,
    config: NaiveRAFConfig,
    embed_cache: _LibraryEmbedCache | None = None,
):
    test_length = len(context_tensor_matrix[0])
    top_n = config.top_n
    step_size = config.step_size
    batch_size = config.batch_size
    embed_batch_size = config.embed_batch_size
    best_match_segments = find_best_matches_full_series_batch(
        train_df, context_tensor_matrix, test_length, prediction_length,
        pipeline, top_n, step_size=step_size, batch_size=batch_size,embed_batch_size=embed_batch_size,
        embed_cache=embed_cache,
    )
    return assemble_augmented_context(best_match_segments, context_tensor_matrix, top_n)


# ---------------------------------------------------------------------------
# 算法类（注册框架入口；augment 委托上方函数，数值行为不变）
# ---------------------------------------------------------------------------
@register_retrieval("naive_raf")
class NaiveRafAlgorithm(RetrievalAlgorithm):
    """即插即用的 Naive RAF：无自有权重，检索用 Chronos 嵌入 + 逐 token L2。

    库嵌入缓存（实例级，性能）：首个 augment 调用构建全库嵌入缓存
    （CPU 驻留），同一单元内的后续调用（微调制备 211 个查询批 / 评估侧
    逐测试批）直接复用——替代旧实现"每批查询重嵌全库"的 N_q 倍重复
    计算。缓存身份键覆盖（库对象 / pipeline / 几何），不匹配自动重建；
    单元结束时随实例释放（CPU 内存归还，无需手工清理；需要提前释放
    可调 release_embed_cache）。
    """

    config_class = NaiveRAFConfig
    needs_weights = False
    supports_augment = True  # 微调数据制备可用（增强上下文 = 2C+H，几何声明用基类默认）

    def __init__(self, config):
        super().__init__(config)
        self._cache: _LibraryEmbedCache | None = None

    def release_embed_cache(self) -> None:
        """显式释放库嵌入缓存（可选；实例析构时自动释放）。"""
        self._cache = None

    def _ensure_cache(self, train_df, pipeline, test_length: int, prediction_length: int):
        """库嵌入缓存（命中/重建，augment 与 retrieve_match_indices 共用）。"""
        key = _library_cache_key(
            train_df, pipeline, test_length, prediction_length, self.config.step_size
        )
        if self._cache is not None and self._cache.key != key:
            # 身份键变化 = 换库 / 换模型 / 换几何——旧缓存作废，重建
            # （fail-loud 精神：宁可重算，不用错缓存）。
            logger.info("库嵌入缓存身份键变化（换库/换模型/换几何）——重建缓存")
            self._cache = None
        if self._cache is None:
            self._cache = build_library_embed_cache(
                train_df, pipeline, test_length, prediction_length,
                step_size=self.config.step_size,
                batch_size=self.config.batch_size,
                embed_batch_size=self.config.embed_batch_size,
            )
        return self._cache

    def augment(self, train_df, pipeline, context_tensor_matrix, prediction_length: int):
        test_length = len(context_tensor_matrix[0])
        self._ensure_cache(train_df, pipeline, test_length, prediction_length)
        return augment_time_series(
            train_df, pipeline, context_tensor_matrix, prediction_length,
            self.config, embed_cache=self._cache,
        )

    def retrieve_match_indices(
        self, train_df, pipeline, context_tensor_matrix, prediction_length: int, k: int | None = None
    ):
        """T5 检索质量评估协议：与 augment 同一检索核心，返回命中 (series_idx, start)。

        共享实例级库嵌入缓存（预测路径已建则直接复用；独立调用时现建）。
        flat 列表、查询主序、每查询 k 条距离升序；k 缺省 = config.top_n。
        """
        test_length = len(context_tensor_matrix[0])
        cache = self._ensure_cache(train_df, pipeline, test_length, prediction_length)
        best_matches = find_best_match_indices(
            train_df, context_tensor_matrix, test_length, prediction_length,
            pipeline, k or self.config.top_n,
            step_size=self.config.step_size,
            batch_size=self.config.batch_size,
            embed_batch_size=self.config.embed_batch_size,
            embed_cache=cache,
        )
        return [(series_idx, start) for series_idx, _distance, start in best_matches]
