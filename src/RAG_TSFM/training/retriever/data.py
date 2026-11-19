"""data.py — 训练窗口抽取与训练集加载。

口径约定（与测试期检索库严格一致）：
- 训练集 = load_and_split_dataset 的 train_df（同 DataConfig / 同 seed /
  同 ratios → 与测试期检索库完全同源）；
- 窗口宇宙 = naive RAF 建库口径：起点 i 满足 i + C + H <= len(series)，
  步长 window_step（测试期 step 由算法 Config.step_size 控制，训练期可
  放大步长以控制窗口量，两者差异只影响训练采样密度，不影响语义）；
- key = target[i : i+C]（编码器输入，与查询同形）；
  value = target[i : i+C+H]（检索命中后实际使用的段，训练时仅用于
  保证 key 来自"有未来的窗口"，不直接进损失）。

NaN：训练窗口完整落在序列内部（无左填充），天然不含 NaN。
"""

import logging

import numpy as np

from RAG_TSFM.config_util import DataConfig

logger = logging.getLogger(__name__)


def load_train_df(data_config: DataConfig):
    """加载与测试期同源的 train_df（复用 dataset_util 的划分逻辑）。"""
    # 延迟 import：dataset_util 依赖 datasets/HF，仅在实际训练时需要
    from RAG_TSFM.dataset_util import load_and_split_dataset

    _, _, train_df = load_and_split_dataset(data_config)
    return train_df


def extract_windows(
    train_df,
    key_len: int,
    value_len: int,
    step: int = 1,
    max_windows: int | None = None,
    *,
    return_meta: bool = False,
):
    """从 train_df 抽取训练窗口。

    Returns:
        (keys, values): np.ndarray (N, key_len) / (N, key_len+value_len)
        return_meta=True 时返回 (keys, values, meta)：
            meta (N, 2) int64，每行 = [series_idx, window_start]——
            future-label 目标（T7）的自排斥与同序列近邻排除都要用
            （§8：高度重叠窗口排除，否则正样本全在"自己旁边"）。

    口径说明（T7）：value 的未来段（后 value_len 步）在
    objective=future_mse 时进入标签构造——y 只用于训练期打标签，
    永不进编码器输入（防泄漏红线，见研究思路 §8）。
    """
    if key_len < 1 or value_len < 1:
        raise ValueError(f"key_len/value_len 应 >= 1，实际 {key_len}/{value_len}")
    if step < 1:
        raise ValueError(f"step 应 >= 1，实际 {step}")

    keys: list[np.ndarray] = []
    values: list[np.ndarray] = []
    meta: list[tuple[int, int]] = []
    for series_idx, series in enumerate(train_df):
        target = np.asarray(series["target"], dtype=np.float64)
        n = len(target)
        window_len = key_len + value_len
        count = 0
        for i in range(0, n - window_len + 1, step):
            if max_windows is not None and count >= max_windows:
                break
            keys.append(target[i : i + key_len].astype(np.float32))
            values.append(target[i : i + window_len].astype(np.float32))
            meta.append((series_idx, i))
            count += 1

    if not keys:
        raise ValueError(
            f"训练窗口为空：最长序列不足以容纳 key_len+value_len="
            f"{key_len + value_len}（检查 data_config.max_history / prediction_length）"
        )
    logger.info(f"抽取训练窗口 {len(keys)} 条（key_len={key_len}, value_len={value_len}, step={step}）")
    if return_meta:
        return np.stack(keys), np.stack(values), np.asarray(meta, dtype=np.int64)
    return np.stack(keys), np.stack(values)
