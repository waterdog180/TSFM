"""
transforms.py
=============
检索算法共享的归一化 / 反归一化工具函数。
这些函数被检索路径（naive_raf 等）和无检索路径（baseline / no_retrieval）共同使用，
统一放在此模块，避免各算法文件重复实现。
"""

import numpy as np
import torch


def normalize(tensor, mean, std):
    """零均值单位方差归一化：(tensor - mean) / std。"""
    return (tensor - mean) / std


def min_max_scale(tensor, min_val, max_val):
    """Min-Max 缩放：将 tensor 线性映射到 [min_val, max_val]。"""
    tensor_min = torch.min(tensor)
    tensor_max = torch.max(tensor)
    scaled_tensor = (tensor - tensor_min) / (tensor_max - tensor_min) * (max_val - min_val) + min_val
    return scaled_tensor


# 反归一化：prediction * std + mean（逐序列）；NaN→0 兜底（理论上采样不应产生 NaN）。
# 返回 numpy 数组列表，供 np.concatenate 拼成 (总序列, num_samples, H)。
def denormalize_predictions(predictions, mean_std_values):
    denormalized_predictions = []
    for idx, prediction in enumerate(predictions):
        mean, std = mean_std_values[idx]
        prediction = prediction * std + mean
        prediction = torch.nan_to_num(prediction, nan=0.0)
        denormalized_predictions.append(prediction.cpu().numpy())
    return denormalized_predictions


# 无检索（baseline）路径的归一化：只对查询上下文做实例归一化并保存统计量，
# 与检索路径共用反归一化接口，保证 baseline 与 RAF 的评测口径一致。
def normalize_context(context_tensor_matrix):
    mean_std_values = []
    normalized_context = []
    for idx, context_tensor in enumerate(context_tensor_matrix):
        context_tensor = torch.tensor(context_tensor, dtype=torch.float32)
        mask = ~torch.isnan(context_tensor)
        context_mean = context_tensor[mask].mean()
        context_std = torch.sqrt(((context_tensor[mask] - context_mean) ** 2).mean()) + 1e-7
        context_tensor = normalize(context_tensor, context_mean, context_std)
        normalized_context.append(context_tensor)
        mean_std_values.append((context_mean, context_std))
    return normalized_context, mean_std_values