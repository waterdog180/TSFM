"""
retriever — 检索器训练共享基础设施（依赖方向：training.retriever → retrieval）
================================================================================

职责：按 RetrievalAlgorithm 协议训练任意 needs_weights 检索算法的权重，
并按注册表协议落盘（weights_registry）。与旧体系 chronos_training/train.py
（HF Trainer，上游 Chronos 脚本）的关系：共享"产物生命周期协议"
（run-N 目录 / manifest / 原子提交 / 解析冻结），训练实现完全独立——
本包管小网络的训练，不动上游脚本一行。

D6 归属重划后本包是【算法无关】的共享基础设施：
    窗口抽取 / holdout / 优化循环 / 落盘注册 在这里；
    构网（build_training_model）/ 训练目标（training_objective）/
    身份（weight_identity）归算法模块（retrieval 子包）。

依赖方向（无环）：
    training.retriever → retrieval（协议与算法实现）
                      → weights_registry（落盘协议）
                      → dataset_util / config_util
    反向依赖（pipeline → training.retriever）不存在：
    实验执行期只需要 retrieval 的加载路径，不 import 本包。
"""

from .config import TrainRunConfig
from .data import extract_windows, load_train_df
from .trainer import train_retriever

__all__ = [
    "TrainRunConfig",
    "extract_windows",
    "load_train_df",
    "train_retriever",
]
