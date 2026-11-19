"""config.py — 检索器训练运行参数（TrainRunConfig）。

与算法 Config（WindowEncoderConfig，随算法走）的分工：
- 算法 Config 描述"模型与检索行为"：身份字段进 weight_identity，
  运行时字段参与测试期扫参——它同时被训练与测试两侧使用；
- TrainRunConfig 只描述"这一次训练怎么跑"：lr / steps / seed / holdout——
  全部不进 weight_identity（改它们 = 换版本，不换身份），
  全量记入 manifest 的 train_meta（决策③：训练超参记录、不参与身份）。
"""

from dataclasses import dataclass, asdict

from RAG_TSFM.config_util.primitives import _check


@dataclass
class TrainRunConfig:
    """一次训练 run 的行为参数。"""

    learning_rate: float = 1e-4
    max_steps: int = 2000
    batch_size: int = 256
    seed: int = 42
    holdout_ratio: float = 0.1
    window_step: int = 1
    weight_decay: float = 0.01
    temperature: float = 0.05
    dropout: float = 0.1
    log_steps: int = 100
    max_windows: int | None = None
    device: str | None = None
    num_workers: int = 0
    # ---- T7：训练目标选择（不进身份，全进 manifest.train_meta） ----
    # simcse    = SimCSE 自一致性对比（run-1 语义，默认：旧 YAML 零改动兼容）；
    # future_mse= future-label InfoNCE：正样本 = 与查询 future 标准化 MSE
    #             最近的库窗口（研究思路 §4.2 标签协议）——修正"训练目标
    #             错位"（学'对未来有用'而不是'历史形状像'）。
    # 改 objective = 换版本不换身份：run-1 权重继续可解析，新 run 落 run-N+1。
    objective: str = "simcse"
    # future-label 正样本挖掘的同序列近邻排除窗口（研究思路 §8 高度重叠
    # 排除）：同序列 |start_i - start_j| < label_min_gap 的候选不算正样本。
    # None = 预测长度 H（future 不重叠的最小间隔）；0 = 不排除（不推荐）。
    label_min_gap: int | None = None

    _OBJECTIVES = ("simcse", "future_mse")

    def __post_init__(self) -> None:
        _check("training.learning_rate", self.learning_rate, (int, float))
        if self.learning_rate <= 0:
            raise ValueError(f"training.learning_rate 应 > 0，实际 {self.learning_rate}")
        _check("training.max_steps", self.max_steps, int)
        if self.max_steps < 1:
            raise ValueError(f"training.max_steps 应 >= 1，实际 {self.max_steps}")
        _check("training.batch_size", self.batch_size, int)
        if self.batch_size < 1:
            raise ValueError(f"training.batch_size 应 >= 1，实际 {self.batch_size}")
        _check("training.seed", self.seed, int)
        _check("training.holdout_ratio", self.holdout_ratio, (int, float))
        if not (0.0 <= self.holdout_ratio < 1.0):
            raise ValueError(f"training.holdout_ratio 应在 [0,1)，实际 {self.holdout_ratio}")
        _check("training.window_step", self.window_step, int)
        if self.window_step < 1:
            raise ValueError(f"training.window_step 应 >= 1，实际 {self.window_step}")
        _check("training.weight_decay", self.weight_decay, (int, float))
        if self.weight_decay < 0:
            raise ValueError(f"training.weight_decay 应 >= 0，实际 {self.weight_decay}")
        _check("training.temperature", self.temperature, (int, float))
        if self.temperature <= 0:
            raise ValueError(f"training.temperature 应 > 0，实际 {self.temperature}")
        _check("training.dropout", self.dropout, (int, float))
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"training.dropout 应在 [0,1)，实际 {self.dropout}")
        _check("training.log_steps", self.log_steps, int)
        if self.log_steps < 1:
            raise ValueError(f"training.log_steps 应 >= 1，实际 {self.log_steps}")
        if self.max_windows is not None:
            _check("training.max_windows", self.max_windows, int)
            if self.max_windows < 1:
                raise ValueError(f"training.max_windows 应 >= 1，实际 {self.max_windows}")
        if self.device is not None:
            _check("training.device", self.device, str)
        _check("training.num_workers", self.num_workers, int)
        _check("training.objective", self.objective, str)
        if self.objective not in self._OBJECTIVES:
            raise ValueError(
                f"training.objective 只允许 {'/'.join(self._OBJECTIVES)}，"
                f"实际 {self.objective!r}"
            )
        if self.label_min_gap is not None:
            _check("training.label_min_gap", self.label_min_gap, int)
            if self.label_min_gap < 0:
                raise ValueError(
                    f"training.label_min_gap 应 >= 0（0 = 不排除），实际 {self.label_min_gap}"
                )

    def resolved_label_min_gap(self, prediction_length: int) -> int:
        """future-label 正样本挖掘的实际排除间隔：None → H（future 不重叠）。"""
        return self.label_min_gap if self.label_min_gap is not None else int(prediction_length)

    def resolved_device(self, default_device: str) -> str:
        return self.device if self.device is not None else default_device

    def meta(self) -> dict:
        """写入 manifest.train_meta 的字典。"""
        return asdict(self)
