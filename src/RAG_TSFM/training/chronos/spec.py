"""spec.py — FinetuneSpec：Chronos 微调训练清单（训练侧独立配置族）。

与实验 YAML 的关系（D1：训练配置管训练、评估配置管引用）：
- data_config / retrieval_config 两段与实验 YAML 完全同格式、同一条挂载
  逻辑（mount_retrieval_config）——微调与实验对"算法是什么"的描述
  只有一份口径；
- 评估侧（ChronosConfig）不感知本 Spec：微调产物经
  model_id: "registry:chronos_finetune/<ns>/<run-id|latest>" 引用，
  提交时由 V8 解析冻结。评估配置里没有也不需要有"微调开关"——
  引用是否命中注册表就是开关的语义（未命中 = 待训清单 ERROR）。

身份（D3：完整闭包，训练超参全量进身份）：
- 与检索权重族的刻意差异——检索权重身份只含"长在权重里"的字段
  （改 lr = 换版本不换身份，实验侧按语义身份引用、自动取最新 run）；
  微调产物被实验侧按【具体产物】引用（引用先冻结成 run-id），身份
  必须是完整闭包：改任何一个成分（基座 / 算法 / 检索权重 / 数据 /
  几何 / 超参）= 新身份 = 新产物，"这份 config 是否已经训过"由
  注册表同身份命中直接回答（重训 vs 复用可判定）。
- 身份里不含绝对路径（arrows 的物理位置不是语义）；arrows 的内容
  溯源经逻辑字段闭包（算法配置 + 权重指纹 + 数据身份）。

方法字段（D7 占位）：method 当前唯一合法取值 "chronos_sft"
（vendored chronos_training/train.py 的监督微调）。刻意不做方法
注册表：路线图上只有检索算法的多样性，没有微调方法的多样性；
真出现第二种方法（LoRA / adapter 等）时再升级为注册表。

YAML schema（全量自描述、缺字段报错，与实验 YAML 同哲学）：

    chronos_finetune:            # Spec 段
      namespace: etth_raf        # 注册空间：weights/chronos_finetune/etth_raf/run-N
      init_model_id: amazon/chronos-t5-base   # 训练起点（HF id 或 registry: 引用）
      augmentation_model_id: null # 数据制备用基座；null = 同 init_model_id
      method: chronos_sft        # 唯一合法取值（扩展占位）
      data_dir: null             # 复用已制备 arrow 目录（v2 输出）；null = 现场制备进 run 目录
      context_length: null       # null = 按算法增强几何派生（D2）；覆写必须 >= 派生下界
      min_past: null             # null = prediction_length；覆写须 1..context_length
    data_config: {…}             # 与实验 YAML 同格式
    retrieval_config:            # 与实验 YAML 同格式（no_retrieval = baseline 微调）
      name: naive_raf
      naive_raf: {…}
    training: {…}                # 透传 vendored train.py 的训练超参（白名单内）
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from RAG_TSFM.config_util import DataConfig, retrieval_config_snapshot
from RAG_TSFM.config_util.primitives import _check
from RAG_TSFM.training.lifecycle import (
    data_identity_dict,
    mount_retrieval_config,
    stable_weights_summary,
)

# ---------------------------------------------------------------------------
# 训练超参白名单：FinetuneSpec 只透传这批键到 vendored train.py
# ---------------------------------------------------------------------------

_REQUIRED_TRAINING_KEYS = (
    "max_steps",
    "learning_rate",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "save_steps",
    "log_steps",
    "seed",
)
_OPTIONAL_TRAINING_DEFAULTS = {
    "lr_scheduler_type": "linear",
    "warmup_ratio": 0.0,
    "optim": "adamw_torch_fused",
    "shuffle_buffer_length": 100,
    "dataloader_num_workers": 1,
    "max_missing_prop": 0.9,
}
# 白名单之外的超参（model_type / tokenizer / n_tokens / random_init 等）
# 保持 vendored 默认：它们描述"基座模型是什么"，不是"这次微调怎么跑"，
# 且已由 init_model_id 闭包进身份。缺省值也进身份（完整闭包原则）。

_METHOD_CHRONOS_SFT = "chronos_sft"


# ---------------------------------------------------------------------------
# FinetuneSpec
# ---------------------------------------------------------------------------

@dataclass
class FinetuneParams:
    """微调产物的身份参数（评估侧 chronos_config.finetune 块 ⇄ 训练侧 Spec 的公共子集）。

    平级解耦的落点（与 retrieval_config 的"参数检索管理"完全同构）：
    - 评估侧在 config 里写【微调参数】而非 registry: 字符串——V8 提交时
      由本组参数推出身份闭包 → 查 chronos_finetune 注册表 → 冻结加载；
      0 命中 → 待训清单 ERROR（把这组参数抄进 train Spec 即可训练）；
    - 训练侧 train_chronos 的 Spec 复用同一组参数（外加 data_config /
      retrieval_config / data_dir 等训练侧私有项）→ 训练 manifest 的身份
      与评估侧推导的身份天然同构、可互相命中；
    - namespace 是检索定位符（进 YAML、不进身份）；其余字段全量进身份。
    """

    namespace: str
    method: str
    training: dict
    augmentation_model_id: str | None = None
    context_length: int | None = None
    min_past: int | None = None

    def __post_init__(self) -> None:
        _check("finetune.namespace", self.namespace, str)
        if not self.namespace or any(c in self.namespace for c in "/\\ \t"):
            raise ValueError(
                f"namespace 应为非空、不含斜杠与空白的名字（实际 {self.namespace!r}）；"
                f"完整注册空间为 chronos_finetune/<namespace>"
            )
        _check("finetune.method", self.method, str)
        if self.method != _METHOD_CHRONOS_SFT:
            raise ValueError(
                f"method 当前唯一合法取值 '{_METHOD_CHRONOS_SFT}'（实际 {self.method!r}）；"
                f"出现第二种微调方法时再引入方法注册表"
            )
        if not isinstance(self.training, dict):
            raise TypeError(f"finetune.training 应为 dict，实际 {type(self.training).__name__}")
        if self.augmentation_model_id is not None:
            _check("finetune.augmentation_model_id", self.augmentation_model_id, str)
        if self.context_length is not None:
            _check("finetune.context_length", self.context_length, int)
            if self.context_length < 1:
                raise ValueError(f"context_length 应为正整数，实际 {self.context_length}")
        if self.min_past is not None:
            _check("finetune.min_past", self.min_past, int)
            if self.min_past < 1:
                raise ValueError(f"min_past 应为正整数，实际 {self.min_past}")

    @classmethod
    def from_raw(cls, raw: dict, *, label: str = "chronos_config.finetune") -> "FinetuneParams":
        """从 YAML 的原始 dict 构造并校验（缺字段 / 未知键 / 类型不符即报错）。"""
        if not isinstance(raw, dict):
            raise TypeError(f"{label} 应为 dict，实际 {type(raw).__name__}")
        for key in ("namespace", "method", "training"):
            if key not in raw:
                raise KeyError(f"{label} 缺少必填字段 '{key}'")
        unknown = sorted(
            set(raw)
            - {"namespace", "method", "training", "augmentation_model_id", "context_length", "min_past"}
        )
        if unknown:
            raise KeyError(
                f"{label} 含未识别的字段 {unknown}；"
                f"合法字段: namespace / method / training / augmentation_model_id / "
                f"context_length / min_past"
            )
        return cls(
            namespace=raw["namespace"],
            method=raw["method"],
            training=_validate_training(raw["training"]),
            augmentation_model_id=raw.get("augmentation_model_id"),
            context_length=raw.get("context_length"),
            min_past=raw.get("min_past"),
        )


@dataclass
class FinetuneSpec:
    """一次 Chronos 微调的完整清单（训练侧）。

    与评估侧的关系：identity 参数子集 = FinetuneParams（评估侧写在
    chronos_config.finetune 块里，V8 据此检索权重）——训练与评估共用
    同一组身份参数与同一条身份推导，训练出的 manifest 与评估侧的
    检索请求天然可互相命中；本 Spec 额外携带训练侧私有项
    （init_model_id / data_config / retrieval_config / data_dir）。
    """

    namespace: str
    init_model_id: str
    method: str
    data_config: DataConfig
    retrieval_config: dict
    training: dict
    augmentation_model_id: str | None = None
    data_dir: str | None = None
    context_length: int | None = None
    min_past: int | None = None

    def __post_init__(self) -> None:
        _check("chronos_finetune.namespace", self.namespace, str)
        if not self.namespace or any(c in self.namespace for c in "/\\ \t"):
            raise ValueError(
                f"namespace 应为非空、不含斜杠与空白的名字（实际 {self.namespace!r}）；"
                f"完整注册空间为 chronos_finetune/<namespace>"
            )
        _check("chronos_finetune.init_model_id", self.init_model_id, str)
        _check("chronos_finetune.method", self.method, str)
        if self.method != _METHOD_CHRONOS_SFT:
            raise ValueError(
                f"method 当前唯一合法取值 '{_METHOD_CHRONOS_SFT}'（实际 {self.method!r}）；"
                f"出现第二种微调方法时再引入方法注册表"
            )
        if not isinstance(self.data_config, DataConfig):
            raise TypeError(
                f"data_config 应为 DataConfig 实例（实际 {type(self.data_config).__name__}）"
            )
        if not isinstance(self.retrieval_config, dict) or "name" not in self.retrieval_config:
            raise TypeError("retrieval_config 应为含 'name' 键的 dict（与实验 YAML 同格式）")
        if not isinstance(self.training, dict):
            raise TypeError("training 应为 dict")
        if self.augmentation_model_id is not None:
            _check("chronos_finetune.augmentation_model_id", self.augmentation_model_id, str)
        if self.data_dir is not None:
            _check("chronos_finetune.data_dir", self.data_dir, str)
        if self.context_length is not None:
            _check("chronos_finetune.context_length", self.context_length, int)
            if self.context_length < 1:
                raise ValueError(f"context_length 应为正整数，实际 {self.context_length}")
        if self.min_past is not None:
            _check("chronos_finetune.min_past", self.min_past, int)
            if self.min_past < 1:
                raise ValueError(f"min_past 应为正整数，实际 {self.min_past}")

    # ---- 便捷视图 ----

    @property
    def algorithm_name(self) -> str:
        return self.retrieval_config.get("name")

    @property
    def params(self) -> FinetuneParams:
        """身份参数视图（与评估侧 chronos_config.finetune 块同构）。"""
        return FinetuneParams(
            namespace=self.namespace,
            method=self.method,
            training=self.training,
            augmentation_model_id=self.augmentation_model_id,
            context_length=self.context_length,
            min_past=self.min_past,
        )

    @property
    def effective_augmentation_model_id(self) -> str:
        return self.augmentation_model_id or self.init_model_id

    def snapshot(self) -> dict:
        """JSON 可序列化的 Spec 快照（进 manifest.config_snapshot）。"""
        return {
            "namespace": self.namespace,
            "init_model_id": self.init_model_id,
            "augmentation_model_id": self.effective_augmentation_model_id,
            "method": self.method,
            "data_dir": self.data_dir,
            "context_length": self.context_length,
            "min_past": self.min_past,
            "data_config": data_identity_dict(self.data_config),
            "retrieval_config": retrieval_config_snapshot(self.retrieval_config),
            "training": dict(self.training),
        }


# ---------------------------------------------------------------------------
# 加载与校验
# ---------------------------------------------------------------------------

def _validate_training(training: dict) -> dict:
    """训练超参白名单校验 + 缺省填充（解析后的全量参数进身份）。"""
    if not isinstance(training, dict):
        raise TypeError(f"training 应为 dict，实际 {type(training).__name__}")
    missing = [k for k in _REQUIRED_TRAINING_KEYS if k not in training]
    if missing:
        raise KeyError(f"training 缺少必填字段: {missing}")
    allowed = set(_REQUIRED_TRAINING_KEYS) | set(_OPTIONAL_TRAINING_DEFAULTS)
    unknown = sorted(set(training) - allowed)
    if unknown:
        raise KeyError(
            f"training 含白名单之外的超参 {unknown}；"
            f"可透传: {sorted(allowed)}（其余 vendored 超参保持默认）"
        )
    merged = {**_OPTIONAL_TRAINING_DEFAULTS, **training}

    for key in ("max_steps", "per_device_train_batch_size",
                "gradient_accumulation_steps", "save_steps", "log_steps", "seed"):
        _check(f"training.{key}", merged[key], int)
        if merged[key] < 1:
            raise ValueError(f"training.{key} 应为正整数，实际 {merged[key]}")
    _check("training.learning_rate", merged["learning_rate"], (int, float))
    if merged["learning_rate"] <= 0:
        raise ValueError(f"training.learning_rate 应为正数，实际 {merged['learning_rate']}")
    _check("training.lr_scheduler_type", merged["lr_scheduler_type"], str)
    _check("training.optim", merged["optim"], str)
    _check("training.warmup_ratio", merged["warmup_ratio"], (int, float))
    if not 0 <= merged["warmup_ratio"] <= 1:
        raise ValueError(f"training.warmup_ratio 应在 [0,1]，实际 {merged['warmup_ratio']}")
    _check("training.shuffle_buffer_length", merged["shuffle_buffer_length"], int)
    if merged["shuffle_buffer_length"] < 1:
        raise ValueError("training.shuffle_buffer_length 应 >= 1")
    _check("training.dataloader_num_workers", merged["dataloader_num_workers"], int)
    if merged["dataloader_num_workers"] < 1:
        raise ValueError("training.dataloader_num_workers 应 >= 1")
    _check("training.max_missing_prop", merged["max_missing_prop"], (int, float))
    if not 0 <= merged["max_missing_prop"] <= 1:
        raise ValueError(f"training.max_missing_prop 应在 [0,1]，实际 {merged['max_missing_prop']}")
    return merged


def load_finetune_spec(path: str | Path) -> FinetuneSpec:
    """从 YAML 加载并构造 FinetuneSpec（缺字段 / 类型不符 / 白名单外键即报错）。"""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"微调 YAML 顶层应为 dict，实际 {type(raw).__name__}（{path}）")

    for key in ("chronos_finetune", "data_config", "retrieval_config", "training"):
        if key not in raw:
            raise KeyError(f"微调 YAML 缺少顶层字段 '{key}'（{path}）")
    unknown = sorted(set(raw) - {"chronos_finetune", "data_config", "retrieval_config", "training"})
    if unknown:
        raise KeyError(f"微调 YAML 含未识别的顶层字段 {unknown}（{path}）")

    spec_sec = raw["chronos_finetune"]
    if not isinstance(spec_sec, dict):
        raise TypeError(f"chronos_finetune 段应为 dict（{path}）")
    for key in ("namespace", "init_model_id", "method"):
        if key not in spec_sec:
            raise KeyError(f"chronos_finetune 缺少必填字段 '{key}'（{path}）")
    spec_unknown = sorted(
        set(spec_sec)
        - {"namespace", "init_model_id", "method", "augmentation_model_id", "data_dir", "context_length", "min_past"}
    )
    if spec_unknown:
        raise KeyError(
            f"chronos_finetune 含未识别的字段 {spec_unknown}；"
            f"合法字段: namespace / init_model_id / method / augmentation_model_id / "
            f"data_dir / context_length / min_past（{path}）"
        )
    # 可空字段：缺省 = null（显式语义：派生 / 同 init / 现场制备）
    spec_sec = {
        "augmentation_model_id": None,
        "data_dir": None,
        "context_length": None,
        "min_past": None,
        **spec_sec,
    }

    try:
        data_config = DataConfig(**raw["data_config"])
    except (KeyError, TypeError, ValueError) as e:
        raise type(e)(f"data_config 段校验失败（{path}）: {e}") from e

    retrieval_config = mount_retrieval_config(raw["retrieval_config"])
    training = _validate_training(raw["training"])

    return FinetuneSpec(
        namespace=spec_sec["namespace"],
        init_model_id=spec_sec["init_model_id"],
        method=spec_sec["method"],
        data_config=data_config,
        retrieval_config=retrieval_config,
        training=training,
        augmentation_model_id=spec_sec["augmentation_model_id"],
        data_dir=spec_sec["data_dir"],
        context_length=spec_sec["context_length"],
        min_past=spec_sec["min_past"],
    )


# ---------------------------------------------------------------------------
# 身份（D3：完整闭包）
# ---------------------------------------------------------------------------

def finetune_identity(
    params: FinetuneParams,
    *,
    data_config,
    retrieval_config: dict,
    resolved_init: dict,
    resolved_augmentation: dict,
    weights_summary: dict | None,
    geometry,
) -> dict:
    """组装微调产物的身份闭包（评估侧与训练侧共用的同一条推导）。

    Args:
        params: FinetuneParams（评估侧来自 chronos_config.finetune 块，
            训练侧来自 Spec.params——同构同源）；
        data_config / retrieval_config: 数据与算法两段（两侧同格式；
            retrieval_config 须已挂载算法 Config）；
        resolved_init / resolved_augmentation: resolve_model_source 的输出
            （{"train_path", "identity_ref"}，registry 引用已冻结为指纹）；
        weights_summary: lifecycle.resolve_retrieval_weights 的输出（None =
            无权重算法 / baseline）；身份只保留稳定字段（无绝对路径）；
        geometry: derive_geometry 的 FinetuneGeometry。
    """
    return {
        "framework": "RAG_TSFM.chronos_finetune/1",
        "method": params.method,
        "init_model": resolved_init["identity_ref"],
        "augmentation_model": resolved_augmentation["identity_ref"],
        "algorithm": {
            "name": retrieval_config.get("name"),
            "config": retrieval_config_snapshot(retrieval_config),
            "weights": stable_weights_summary(weights_summary),
        },
        "data": data_identity_dict(data_config),
        "geometry": {
            "context_length": geometry.context_length,
            "min_past": geometry.min_past,
            "prediction_length": geometry.prediction_length,
            "augmented_context_length": geometry.augmented_context_length,
        },
        # 训练超参全量进身份（D3：改任何超参 = 新身份 = 新产物；
        # 路径类定位参数不进——物理位置不是语义）
        "training": dict(params.training),
    }


def build_finetune_identity(
    spec: FinetuneSpec,
    *,
    resolved_init: dict,
    resolved_augmentation: dict,
    weights_summary: dict | None,
    geometry,
) -> dict:
    """训练侧便捷入口（Spec 视图）；评估侧直接调 finetune_identity。"""
    return finetune_identity(
        spec.params,
        data_config=spec.data_config,
        retrieval_config=spec.retrieval_config,
        resolved_init=resolved_init,
        resolved_augmentation=resolved_augmentation,
        weights_summary=weights_summary,
        geometry=geometry,
    )


# ---------------------------------------------------------------------------
# vendored CLI 参数组装（适配层：Spec → train.py 的唯一转换点）
# ---------------------------------------------------------------------------

def resolve_training_args(
    training: dict,
    geometry,
    *,
    model_id: str,
    output_dir,
    training_data_paths,
    smoke: bool = False,
) -> dict:
    """把 Spec 的训练超参 + 几何 + 流水线定位组装成 vendored train.py 的 CLI 参数。

    职责边界：本函数是 Spec → vendored CLI 的【唯一】转换点——
    超参白名单 / 几何派生值 / 数据路径 / 输出目录在这里汇合，
    run.py 只负责把它变成命令行并收集产物。

    smoke 模式把 max_steps 压到 1（只验证全链路，不实际训练）。
    """
    args = {
        "training_data_paths": str([str(p) for p in training_data_paths]),
        "model_id": model_id,
        "output_dir": str(output_dir),
        "context_length": geometry.context_length,
        "prediction_length": geometry.prediction_length,
        "min_past": geometry.min_past,
        **{k: v for k, v in training.items()},
    }
    if smoke:
        args["max_steps"] = 1
    return args
