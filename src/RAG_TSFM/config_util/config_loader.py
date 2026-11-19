# config_loader.py
"""实验配置读取工具（dataclass 版）。

设计约定：
1. 顶层固定为 experiments: list[dict]；一项 config = 一个实验单元，严格一一对应；
2. 每个模块用独立 dataclass 承载参数：dataclass 字段定义即"某一项有哪些参数"的清单；
3. retrieval_config 按 name 分发：已实现的检索算法经注册表动态发现——
   Config dataclass 随算法模块走（决策①A），本模块在【函数体内】延迟
   import RAG_TSFM.retrieval 以获取 Config 类（避免 import 环，且保证
   config_util 本身可在无 torch 环境下使用）；未实现的（如 no_retrieval）
   保持自由 dict 原样传递；
4. 只做【通用数据类型校验】：不做任何列表展开检测、不特判 null——
   字段值类型与声明类型不符即报错（包括 null 残留）；
5. 不补默认值：config 由实验者全量自描述，缺字段 = 报错。

检索权重的显式锁定：retrieval_config 可选携带 checkpoint: "run-N" 键，
V8 解析时优先使用；该键参与全等匹配与结果快照（锁定变化 = 新实验）。
"""

from copy import deepcopy as _deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Union

import yaml

from .primitives import _check, _check_list_of, _type_names


# ---------- 各模块 dataclass（字段定义 = 参数清单） ----------

# split_method 的两个合法值（单点定义：dataset_load 划分器与
# experiment_manager 的存量兼容比较共用，避免魔法串散落）
SPLIT_METHOD_SERIES = "series"      # 以整条序列为单位随机划分（原有行为，DataConfig 默认值）
SPLIT_METHOD_TEMPORAL = "temporal"  # 序列内前中后时间划分（新增）


@dataclass
class DataConfig:
    """数据侧参数：数据集身份 + 窗口参数 + 划分（train/valid/test）。

    split_method 两种划分口径（2026-11 新增；默认值 = 引入前的行为，
    存量实验的 skip 匹配由 _data_config_matches 做兼容）：

    - "series"（默认）：以【整条序列】为单位随机划分——每条序列完整地
      归入 train / valid / test 之一（train_test_split，seed=split_seed）。
    - "temporal"：每条序列内部按 split_ratios 做【前中后】时间划分——
      train=前段、valid=中段、test=后段，三段互不重叠；窗口（检索库窗 /
      评估实例窗）只在各自段内生成，构造上杜绝跨段泄漏。
      可行性要求：训练段 ≥ max_history（至少放下一个库窗）；valid/test
      段 ≥ max_history + prediction_length + (num_rolls-1)*distance（至少
      放下一个实例窗）；不满足的序列由划分器聚合报错（fail-loud），
      报错信息给出"序列全长 ≥ ceil(段需求 / valid_ratio)"的换算。

    split_seed 仅 "series" 方法使用；temporal 划分是确定性的，无随机性。
    """
    name: str
    hf_repo: str
    split_seed: int
    split_ratios: list
    offset: int
    prediction_length: int
    num_rolls: int
    max_history: int
    distance: int
    split_method: str = "series"

    def __post_init__(self) -> None:
        _check("data_config.name", self.name, str)
        _check("data_config.hf_repo", self.hf_repo, str)
        _check("data_config.split_seed", self.split_seed, int)
        _check("data_config.split_ratios", self.split_ratios, list)
        _check_list_of("data_config.split_ratios", self.split_ratios, (int, float))
        if len(self.split_ratios) != 3:
            raise ValueError(
                "data_config.split_ratios 必须为 [train, valid, test] 三个值，"
                f"实际 {len(self.split_ratios)} 个"
            )
        if abs(sum(self.split_ratios) - 1.0) > 1e-9:
            raise ValueError(
                "data_config.split_ratios 三值之和必须为 1，实际 "
                f"{sum(self.split_ratios)!r}（{self.split_ratios}）"
            )
        _check("data_config.split_method", self.split_method, str)
        if self.split_method not in (SPLIT_METHOD_SERIES, SPLIT_METHOD_TEMPORAL):
            raise ValueError(
                "data_config.split_method 仅支持 'series'（按序列划分）或 "
                f"'temporal'（序列内前中后划分），实际 {self.split_method!r}"
            )
        for f in ("offset", "prediction_length", "num_rolls", "max_history", "distance"):
            _check(f"data_config.{f}", getattr(self, f), int)


@dataclass
class ChronosConfig:
    """预测侧参数：模型身份 + 采样行为。全部使用确定数据，不用 null 表示默认。

    model_id 双轨语义：
    - 无 finetune 块：HF id / 本地路径（旧习惯），或注册表引用
      "registry:<namespace>/<run-id 或 latest>"（由 V8 在提交时解析冻结）；
    - 有 finetune 块：model_id = 微调的【init 基座】（HF id 或 registry 引用），
      finetune 块承载微调配方参数（与训练 Spec 的身份参数同构）——
      V8 提交时由参数推出身份 → 查 chronos_finetune 注册表 → 冻结加载，
      与 retrieval_config 的"参数检索管理"完全同构（不写 registry: 字符串）。

    finetune（可选 dict，原样透传不挂载）：schema 校验在
    training.chronos.resolve（本包保持 torch-free，不预校验其内容）：
        namespace / method / training 必填，
        augmentation_model_id / context_length / min_past 可空（null = 派生）。
    """
    model_id: str
    sampling_seed: int
    num_samples: int
    temperature: Union[int, float]
    top_k: int
    top_p: Union[int, float]
    finetune: Optional[dict] = None

    def __post_init__(self) -> None:
        _check("chronos_config.model_id", self.model_id, str)
        _check("chronos_config.sampling_seed", self.sampling_seed, int)
        _check("chronos_config.num_samples", self.num_samples, int)
        _check("chronos_config.temperature", self.temperature, (int, float))
        _check("chronos_config.top_k", self.top_k, int)
        _check("chronos_config.top_p", self.top_p, (int, float))
        if self.finetune is not None:
            _check("chronos_config.finetune", self.finetune, dict)


@dataclass
class EvaluationConfig:
    """评估侧参数：指标白名单 + WQL 分位点。"""
    metrics: list
    quantiles: list
    batch_size: int

    def __post_init__(self) -> None:
        _check_list_of("evaluation_config.metrics", self.metrics, str)
        _check_list_of("evaluation_config.quantiles", self.quantiles, (int, float))
        _check("evaluation_config.batch_size", self.batch_size, int)


# ---------- 检索算法注册表（动态发现，Config 随算法模块走） ----------
# key = YAML 中 retrieval_config.name 的值
# value = 该算法的独立 Config 类（住在 RAG_TSFM.retrieval 各算法模块里）。
# 延迟 import：本模块被大量 torch-free 场景使用，且 retrieval 反向依赖
# config_util（SYS_DEVICE），模块级 import 会成环；函数级 import 无环。

def _retrieval_config_classes() -> dict[str, type]:
    """返回 name -> Config dataclass 的注册表（import 即注册）。"""
    from RAG_TSFM.retrieval import RETRIEVAL_ALGORITHMS  # 延迟 import，见上

    classes = {}
    for name, algo_cls in RETRIEVAL_ALGORITHMS.items():
        config_class = getattr(algo_cls, "config_class", None)
        if config_class is not None:
            classes[name] = config_class
    return classes


# no_retrieval 哨兵：baseline 而非算法，无 Config、无 torch 依赖。
# 全部单元都是哨兵时跳过注册表 import——config 加载在无 torch 环境
# （如纯配置校验 / 单测）同样可用；出现任何算法名时才触发 torch import。
_RETRIEVAL_SENTINEL = "no_retrieval"


def registered_retrieval_methods() -> set[str]:
    """返回已注册（拥有独立 Config、需要在字典内挂载子段）的检索算法名集合。"""
    return set(_retrieval_config_classes())


@dataclass
class ExperimentConfig:
    """一个实验单元 = data + chronos + retrieval + evaluation 四段参数 + result_path。

    retrieval_config 恒为字典：
    - "name" 键 = 检索算法分发键（必填、str）；
    - 已注册算法以算法名为键挂载独立 dataclass Config，加载期集中构建并就地写回；
    - 可选 "checkpoint" 键（str）= 显式锁定检索权重的 run（V8 解析时使用）；
    - 未注册的（如 no_retrieval）保持裸 dict（仅 name）。

    weights_resolution / resolved_model_id 由 ExperimentManager.validate()
    在【提交时】写入（冻结解析结果），不来自 YAML：
    - weights_resolution: NN 检索算法权重的 {namespace, run_id, fingerprint,
      artifact_path} 快照；无权重算法为 None。
    - resolved_model_id: registry:... 引用解析出的实际模型路径；普通 model_id 为 None。
    两者均参与 skip 匹配与结果记录（决策②：run_id 进匹配键）。
    """
    data_config: DataConfig
    chronos_config: ChronosConfig
    retrieval_config: dict
    evaluation_config: EvaluationConfig
    result_path: str
    weights_resolution: dict | None = None
    resolved_model_id: str | None = None

    def __post_init__(self) -> None:
        _check("result_path", self.result_path, str)

    @property
    def retrieval_name(self) -> str:
        """检索算法分发键（retrieval_config["name"]）。"""
        return self.retrieval_config["name"]

    @property
    def active_retrieval_config(self):
        """字典内挂载的激活算法独立 Config；无挂载（如 no_retrieval）返回 None。"""
        return self.retrieval_config.get(self.retrieval_name)


def build_experiment_configs(units: list[dict]) -> list[ExperimentConfig]:
    """从实验单元 dict 列表构建并校验 ExperimentConfig 列表。

    config 展开工具（config_expander）在内存中生成的单元 dict 走本函数
    进入与 YAML 路线完全相同的挂载 / 校验路径（同一份错误消息与口径）；
    load_experiment_configs = YAML 解析 + 本函数。

    对入参做逐单元深拷贝后再挂载（retrieval_config 的算法子段会被就地
    写回 dataclass 实例）：调用方的模板 / 展开结果不被污染，同一份
    units 可重复构建。

    Args:
        units: 实验单元 dict 列表（结构同 YAML 中 experiments 列表项）

    Returns:
        list[ExperimentConfig]: 每个元素 = 一个实验单元的完整参数快照

    Raises:
        TypeError / ValueError / KeyError: 结构或类型校验失败（错误消息带单元下标）
    """
    if not isinstance(units, list):
        raise TypeError("units 必须为列表")
    if len(units) == 0:
        raise ValueError("units 为空：至少需要一个实验单元")

    # 只有出现非哨兵算法名时才触发注册表 import（torch 链）；
    # 纯 no_retrieval 的配置在无 torch 环境下同样可加载校验。
    needs_registry = any(
        isinstance(u, dict)
        and isinstance(u.get("retrieval_config"), dict)
        and u["retrieval_config"].get("name") != _RETRIEVAL_SENTINEL
        for u in units
    )
    config_classes = _retrieval_config_classes() if needs_registry else {}

    configs = []
    for i, unit in enumerate(units):
        unit = _deepcopy(unit)
        if not isinstance(unit, dict):
            raise TypeError(f"units[{i}] 应为 dict，实际为 {type(unit).__name__}")
        try:
            # --- retrieval_config 按 name 分发 ---
            raw_rc = unit["retrieval_config"]
            _check(f"experiments[{i}].retrieval_config", raw_rc, dict)
            if "name" not in raw_rc:
                raise KeyError("retrieval_config.name 必填（检索器分发键）")
            _check(f"experiments[{i}].retrieval_config.name", raw_rc["name"], str)

            # 显式锁定检索权重（可选键；V8 解析时优先使用）
            if "checkpoint" in raw_rc:
                _check(
                    f"experiments[{i}].retrieval_config.checkpoint",
                    raw_rc["checkpoint"],
                    str,
                )

            rc_cls = config_classes.get(raw_rc["name"])
            if rc_cls is not None:
                algo_key = raw_rc["name"]
                if algo_key not in raw_rc:
                    raise KeyError(
                        f"retrieval_config 缺少算法 Config 子段 '{algo_key}'"
                        f"（name 命中注册表 {sorted(config_classes)}）"
                    )
                algo_raw = raw_rc[algo_key]
                if not isinstance(algo_raw, dict):
                    raise TypeError(
                        f"experiments[{i}].retrieval_config.{algo_key} 应为 dict，"
                        f"实际为 {type(algo_raw).__name__}"
                    )
                # 用独立 Config 类从子段构建 dataclass，就地写回字典对应键
                raw_rc[algo_key] = rc_cls(**algo_raw)
            retrieval_config = raw_rc

            configs.append(
                ExperimentConfig(
                    data_config=DataConfig(**unit["data_config"]),
                    chronos_config=ChronosConfig(**unit["chronos_config"]),
                    retrieval_config=retrieval_config,
                    evaluation_config=EvaluationConfig(**unit["evaluation_config"]),
                    result_path=unit["result_path"],
                )
            )
        except KeyError as e:
            # unit 中缺失某段，或 dataclass 构造时字段缺失
            raise KeyError(f"experiments[{i}] 缺失字段：{e}") from e
        except TypeError as e:
            # 字段类型不符 / 多余字段 / 缺失必填参数，统一带上单元下标
            raise TypeError(f"experiments[{i}] {e}") from e

    return configs


def load_experiment_configs(yaml_path: Union[str, Path]) -> list[ExperimentConfig]:
    """读取并校验实验配置（YAML 路线）。

    = yaml.safe_load + build_experiment_configs（内存路线共用同一挂载 /
    校验实现，行为与重构前逐字一致）。

    Args:
        yaml_path: YAML 文件路径

    Returns:
        list[ExperimentConfig]: 每个元素 = 一个实验单元的完整参数快照

    Raises:
        FileNotFoundError: 文件不存在
        yaml.YAMLError: yaml 语法错误
        KeyError / TypeError / ValueError: 结构或类型校验失败（错误消息带单元下标）
    """
    path = Path(yaml_path)
    with open(path, "r", encoding="utf-8") as fp:
        raw = yaml.safe_load(fp)

    if not isinstance(raw, dict) or "experiments" not in raw:
        raise KeyError("config 顶层必须为 experiments 键（值为列表）")

    units = raw["experiments"]
    if not isinstance(units, list):
        raise TypeError("experiments 必须为列表")

    return build_experiment_configs(units)


# ---------- retrieval_config 序列化（JSON 快照） ----------

def retrieval_config_snapshot(retrieval_config: dict) -> dict:
    """把含 dataclass 挂载项的 retrieval_config 展开为 JSON 可序列化的纯 dict。

    - "name" 键原样保留；
    - 已挂载的算法 Config（dataclass 实例）用 asdict 展开为子 dict；
    - 其余普通键值原样保留（如未挂载的 no_retrieval 只有 {"name": ...}，
      以及可选的 checkpoint 锁定键）。
    """
    snapshot = {}
    for key, value in retrieval_config.items():
        if isinstance(value, type) is False and hasattr(value, "__dataclass_fields__"):
            snapshot[key] = asdict(value)
        else:
            snapshot[key] = value
    return snapshot


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("用法: python config_loader.py <test_config.yaml>")
        sys.exit(1)
    configs = load_experiment_configs(sys.argv[1])
    print(f"加载成功：{len(configs)} 个实验单元")
    for i, cfg in enumerate(configs):
        dc, cc, rc, ec = cfg.data_config, cfg.chronos_config, cfg.retrieval_config, cfg.evaluation_config
        rc_name = rc.name if hasattr(rc, "name") else rc["name"]
        print(f"  [{i}] dataset={dc.name}, C={dc.max_history}, "
              f"retrieval={rc_name}, model={cc.model_id}, "
              f"sampling_seed={cc.sampling_seed}, quantiles={len(ec.quantiles)} 个分位点")
