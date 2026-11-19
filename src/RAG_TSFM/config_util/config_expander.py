"""config_expander.py — 实验单元的网格扫参展开工具（纯内存，不落盘）。

解决什么
========
YAML 路线写长 config 的重复劳动：同构单元只在少数检索参数上不同，
却要整段复制 data / chronos / evaluation。本工具把"公共模板 + 待扫
参数网格"在内存中展开为实验单元列表，直接喂给 ExperimentManager：

    from RAG_TSFM.config_util import (
        build_experiment_configs, expand_naive_raf, NAIVE_RAF_BASE,
    )

    units = (
        expand_naive_raf(NAIVE_RAF_BASE, NAIVE_RAF_GRID, RESULT_PATTERN)
        + expand_naive_raf(NAIVE_RAF_BASE, NAIVE_RAF_GRID_ETTH1, ...)
    )                                    # 多网格 / 多数据集：列表拼接即合并
    configs = build_experiment_configs(units)
    ExperimentManager(configs, manager_config=ManagerConfig(...)).run()

设计约定
========
1. 待展开网格【定义在代码内】（本模块下方的 NAIVE_RAF_GRID 等常量，
   或调用方自备 dict）——不从 YAML / 命令行等外部渠道读取；
2. 一次展开只面向一种检索算法（格式完全同构）；跨算法 / 跨数据集的
   组合由多次调用的列表拼接完成，不做同步展开；
3. 不保存任何中间文件：展开结果是内存中的单元 dict 列表（结构与
   YAML 的 experiments 列表项一致），可直接 print(json.dumps(...))
   检视，或交给 build_experiment_configs 挂载校验成 ExperimentConfig；
4. 校验零分叉：build_experiment_configs 是 load_experiment_configs
   的内部实现（YAML 路线 = 解析 + 同一函数），错误消息 / dataclass
   挂载 / fail-loud 口径逐字一致——展开单元与手写 YAML 单元走完全
   相同的验关卡；
5. 本模块只用标准库（torch-free）：展开阶段不需要 torch；挂载阶段
   是否触发 torch 由 build_experiment_configs 按算法名自行决定。

展开语义
========
- 网格 {"step_size": [1, 8], "top_n": [1, 2]} 做笛卡尔积（itertools.
  product，键按 dict 序、末键变化最快）→ 4 个组合；
- 组合值【覆盖】模板 retrieval_config.<算法> 子段的同名字段：模板
  子段 = 固定部分（如 batch_size / embed_batch_size），网格 = 扫动
  部分；模板缺失的字段报错由算法 Config dataclass 兜底（fail-loud）；
- rc_grid 展开 retrieval_config 顶层自由键（retrieval_metrics /
  checkpoint 等），与 algo_grid 一起参与同一笛卡尔积；
- result_path_pattern 用 {键名} 占位，以合并后的组合值填充
  （str.format_map 语义）；产出后做全列表 result_path 去重校验——
  重复 = 多单元写同一结果文件（skip_existing 语义下静默漏跑），
  视为配置错误直接 ValueError。
"""

from copy import deepcopy as _deepcopy
from itertools import product
from typing import Callable

# ---------------------------------------------------------------------------
# 通用核心（与算法无关；算法包装见下方）
# ---------------------------------------------------------------------------

def _cartesian(grid: dict) -> list[dict]:
    """{键: [值...]} → 逐键笛卡尔积的组合列表（键序稳定、末键最快）。

    空 grid → [{}]（单组合，仅做模板覆写）。每个值必须是非空列表：
    单值写 "step_size": 8 是常见笔误（漏方括号），当场报错而不是
    静默把 8 当成可迭代对象展开。
    """
    if not grid:
        return [{}]
    for key, values in grid.items():
        if not isinstance(values, list):
            raise TypeError(
                f"网格 '{key}' 的取值必须是列表（待扫参数集合），"
                f"实际 {type(values).__name__}——单值请写成 [{values!r}]"
            )
        if len(values) == 0:
            raise ValueError(f"网格 '{key}' 的取值列表为空（无可展开值）")
    keys = list(grid)
    return [
        dict(zip(keys, combo))
        for combo in product(*(grid[k] for k in keys))
    ]


def _merged_combos(algo_grid: dict | None, rc_grid: dict | None, data_grid: dict | None) -> list[dict]:
    """algo_grid / rc_grid / data_grid 的联合笛卡尔积（单组合 dict，键不允许跨网格冲突）。

    data_grid 扫 data_config 顶层字段（如 split_method / split_seed），
    取值合法性与段可行性由 DataConfig 校验与划分器 fail-loud 把关。
    """
    merged_grid: dict = {}
    grids = (("algo_grid", algo_grid), ("rc_grid", rc_grid), ("data_grid", data_grid))
    seen: dict[str, str] = {}
    for grid_name, grid in grids:
        if not grid:
            continue
        for key, values in grid.items():
            if key == "name" and grid_name != "data_grid":
                raise ValueError(
                    f"{grid_name} 不允许扫 'name'（算法身份键，由包装函数固定）"
                )
            if key in seen:
                raise ValueError(
                    f"{grid_name} 与 {seen[key]} 存在冲突键 '{key}'"
                    f"（同一键只允许出现在一个网格中）"
                )
            seen[key] = grid_name
            merged_grid[key] = values
    return _cartesian(merged_grid)


def expand_units(
    base: dict,
    algo_name: str,
    algo_grid: dict | None = None,
    rc_grid: dict | None = None,
    data_grid: dict | None = None,
    result_path_pattern: str | Callable[[dict], str] = "./results/expanded.json",
) -> list[dict]:
    """展开核心：模板单元 + 联合网格 → 实验单元 dict 列表。

    Args:
        base: 完整模板单元（含 data_config / chronos_config /
            evaluation_config / result_path / retrieval_config）。
            retrieval_config.name 必须等于 algo_name（防模板与目标算法
            错配）；其算法子段提供网格未覆盖字段的固定值；除 name 与
            算法子段外的键（retrieval_metrics / checkpoint 等）原样
            保留进每个产出单元（可被 rc_grid 覆盖）。
            data_config 为模板固定值，可被 data_grid 覆盖同名字段。
        algo_name: 目标检索算法名（retrieval_config.name 的取值）。
        algo_grid: 算法 Config 子段的待扫参数 {字段: [值...]}，None = 不扫。
        rc_grid: retrieval_config 顶层自由键的待扫参数，None = 不扫。
        data_grid: data_config 顶层字段的待扫参数（如
            {"split_method": ["series", "temporal"]}），None = 不扫。
        result_path_pattern: 结果路径模板。str 时按 {键} 占位以组合值
            填充（format_map 语义；三个网格的键均可引用）；也接受
            (组合 dict) -> str 的函数（复杂命名 / 非扫参数入名的场景）。

    Returns:
        list[dict]: 与 YAML experiments 列表项同构的单元列表；
        模板 base 不被修改（深拷贝后覆写）。

    Raises:
        TypeError / ValueError / KeyError: 模板结构错、网格格式错、
        跨网格键冲突、result_path 填充缺键或重复——全部 fail-loud。
    """
    if not isinstance(base, dict) or "retrieval_config" not in base:
        raise KeyError("base 模板必须为含 retrieval_config 段的完整实验单元")

    template_rc = base["retrieval_config"]
    if not isinstance(template_rc, dict) or template_rc.get("name") != algo_name:
        actual = template_rc.get("name") if isinstance(template_rc, dict) else None
        raise ValueError(
            f"base.retrieval_config.name 应为 '{algo_name}'（目标算法），"
            f"实际 {actual!r}——模板与展开算法错配"
        )

    # 模板自由键：retrieval_config 里除 name / 算法子段外的键
    template_free = {
        k: v for k, v in template_rc.items()
        if k not in (algo_name, "name")
    }
    # 模板算法子段（固定部分；无子段的哨兵算法允许缺失 = 空 dict）
    template_algo = template_rc.get(algo_name, {})
    if not isinstance(template_algo, dict):
        raise TypeError(
            f"base.retrieval_config.{algo_name} 应为 dict（算法子段固定值），"
            f"实际 {type(template_algo).__name__}"
        )

    units = []
    paths = []
    for combo in _merged_combos(algo_grid, rc_grid, data_grid):
        # 组合按归属拆回：算法子段字段 / rc 顶层自由键 / data_config 字段
        algo_combo = {k: v for k, v in combo.items() if k in (algo_grid or {})}
        data_combo = {k: v for k, v in combo.items() if k in (data_grid or {})}
        free_combo = {k: v for k, v in combo.items() if k not in algo_combo and k not in data_combo}

        if callable(result_path_pattern):
            result_path = result_path_pattern(dict(combo))
        else:
            try:
                result_path = result_path_pattern.format_map(combo)
            except KeyError as e:
                raise KeyError(
                    f"result_path 模板 {result_path_pattern!r} 引用了网格外的"
                    f"键 {e}（可扫的键：{sorted(combo)}）"
                ) from e
        paths.append(result_path)

        new_rc = {
            "name": algo_name,
            **{**template_free, **free_combo},
            algo_name: {**template_algo, **algo_combo},
        }
        unit = _deepcopy(base)
        unit["retrieval_config"] = new_rc
        if data_combo:
            unit["data_config"] = {**unit.get("data_config", {}), **data_combo}
        unit["result_path"] = result_path
        units.append(unit)

    if len(set(paths)) != len(paths):
        dup = sorted({p for p in paths if paths.count(p) > 1})
        raise ValueError(
            f"展开后 result_path 出现重复 {dup}——多单元将写同一结果文件"
            f"（skip_existing 语义下静默漏跑）。请在路径模板中加入扫动"
            f"参数（如 {{step_size}} / {{top_n}} / {{checkpoint}}）"
        )
    return units


# ---------------------------------------------------------------------------
# 算法专用包装（每个算法一个入口，签名即该算法 config 格式的自文档）
# 跨算法 / 跨数据集组合 = 多次调用的列表拼接，不做同步展开
# ---------------------------------------------------------------------------

def expand_naive_raf(base, algo_grid=None, rc_grid=None, data_grid=None, result_path_pattern="./results/naive_raf.json"):
    """展开 naive_raf 单元（Fixed Retrieval）。

    algo_grid 常用键：top_n / step_size / batch_size / embed_batch_size
    （NaiveRAFConfig 字段；无权重算法，rc_grid 一般只放 retrieval_metrics）；
    data_grid 常用键：split_method（划分口径对比实验的核心扫参位）。
    """
    return expand_units(base, "naive_raf", algo_grid, rc_grid, data_grid, result_path_pattern)


def expand_window_encoder(base, algo_grid=None, rc_grid=None, data_grid=None, result_path_pattern="./results/window_encoder.json"):
    """展开 window_encoder 单元（Learned Retrieval）。

    algo_grid 键 = WindowEncoderConfig 字段，其中 input_dim / embed_dim /
    depth / kernel_size 是【身份字段】——改任何一个 = 需要另一份已训练
    权重，扫它们必须配套 rc_grid 里扫 checkpoint（否则解析不到对应
    权重直接 ERROR，fail-loud 不静默）。运行时字段 top_n / step_size /
    batch_size / embed_batch_size 随意扫。rc_grid 常用键：
    checkpoint（如 ["run-1", "run-2"] 锁定不同训练轮次）。
    """
    return expand_units(base, "window_encoder", algo_grid, rc_grid, data_grid, result_path_pattern)


def expand_random_retrieval(base, algo_grid=None, rc_grid=None, data_grid=None, result_path_pattern="./results/random_retrieval.json"):
    """展开 random_retrieval 单元（随机基线，无权重）。

    algo_grid 常用键：top_n / step_size / seed（全部运行时字段，扫参自由）。
    """
    return expand_units(base, "random_retrieval", algo_grid, rc_grid, data_grid, result_path_pattern)


def expand_no_retrieval(base, rc_grid=None, data_grid=None, result_path_pattern="./results/baseline.json"):
    """展开 no_retrieval 哨兵单元（baseline；无算法子段，algo_grid 不可用）。

    模板 retrieval_config 只需 {name: no_retrieval}（+ 可选自由键）；
    rc_grid 可扫 retrieval_metrics 等顶层键；data_grid 可扫 split_method。
    """
    return expand_units(base, "no_retrieval", None, rc_grid, data_grid, result_path_pattern)


# ---------------------------------------------------------------------------
# 待展开网格与模板（实验者直接改这里：参数在代码内定义，不从外部读取）
# ---------------------------------------------------------------------------
# 模板 = 单元的公共固定段（与 etth_retrieval_metrics.yaml 单元 1 同口径，
# 可按需改成 monash 等其它数据集；多数据集 = 复制改字段后多次调用拼接）。

NAIVE_RAF_BASE = {
    "data_config": {
        "name": "ETTh",
        "hf_repo": "autogluon/chronos_datasets_extra",
        "split_seed": 42,
        "split_ratios": [0.7, 0.1, 0.2],
        "offset": -20,
        "prediction_length": 20,
        "num_rolls": 1,
        "max_history": 50,
        "distance": 20,
    },
    "chronos_config": {
        "model_id": "amazon/chronos-t5-base",
        "sampling_seed": 42,
        "num_samples": 20,
        "temperature": 0.001,
        "top_k": 50,
        "top_p": 1.0,
    },
    "retrieval_config": {
        "name": "naive_raf",
        "naive_raf": {          # 固定部分；网格键会覆盖同名字段
            "top_n": 1,
            "step_size": 8,
            "batch_size": 10,
            "embed_batch_size": 256,
        },
    },
    "evaluation_config": {
        "metrics": ["ase", "wql"],
        "quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        "batch_size": 300,
    },
    "result_path": "./results/naive_etth.json",   # 占位值，会被模式覆写
}

# 网格 = 扫动参数（值一律写列表；None / 缺省 = 该参数用模板固定值）
NAIVE_RAF_GRID = {
    "step_size": [1, 8],
    # "top_n": [1, 2],
}

NAIVE_RAF_RESULT_PATTERN = "./results/naive_etth_step{step_size}.json"


if __name__ == "__main__":
    # 展开自检（纯内存，不写任何文件）：打印产出单元供人肉核对
    import json

    units = expand_naive_raf(NAIVE_RAF_BASE, NAIVE_RAF_GRID, None, None, NAIVE_RAF_RESULT_PATTERN)
    print(f"展开出 {len(units)} 个单元（网格：{NAIVE_RAF_GRID}）")
    for i, unit in enumerate(units):
        rc = unit["retrieval_config"]
        print(f"  [{i}] {unit['result_path']}  "
              f"naive_raf={ {k: v for k, v in rc['naive_raf'].items() if k != 'name'} }")
    print("\n完整单元示例（第 0 个）：")
    print(json.dumps(units[0], ensure_ascii=False, indent=2))
    print("\n接入实验管理器：")
    print("  configs = build_experiment_configs(units)")
    print("  ExperimentManager(configs, manager_config=ManagerConfig(skip_existing=True)).run()")
