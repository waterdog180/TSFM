"""primitives.py — 通用类型校验原语（叶子模块，谁都可以 import）。

从 config_loader 抽出的公共校验函数。算法模块的 Config dataclass
（决策①：Config 随算法模块走）与 config_loader 都使用同一套校验，
保证"不补默认值、类型不符即报错"的口径全项目一致。

本模块不 import 任何项目内模块，杜绝循环导入。
"""

from typing import Any


def _type_names(types: Any) -> str:
    """把单个类型或类型元组归一化为可读名字，如 (int, float) -> 'int/float'。"""
    if isinstance(types, tuple):
        return "/".join(t.__name__ for t in types)
    return types.__name__


def _check(label: str, value: Any, expected: Any) -> None:
    if not isinstance(value, expected):
        raise TypeError(f"{label} 应为 {_type_names(expected)}，实际为 {type(value).__name__}")


def _check_list_of(label: str, value: Any, elem: Any) -> None:
    _check(label, value, list)
    for i, item in enumerate(value):
        if not isinstance(item, elem):
            raise TypeError(f"{label}[{i}] 应为 {_type_names(elem)}，实际为 {type(item).__name__}")


def _check_positive(label: str, value: int) -> None:
    _check(label, value, int)
    if value <= 0:
        raise ValueError(f"{label} 应为正整数，实际 {value}")


def _check_non_negative(label: str, value: int) -> None:
    _check(label, value, int)
    if value < 0:
        raise ValueError(f"{label} 应为非负整数，实际 {value}")
