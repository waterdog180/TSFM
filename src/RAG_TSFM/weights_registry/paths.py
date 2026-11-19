"""paths.py — run-N 编号目录管理。

顺序的权威来源是目录名里的编号，不是文件系统 mtime——
备份/恢复/rsync/cp 都可能扰动 mtime，编号则完全免疫。
编号从 0 起、单调递增、与旧体系 chronos_training/train.py 的
get_next_path("run", ...) 产物（run-0, run-1, ...）同构。
"""

import re
from pathlib import Path

# 只承认形如 run-<非负整数> 的目录；其余目录（临时目录、隐藏目录等）一概不可见
RUN_DIR_PATTERN = re.compile(r"^run-(\d+)$")


def run_number(run_dir: Path | str) -> int:
    """从目录名解析编号；名字不合法抛 ValueError。"""
    name = Path(run_dir).name
    m = RUN_DIR_PATTERN.match(name)
    if m is None:
        raise ValueError(f"目录名不是合法 run-N 形式: {run_dir}")
    return int(m.group(1))


def list_run_dirs(namespace_dir: Path | str) -> list[tuple[int, Path]]:
    """扫描命名空间目录下所有 run-N 目录，返回 [(编号, 路径)]，按编号升序。

    目录不存在 → 返回空列表（0 个 run 是合法状态，由调用方决定是报错还是训练）。
    """
    namespace_dir = Path(namespace_dir)
    if not namespace_dir.is_dir():
        return []
    items: list[tuple[int, Path]] = []
    for child in namespace_dir.iterdir():
        m = RUN_DIR_PATTERN.match(child.name)
        if m and child.is_dir():
            items.append((int(m.group(1)), child))
    items.sort()
    return items


def get_next_run_dir(namespace_dir: Path | str) -> Path:
    """返回下一个可用的 run-N 目录路径（只计算，不创建）。

    编号 = 现有最大编号 + 1；目录为空时从 run-0 开始。
    调用方（训练脚本）创建目录后必须最终写入 manifest 才算"注册"。
    """
    existing = list_run_dirs(namespace_dir)
    next_n = existing[-1][0] + 1 if existing else 0
    return Path(namespace_dir) / f"run-{next_n}"
