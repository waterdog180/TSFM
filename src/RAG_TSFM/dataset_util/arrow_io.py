"""arrow_io.py — Chronos 微调数据（arrow）写入，新体系侧的独立副本。

与根目录 data_utils.convert_to_arrow 逐字同实现（gluonts ArrowWriter，
lz4 压缩，默认起点 2000-01-01）；复制进包的原因：新体系（包内 import）
不应依赖根目录平铺模块，而旧脚本 data_utils.py 属于旧体系、保持不动。
两者产物完全兼容（同一 ArrowWriter / 同一 schema）。
"""

from pathlib import Path
from typing import List, Optional, Union

import numpy as np
from gluonts.dataset.arrow import ArrowWriter


def convert_to_arrow(
    path: Union[str, Path],
    time_series: Union[List[np.ndarray], np.ndarray],
    start_times: Optional[Union[List[np.datetime64], np.ndarray]] = None,
    compression: str = "lz4",
):
    if start_times is None:
        # Set an arbitrary start time
        start_times = [np.datetime64("2000-01-01 00:00", "s")] * len(time_series)

    assert len(time_series) == len(start_times)

    dataset = [
        {"start": start, "target": ts} for ts, start in zip(time_series, start_times)
    ]
    ArrowWriter(compression=compression).write_to_file(
        dataset,
        path=path,
    )
