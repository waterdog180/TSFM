# src/retrieval/windows.py
"""
windows.py —— 共享窗口口径：切片枚举与命中还原（全算法公共协议）
================================================================

【功能边界】
  做：三类窗口口径的统一定义——
      1. 库窗口枚举：训练库候选窗口的引用集合（(series_idx, start)）；
      2. 测试查询枚举：每条测试序列的 查询上下文 / 真值 / insample / roll 序号；
      3. 命中还原：按引用从原始长序列现切窗口内容（引用式存储的还原侧）。
  不做：向量化与相似度（算法子包职责）、拼接（assemble.py）、
        数据加载（run_unit 传参进来）、max_test 截断（run_unit 侧）。

【要点提示】
  - 库窗口引用 = (series_idx, window_start)：窗口内容不保存，命中后现还原
    （引用式存储协议）；枚举口径与还原口径必须逐字一致；
  - 窗口几何双轨：enumerate / restore 接收检索窗口几何（行文记 Cr/Hr =
    RetrievalConfig.context_length / prediction_length，经管线注入）；
    iter_test_windows 接收待预测任务几何（C/H = DataConfig）——两套口径
    互不混用；
  - 相似度嵌入口径（仅向量型算法消费）：库窗口取"前缀 Cr 段"参与检索
    （镜像原仓库 naive_raf：segment_values = target[i:i+Cr]），命中交付才切
    全窗 Cr+Hr——相似的过去参与检索，其真实未来只在拼接时交付；
  - 库滑窗步长 step_size 由各算法自己的配置携带（镜像原仓库），本模块只作
    参数接收，不做全局默认值；
  - max_test 不在本层：测试枚举保持惰性，截断由消费方（run_unit）执行。
"""

import logging
from typing import Iterator

logger = logging.getLogger(__name__)

# 库窗口引用：(series_idx, window_start) 二元组——窗口的唯一定位信息。
# 全链路（枚举 → 库存储 → 检索命中 → 还原）统一用该引用形态。
WindowRef = tuple[int, int]


def enumerate_library_windows(
    train_seqs, context_length: int, prediction_length: int, step_size: int,
) -> list[WindowRef]:
    """库窗口宇宙枚举（共享口径，向量型与非向量算法共用）。

    入参 context_length / prediction_length 为检索窗口几何（Cr/Hr）：
    起点 start 满足 start + Cr + Hr <= len(seq)（完整容纳上下文段+未来段，
    天然跳过过短序列）；滑窗步长 step_size 由算法配置携带。
    step_size < 1 直接报错（fail-loud，不带病建库）。
    """
    if step_size < 1:
        raise ValueError(f"step_size 应 >= 1，实际 {step_size}")
    refs: list[WindowRef] = []
    for series_idx, seq in enumerate(train_seqs):
        n = len(seq)
        for start in range(0, n - context_length - prediction_length + 1, step_size):
            refs.append((series_idx, start))
    return refs


def restore_window(
    train_seqs, ref: WindowRef, context_length: int, prediction_length: int,
):
    """按引用还原完整库窗口（Cr+Hr）——只在检索命中后调用，现切现用。

    入参 context_length / prediction_length 为检索窗口几何（Cr/Hr），
    还原口径与枚举口径逐字一致：命中什么引用，就还原什么窗口。
    返回原始尺度的 ndarray 视图（真实尺度，未归一化）。
    """
    series_idx, start = ref
    return train_seqs[series_idx][start: start + context_length + prediction_length]


def test_window_positions(
    n: int, context_length: int, prediction_length: int,
    num_rolls: int = 1, distance: int | None = None,
) -> list[tuple[int, int]]:
    """测试切片位置枚举（纯函数——划分期排除集与 iter_test_windows 共享的
    单一口径来源，TODO F 决断 9：窗口位置算术只此一处，防两处漂移）。

    返回 [(roll, end), ...]（roll 升序）：roll 锚点 end = n − roll·distance
    （本窗真值终点，不含）；向前放不下整窗（end − H − C < 0）即止。
    distance 缺省 = prediction_length（gluonts 缺省行为，相邻窗口真值
    互不重叠）。iter_test_windows 的切片内容由此派生（行为保持不变）。
    """
    if num_rolls < 1:
        raise ValueError(f"num_rolls 应 >= 1，实际 {num_rolls}")
    if distance is None:
        distance = prediction_length
    if distance < 1:
        raise ValueError(f"distance 应 >= 1，实际 {distance}")
    positions: list[tuple[int, int]] = []
    for roll in range(num_rolls):
        end = n - roll * distance
        if end - prediction_length - context_length < 0:
            break
        positions.append((roll, end))
    return positions


def iter_test_windows(
    test_seqs, context_length: int, prediction_length: int,
    num_rolls: int = 1, distance: int | None = None,
) -> Iterator[tuple]:
    """测试切片枚举（惰性生成器，现切现用；阶段二查询收集与阶段三组装共享）。

    每条测试序列产出 num_rolls 个测试切片：窗口 roll（0 起）锚点 = 序列
    末尾前移 roll·distance——
      真值       = [n−(roll+1)·d, n−roll·d)（真实尺度）；
      查询上下文 = 该锚点之前的 C 个点；
      insample   = 预测起点之前的最后 C 个点（真实尺度，MASE 缩放项；
                   决断 2026-11-26 镜像原仓库 max_history=C 截断——
                   gluonts splitter 实例 past 即模型上下文，与查询窗口
                   同区段，MASE seasonal_error 只看这段截断历史）。
    distance 缺省 = prediction_length（gluonts 缺省行为：generate_instances
    不传 distance 时默认 = prediction_length）——相邻窗口真值互不重叠；
    distance < H 为上游合法口径（真值重叠、切片间相关），INFO 提示一次。
    num_rolls=1 退化为论文单窗口径（末窗，与历史实现逐位一致）。
    长度不足 C+H 的序列跳过并记日志；向前放不下整窗即止（短序列产出
    少于 num_rolls 个切片）。max_test 上限由消费方（run_unit）在流上截断。

    【口径来源】两上游所有 config 恒 num_rolls=1（RAF benchmark yaml /
    chronos-forecasting evaluate.py），distance 在 RAF 侧恒 20 且从未生效；
    多窗（num_rolls>1）为重构引入的诊断扩展口径（决断 2026-11-23）。
    """
    if num_rolls < 1:
        raise ValueError(f"num_rolls 应 >= 1，实际 {num_rolls}")
    if distance is None:
        distance = prediction_length
    if distance < 1:
        raise ValueError(f"distance 应 >= 1，实际 {distance}")
    if distance < prediction_length:
        logger.info(
            f"distance={distance} < H={prediction_length}：相邻窗口真值重叠"
            f"（上游 gluonts 合法口径；切片间相关，聚合 SE 被低估）"
        )
    for series_idx, seq in enumerate(test_seqs):
        n = len(seq)
        if n < context_length + prediction_length:
            logger.warning(f"测试序列 {series_idx} 长度不足 C+H，跳过")
            continue
        # 位置算术单一来源（test_window_positions）——切片内容由此派生
        for roll, end in test_window_positions(
                n, context_length, prediction_length, num_rolls, distance):
            yield (series_idx, roll,
                   seq[end - prediction_length - context_length: end - prediction_length],
                   seq[end - prediction_length: end],
                   seq[end - prediction_length - context_length: end - prediction_length])
