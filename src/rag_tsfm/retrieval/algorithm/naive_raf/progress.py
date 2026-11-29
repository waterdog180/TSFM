# src/rag_tsfm/retrieval/algorithm/naive_raf/progress.py
"""
naive_raf/progress.py —— 分块检索的控制台进度行（仅 log 行为，零业务介入）
==========================================================================

【设计边界（考察决断 2026-11-28，用户授权"可删改 log 优化需求"）】
  - 形态松弛：多卡 spawn 下每个 worker 是独立进程、共享同一终端，第三方库
    （HF datasets 等）还会绕过 logging 裸写 stderr——常驻光标进度条（ANSI
    多行区域 + "其它日志在条上方"）需要接管全部终端写入，属类 curses 终端
    UI 工程，超出"尽可能简单、非 log 行为 0 改动"的边界。故退化为**进度
    行**：沿用原 %500 块的输出节奏，每行 = 条形字符 + 已用时间 + 预计剩余
    （最近一块耗时 × 剩余块数，用户指定口径）。行式输出与现有日志同构，
    多进程交错天然安全，复制粘贴日志不失真。
  - 介入面：仅 resolve_hits 的 create / block_done / finish 三个调用点；
    block_done 内的时间戳读取为纯观察（不改任何数值与控制流）。
    no_retrieval 路径不经过 resolve_hits，零改动。
  - 降级：stderr 非 tty（重定向/管道）或 RAF_PROGRESS_LINES=0 时退回原
    日志文本（逐字一致），保证历史行为零差异。
  - 标签：pipeline 实例设备（如 cuda:3）——单元级归属由 manager 的
    "[设备][序号] 开始实验"行紧邻其上，无需把单元身份穿透到算法层。
"""

import logging
import os
import sys
import time

_BAR_WIDTH = 20        # 条形字符宽度
_REPORT_EVERY = 500    # 输出节奏：沿用原 %500 块口径（想更密可调小）


def _fmt_seconds(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class _Disabled:
    """降级态：逐字复刻原 %500 日志，行为与历史零差异。"""

    def __init__(self, logger):
        self._logger = logger

    def block_done(self, done_blocks: int, n_blocks: int) -> None:
        if done_blocks % _REPORT_EVERY == 0:
            self._logger.info(f"naive_raf 检索进度: 块 {done_blocks}/{n_blocks}")

    def finish(self) -> None:
        pass


class ChunkedProgress:
    """启用态：块完成观察（纯时间戳读取）+ %500 节奏的富化进度行。"""

    def __init__(self, logger: logging.Logger, label: str):
        self._logger = logger
        self._label = label
        self._start = time.monotonic()
        self._last_t = self._start
        self._last_block_dt = 0.0
        self._done = 0
        self._total = 0

    @classmethod
    def create(cls, logger: logging.Logger, label: str):
        """工厂：非 tty / 显式关闭 → 降级单例（原日志逐字复刻）。"""
        if os.environ.get("RAF_PROGRESS_LINES") == "0" or not sys.stderr.isatty():
            return _Disabled(logger)
        return cls(logger, label)

    def block_done(self, done_blocks: int, n_blocks: int) -> None:
        now = time.monotonic()
        self._last_block_dt = now - self._last_t
        self._last_t = now
        self._done, self._total = done_blocks, n_blocks
        if done_blocks % _REPORT_EVERY:
            return
        filled = round(_BAR_WIDTH * done_blocks / n_blocks)
        bar = "█" * filled + "░" * (_BAR_WIDTH - filled)
        eta = self._last_block_dt * (n_blocks - done_blocks)
        self._logger.info(
            f"naive_raf 检索进度: [{self._label}] {bar} "
            f"{done_blocks}/{n_blocks} ({done_blocks / n_blocks:.1%}) | "
            f"已用 {_fmt_seconds(now - self._start)} | "
            f"剩余≈{_fmt_seconds(eta)} (最近块 {self._last_block_dt * 1000:.0f}ms)"
        )

    def finish(self) -> None:
        if not self._total:
            return
        elapsed = time.monotonic() - self._start
        self._logger.info(
            f"naive_raf 检索进度: [{self._label}] {'█' * _BAR_WIDTH} "
            f"{self._done}/{self._total} (100%) | 总耗时 {_fmt_seconds(elapsed)}"
        )
