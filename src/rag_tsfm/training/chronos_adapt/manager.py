# src/rag_tsfm/training/chronos_adapt/manager.py
"""
manager.py —— 微调执行器（多卡进程拓扑的批量编排；镜像 TrainingManager）
========================================================================

【拓扑（与 training/manager 同源，逐段镜像）】判重预筛（meta 身份演进
  兼容比对）→ 每设备一个 spawn ProcessPoolExecutor(max_workers=1) →
  动态分发（完成 ack 即领下一作业）→ 失败隔离（BrokenProcessPool/作业
  异常不中断其他 worker）→ 汇总 + 产物核对 fail-loud。

【与 TrainingManager 的差异（仅作业体与身份来源）】
  - 作业体 = chronos_adapt.trainer.finetune_one(FinetuneConfig)（自含
    数据加载/样本流/训练/落盘）；数据缓存为进程本地按宇宙键（同设备
    顺序作业共享一次加载）；
  - 身份 = FinetuneConfig asdict（meta_identity 通用）+ identity_compatible
    演进容忍（encoder_hparams 两侧皆空 dict，逐键精确自动成立）；
  - 设备/checkpoints_root 为执行资源，不进作业身份。
"""

import logging
import multiprocessing
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from rag_tsfm.training.checkpoint_store import (
    CHECKPOINT_FILENAME, identity_compatible, read_meta)
from rag_tsfm.training.chronos_adapt.store import finetune_rel_path

logger = logging.getLogger(__name__)

def _resolve_devices(devices) -> list:
    """设备解析与 fail-loud 校验（复制而非 import——training 包内两栈
    解耦，与 training/manager._resolve_devices 同口径；2026-12-04 正式
    运行事故修复：list("cuda:0,cuda:1") 按字符展开成 24 个单字符设备，
    必须先按逗号切分）。"""
    if isinstance(devices, str):
        devices = [d.strip() for d in devices.split(",") if d.strip()]
    devices = list(devices)
    if not devices:
        raise ValueError("设备列表为空（--devices 至少一个设备）")
    seen = set()
    for d in devices:
        if not isinstance(d, str) or not (
                d == "cpu" or d == "cuda"
                or (d.startswith("cuda:") and d[5:].isdigit())):
            raise ValueError(
                f"非法设备标识 {d!r}（应为 cpu / cuda / cuda:N——检查 "
                f"--devices 分隔符与原始串）")
        if d in seen:
            raise ValueError(f"设备重复配置: {d}（同一卡默认单 worker）")
        seen.add(d)
    cuda_ids = [d for d in devices if d.startswith("cuda")]
    if cuda_ids:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA 不可用，无法绑定设备: {cuda_ids}")
        count = torch.cuda.device_count()
        for d in cuda_ids:
            if ":" in d and int(d.split(":", 1)[1]) >= count:
                raise RuntimeError(f"设备不存在: {d}（可见设备数 {count}）")
    return devices


_WORKER: dict = {}


def _worker_init(device: str, checkpoints_root: str) -> None:
    """spawn worker 入口：绑定设备 + 进程本地资源（镜像 TrainingManager
    的 _worker_init；训练域无 pipeline 缓存与 L2 代理）。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    _WORKER["device"] = device
    _WORKER["checkpoints_root"] = checkpoints_root
    _WORKER["datasets"] = {}       # L1：进程本地数据缓存（键 = 宇宙 DataConfig 元组）
    logger.info(f"微调 worker 启动: 绑定设备 {device}")


def _worker_universe_key(config):
    dc = config.universe[0]
    return (dc.dataset_name, dc.hf_repo, dc.freq, dc.split_method,
            tuple(dc.split_ratios), dc.split_seed)


def _worker_get_train_seqs(config):
    """数据获取（L1 进程本地缓存 → load_data；同设备顺序作业共享一次加载）。"""
    from rag_tsfm.data.data_loader import load_data
    key = _worker_universe_key(config)
    cache = _WORKER["datasets"]
    if key not in cache:
        dc = config.universe[0]
        logger.info(f"[{_WORKER['device']}] 数据加载: {dc.hf_repo}/{dc.dataset_name} "
                    f"(split={dc.split_method}, seed={dc.split_seed})")
        cache[key] = load_data(dc)
    return cache[key]


def _worker_finetune(payload) -> tuple:
    """作业执行体：领 FinetuneConfig → 样本流 → 微调 → 落盘 ack。

    失败隔离（镜像 TrainingManager 口径）：任何异常记录 traceback 后以
    ok=False 返回，不中断本 worker 后续领作业（含样本生成/训练阶段 OOM
    ——直接放弃该作业，不设降级/回退路径）。"""
    from rag_tsfm.training.chronos_adapt.trainer import finetune_one
    idx, config = payload
    tag = f"[{_WORKER['device']}][{idx}]"
    try:
        logger.info(
            f"{tag} 开始微调: scheme={config.marker_scheme_id}, "
            f"policy={config.reference_policy}, scope={config.tunable_scope}, "
            f"cells={config.cells}, universe={config.universe[0].dataset_name}")
        result = finetune_one(config, _WORKER["device"],
                              _WORKER["checkpoints_root"])
        logger.info(
            f"{tag} 微调完成 ack: {result['logical_name']} "
            f"(best_epoch={result['best_epoch']}, "
            f"val_ce={result['best_val_ce']:.4f})")
        return (idx, True, result["logical_name"])
    except Exception as e:
        logger.error(
            f"{tag} 微调失败: scheme={config.marker_scheme_id}, "
            f"错误: {type(e).__name__}: {e}", exc_info=True)
        return (idx, False, f"{type(e).__name__}: {e}")


class FinetuneManager:
    """微调执行器：多卡进程拓扑的批量编排（parent 侧纯编排零计算）。"""

    def __init__(self, configs: list, devices: list, checkpoints_root: str):
        self.configs = list(configs)          # 顺序即分发优先序
        self.checkpoints_root = str(checkpoints_root)
        self._devices = _resolve_devices(devices)
        logger.info(
            f"FinetuneManager 初始化: {len(self.configs)} 个微调作业, "
            f"devices={self._devices}, checkpoints_root={self.checkpoints_root}")

    def run(self, skip: bool = True) -> list:
        """批量微调：判重预筛 → 每设备一个 spawn worker → 动态分发 →
        汇总 + 产物核对（fail-loud）。返回成功作业的产物清单。"""
        total = len(self.configs)
        t0 = time.monotonic()
        logger.info(
            f"批量微调开始: 共 {total} 个作业 | 设备 {self._devices} | "
            f"checkpoints_root={self.checkpoints_root} | "
            f"(skip={'开启' if skip else '关闭'})")

        # --- 段 ①：判重预筛（meta 身份演进兼容比对，逐作业一次读取） ----
        pending, skipped = [], 0
        for idx, config in enumerate(self.configs):
            rel = finetune_rel_path(config)
            ckpt_file = Path(self.checkpoints_root) / rel / CHECKPOINT_FILENAME
            if skip and ckpt_file.exists():
                meta = read_meta(self.checkpoints_root, rel)
                from rag_tsfm.training.checkpoint_store import meta_identity
                expected = meta_identity(config, {})
                if not identity_compatible(meta.get("identity"), expected):
                    raise ValueError(
                        f"微调 checkpoint 身份碰撞: {ckpt_file.parent} 已存在"
                        f"**不同配置**的产物（meta 身份 ≠ 当前作业配置，绝不静默"
                        f"覆盖）——不同参数集用 --variant 区分轮次并存，或 "
                        f"--train-seed 换种子轴；确认弃用旧产物才可显式删除旧"
                        f"目录后重试")
                logger.info(
                    f"[{idx}] 跳过已完成微调: {rel}（同身份产物已存在，"
                    f"--force-rerun 可强制重训）")
                skipped += 1
                continue
            pending.append((idx, config))
        if not pending:
            logger.info(
                f"批量微调结束: 共 {total} 个作业 | 完成 0 | 失败 0 | "
                f"跳过 {skipped}（全部判重命中，无需启动 worker）")
            return []

        # --- 段 ②：每设备一个 spawn worker ---------------------------------
        ctx = multiprocessing.get_context("spawn")
        executors = [
            ProcessPoolExecutor(
                max_workers=1,
                mp_context=ctx,
                initializer=_worker_init,
                initargs=(device, self.checkpoints_root),
            )
            for device in self._devices
        ]

        # --- 段 ③：动态分发（worker 完成 ack 即领下一作业） -----------------
        pending_iter = iter(pending)
        inflight: dict = {}
        incomplete: list = []
        succeeded: list = []
        failed: list = []

        def _submit(executor, payload):
            try:
                fut = executor.submit(_worker_finetune, payload)
            except BrokenProcessPool:
                incomplete.append(payload[0])
                logger.error(f"[{payload[0]}] 无法分发（worker 已死亡）: "
                             f"scheme={payload[1].marker_scheme_id}")
                return
            inflight[fut] = (executor, payload)

        try:
            for ex in executors:
                payload = next(pending_iter, None)
                if payload is None:
                    break
                _submit(ex, payload)

            while inflight:
                done, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
                for fut in done:
                    ex, (idx, config) = inflight.pop(fut)
                    try:
                        ridx, ok, info = fut.result()
                    except BrokenProcessPool:
                        incomplete.append(idx)
                        logger.error(f"[{idx}] worker 进程死亡，作业未完成")
                        continue
                    if ok:
                        succeeded.append({"idx": ridx, "logical_name": info})
                    else:
                        failed.append({"idx": ridx, "error": info})
                    payload = next(pending_iter, None)
                    if payload is not None and ex not in inflight.values():
                        _submit(ex, payload)
        finally:
            for ex in executors:
                ex.shutdown(wait=False, cancel_futures=True)

        # --- 段 ④：汇总 + 产物核对 ------------------------------------------
        elapsed = time.monotonic() - t0
        logger.info(
            f"批量微调结束: 共 {total} 个作业 | 完成 {len(succeeded)} | "
            f"失败 {len(failed)} | 跳过 {skipped} | 未完成 {len(incomplete)} | "
            f"耗时 {elapsed:.0f}s")
        for f in failed:
            logger.error(f"作业 [{f['idx']}] 失败: {f['error']}")

        missing = []
        for entry in succeeded:
            rel = entry["logical_name"]
            for fn in (CHECKPOINT_FILENAME, "meta.json"):
                if not (Path(self.checkpoints_root) / rel / fn).exists():
                    missing.append(f"{rel}/{fn}")
        if missing:
            raise FileNotFoundError(
                "微调产物核对失败（落盘声明与实际文件不符，拒绝交付）:\n  "
                + "\n  ".join(missing))
        return succeeded
