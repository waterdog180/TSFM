# src/rag_tsfm/training/manager.py
"""
manager.py —— 训练执行器（TrainingConfig 之上的多卡批量编排层）
================================================================

【定位（决断 2026-11-29，用户拍板）】训练与实验**双 manager 分治**：
  本类编排训练作业（TrainingConfig → checkpoint），experiment.manager
  编排实验单元（UnitConfig → 结果树）——两套身份/判重/产物体系各自
  独立，唯一交接面 = checkpoint 相对逻辑名（实验侧 cnn 算法的
  CnnRafConfig，后续实现时引用）。

【执行拓扑（镜像 experiment.manager，按训练域适配）】
    parent（run()，纯编排零计算）
      ├─ ① 判重预筛（checkpoint meta 身份比对，read_meta 只读不加载权重）：
      │       已存在且身份全等 → 跳过（幂等，--force-rerun 关闭跳过）；
      │       已存在但身份不全等 → 启动期 fail-loud（同目录异配置碰撞，
      │       不带病开跑）；
      ├─ ② 每设备一个 ProcessPoolExecutor(max_workers=1, spawn，
      │       initializer=_worker_init(device, checkpoints_root))
      └─ ③ 动态分发（worker 完成 ack 即领下一作业）→ ④ 汇总
    worker：领作业 → L1 数据缓存（load_data）→ train_one（样本生成/
      标注/训练/唯一落盘点）→ ack (idx, ok, info)

【与 experiment.manager 的实现关系】镜像而非 import——training 不依赖
  experiment 包（两包解耦红线），设备解析等通用小函数在本文件同形复制
  （experiment 侧后续若有改动不自动同步，反之亦然：镜像副本各自的
  演进自由）。

【训练域的适配差异（相对 experiment.manager）】
    - 作业身份 = TrainingConfig asdict + 编码器结构超参（meta_identity）；
      判重 store = checkpoint 分级目录（非结果树）；
    - 资源 = 数据（主存，worker 本地 L1）+ checkpoints root（磁盘产物
      目录）；**无 pipeline**（第 1 档 CNN 不涉 Chronos——实验侧的
      pipeline 显存缓存机制在本域无对应物）；
    - dataset 缓存只做 worker 进程本地 L1（L2 跨 worker 共享层暂不建：
      训练配置量级小（当前 4 个），同数据集至多每设备加载一次，L2 收益
      低于复杂度——残余纪律；训练配置膨胀时再上，届时连同数据键
      _data_key 一起镜像 experiment 的两级形态）；
    - run() 返回成功作业的产物清单（逻辑名）——训练产物逻辑名是下游
      实验配置的输入，需要回传汇总（experiment.manager 无返回值：
      结果落树即终态；此处差异为刻意设计）。

【复现语义】spawn 拓扑、单 worker 单设备绑定与 experiment.manager 同
  构；训练自身确定性由 train_seed 一次性固定（torch 随机源 + 洗牌专属
  RNG）保证——作业在任一设备上训练，同配置产物应一致（跨设备浮点
  归约差异属已知容差，同设备重训承诺逐位一致）。
"""

import logging
import multiprocessing
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import torch

from rag_tsfm.data.data_loader import SPLIT_METHOD_TEMPORAL, load_data

from .checkpoint_store import (
    CHECKPOINT_FILENAME,
    checkpoint_rel_path,
    meta_identity,
    read_meta,
)
from .checkpoint_store import identity_compatible
from .learned_retriever.model_factory import build_window_encoder
from .learned_retriever.train_config import encoder_build_params
from .learned_retriever.train_config import TrainingConfig
from .learned_retriever.train_loop import train_one

logger = logging.getLogger(__name__)


def _resolve_devices(devices) -> list:
    """设备解析与 fail-loud 校验（镜像 experiment.manager._resolve_devices；
    复制而非 import——training 与 experiment 两包解耦）。"""
    devices = list(devices)
    if not devices:
        raise ValueError("设备列表为空")
    seen = set()
    for d in devices:
        if d in seen:
            raise ValueError(f"设备重复配置: {d}（同一卡默认单 worker）")
        seen.add(d)
    cuda_ids = [d for d in devices if d.startswith("cuda")]
    if cuda_ids and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA 不可用，无法绑定设备: {cuda_ids}")
    if cuda_ids:
        count = torch.cuda.device_count()
        for d in cuda_ids:
            if ":" in d:
                idx = int(d.split(":", 1)[1])
                if idx >= count:
                    raise RuntimeError(f"设备不存在: {d}（可见设备数 {count}）")
    return devices


def _data_key(config: TrainingConfig):
    """数据缓存键（镜像 experiment.manager._data_key 窄化口径：只含
    load_data 输出实际依赖的字段；series 划分不消费 C/H，temporal 追加）。"""
    d = config.data
    key = (d.hf_repo, d.dataset_name, d.split_method,
           tuple(d.split_ratios), d.split_seed)
    if d.split_method == SPLIT_METHOD_TEMPORAL:
        key += (d.context_length, d.prediction_length)
    return key


# ---------------------------------------------------------------------------
# worker 进程侧（spawn 子进程执行体；必须模块级以支持 pickle by name）
# ---------------------------------------------------------------------------
_WORKER: dict = {}


def _worker_init(device: str, checkpoints_root: str) -> None:
    """spawn worker 入口：绑定设备 + 进程本地缓存（镜像 experiment 的
    _worker_init，去掉 pipeline 缓存与 L2 代理——训练域无对应资源）。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    _WORKER["device"] = device
    _WORKER["checkpoints_root"] = checkpoints_root
    _WORKER["datasets"] = {}          # L1：进程本地数据缓存（键 = _data_key）
    logger.info(f"训练 worker 启动: 绑定设备 {device}")


def _worker_get_data(config: TrainingConfig):
    """数据获取：L1 进程本地缓存 → load_data（同设备顺序作业共享一次
    加载；跨设备各自加载——L2 共享层暂不建，见模块头适配差异节）。"""
    key = _data_key(config)
    cache = _WORKER["datasets"]
    data = cache.get(key)
    if data is None:
        name = f"{config.data.hf_repo}/{config.data.dataset_name}"
        logger.info(f"[{_WORKER['device']}] 数据缓存未命中，加载: {name} "
                    f"(split_method={config.data.split_method}, "
                    f"seed={config.data.split_seed})")
        data = load_data(config.data)
        cache[key] = data
    else:
        logger.debug(f"[{_WORKER['device']}] 数据缓存命中(L1)")
    return data


def _worker_train(payload) -> tuple:
    """作业执行体：领 TrainingConfig → 数据 → train_one → ack。

    失败隔离（镜像 experiment.manager 口径）：任何异常记录 traceback 后
    以 ok=False 返回，不中断本 worker 后续领作业（含样本生成/标注/训练
    阶段的 OOM——直接放弃该作业，不设降级/回退路径）。"""
    idx, config = payload
    tag = f"[{_WORKER['device']}][{idx}]"
    try:
        logger.info(
            f"{tag} 开始训练: dataset={config.data.dataset_name}, "
            f"C={config.data.context_length}, H={config.data.prediction_length}, "
            f"encoder={config.encoder}, label={config.label_method}")
        data = _worker_get_data(config)
        result = train_one(config, data, _WORKER["device"],
                           _WORKER["checkpoints_root"])
        logger.info(f"{tag} 训练完成 ack: {result.logical_name} "
                    f"(best_epoch={result.best_epoch}, "
                    f"{config.selection_metric}={result.best_metric:.4f})")
        return (idx, True, result.logical_name)
    except Exception as e:
        logger.error(
            f"{tag} 训练失败: dataset={config.data.dataset_name}, "
            f"C={config.data.context_length}, H={config.data.prediction_length}, "
            f"错误: {type(e).__name__}: {e}",
            exc_info=True,
        )
        return (idx, False, f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# TrainingManager —— 训练执行器（parent 侧：纯编排零计算）
# ---------------------------------------------------------------------------
class TrainingManager:
    """训练执行器：多卡进程拓扑的批量训练编排（拓扑镜像 experiment.manager）。

    编排逻辑（run 方法内逐段展开）：
      ① 判重预筛（checkpoint meta 身份比对）→ ② 每设备一个 spawn worker
      → ③ 动态分发（完成 ack 即领下一作业）→ ④ 汇总并返回产物清单。
    """

    def __init__(self, configs: list, devices: list, checkpoints_root: str):
        """保存训练作业列表与执行资源（设备/checkpoint root 均为执行资源，
        不进作业身份——身份在 TrainingConfig 与 checkpoint meta）。"""
        self.configs = list(configs)          # 顺序即分发优先序
        self.checkpoints_root = str(checkpoints_root)
        self._devices = _resolve_devices(devices)
        logger.info(
            f"TrainingManager 初始化: {len(self.configs)} 个训练作业, "
            f"devices={self._devices}, checkpoints_root={self.checkpoints_root}")

    def run(self, skip: bool = True) -> list:
        """批量训练：判重预筛 → 每设备一个 spawn worker → 动态分发 → 汇总。

        返回成功作业的产物清单 list[dict]（idx / logical_name / dataset）；
        失败与跳过经日志汇总（镜像 experiment.manager 的汇总口径）。
        """
        total = len(self.configs)
        t0 = time.monotonic()
        logger.info(
            f"批量训练开始: 共 {total} 个作业 | 设备 {self._devices} | "
            f"checkpoints_root={self.checkpoints_root} | "
            f"(skip={'开启' if skip else '关闭'})")

        # --- 段 ①：判重预筛（checkpoint meta 身份比对，逐作业一次读取） ----
        pending = []
        skipped = 0
        for idx, config in enumerate(self.configs):
            rel = checkpoint_rel_path(config)
            ckpt_file = Path(self.checkpoints_root) / rel / CHECKPOINT_FILENAME
            if skip and ckpt_file.exists():
                meta = read_meta(self.checkpoints_root, rel)
                expected = meta_identity(
                    config, build_window_encoder(
                        config.encoder, **encoder_build_params(config)).hparams())
                if not identity_compatible(meta.get("identity"), expected):
                    raise ValueError(
                        f"checkpoint 身份碰撞: {ckpt_file.parent} 已存在**不同配置**"
                        f"的训练产物（meta 身份 ≠ 当前作业配置，绝不静默覆盖）"
                        f"——不同参数集用 --variant 区分轮次并存（如 "
                        f"--variant large_lr1e4，checkpoint 落独立目录互不干扰），"
                        f"或 --train-seed 换种子轴；确认弃用旧产物才可显式删除"
                        f"旧目录后重试")
                logger.info(
                    f"[{idx}] 跳过已完成训练: {rel}（同身份 checkpoint 已存在，"
                    f"--force-rerun 可强制重训）")
                skipped += 1
                continue
            pending.append((idx, config))
        if not pending:
            logger.info(
                f"批量训练结束: 共 {total} 个作业 | 完成 0 | 失败 0 | "
                f"跳过 {skipped}（全部判重命中，无需启动 worker）")
            return []

        # --- 段 ②：每设备一个 spawn worker -----------------------------------
        # spawn 而非 fork：CUDA 初始化后 fork 损坏 CUDA 上下文（硬约束，
        # 与 experiment.manager 同源）。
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
        executor_device = dict(zip(executors, self._devices))

        # --- 段 ③：动态分发（worker 完成 ack 即领下一作业） -------------------
        pending_iter = iter(pending)
        inflight: dict = {}
        dead_executors: set = set()
        incomplete: list = []
        trained: list = []
        succeeded = failed = 0

        def _submit(executor, payload):
            """向 executor 提交作业；executor 已死亡 → 记未完成并标记。"""
            try:
                fut = executor.submit(_worker_train, payload)
            except BrokenProcessPool:
                dead_executors.add(executor)
                incomplete.append(payload[0])
                logger.error(
                    f"[{payload[0]}] 无法分发（worker 已死亡）: "
                    f"dataset={payload[1].data.dataset_name}")
                return None
            inflight[fut] = (executor, payload)
            return fut

        try:
            # 初始填满：每个 executor（= 每卡）领一个作业
            for ex in executors:
                payload = next(pending_iter, None)
                if payload is None:
                    break
                _submit(ex, payload)

            # 主循环：任一 worker 完成 → 处理 ack → 该 worker 领下一作业
            while inflight:
                done, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
                for fut in done:
                    ex, (idx, config) = inflight.pop(fut)
                    try:
                        ridx, ok, info = fut.result()
                    except BrokenProcessPool:
                        # worker 进程死亡（OOM/段错误）：作业未完成（续跑
                        # 判重兜底——重跑同命令，已落盘作业自动跳过）
                        dead_executors.add(ex)
                        incomplete.append(idx)
                        logger.error(
                            f"[{idx}] worker 进程死亡，作业未完成: "
                            f"dataset={config.data.dataset_name} "
                            f"(device={executor_device.get(ex, '未知')})")
                        continue
                    if ok:
                        succeeded += 1
                        trained.append({
                            "idx": ridx,
                            "dataset": config.data.dataset_name,
                            "logical_name": info,
                        })
                        logger.info(f"[{ridx}] 训练完成 ack: {info}")
                    else:
                        failed += 1
                        logger.error(
                            f"[{ridx}] 训练失败 ack: "
                            f"dataset={config.data.dataset_name}, {info}")
                    if ex not in dead_executors:
                        payload_next = next(pending_iter, None)
                        if payload_next is not None:
                            _submit(ex, payload_next)

            # 分发结束：pending 剩余 = 从未分发的作业（全部 executor 死亡等）
            for payload in pending_iter:
                incomplete.append(payload[0])
                logger.error(
                    f"[{payload[0]}] 未分发（无存活 worker）: "
                    f"dataset={payload[1].data.dataset_name}")
        finally:
            for ex in executors:
                ex.shutdown(wait=True, cancel_futures=True)

        # --- 段 ④：汇总 -------------------------------------------------------
        logger.info(
            f"批量训练结束: 共 {total} 个作业 | 完成 {succeeded} | "
            f"失败 {failed} | 跳过 {skipped} | 未完成 {len(incomplete)} "
            f"（续跑安全：重跑同命令，已落盘作业判重自动跳过）")
        if incomplete:
            logger.error(f"未完成作业 {sorted(incomplete)}")
        return trained
