# src/rag_tsfm/experiment/manager.py
"""
manager.py —— 实验执行器（run_unit 之上的多卡批量编排层）
==========================================================

【功能边界】
  做：
    - 设备解析与 fail-loud 校验（SystemConfig.devices → 每设备一个 worker
      进程；启动期校验存在性与去重）；
    - 批量编排：判重预筛（一次性过滤已完成单元）→ 动态任务分发（worker
      完成 ack 后领下一单元——单元耗时差两个数量级，静态均分必失配）→
      汇总日志与 worker 死亡上报；
    - 资源所有权设计（对称性解绑决断 2026-11-27）：
        * dataset = 主存资源，跨 worker 共享——两级缓存：L2 共享层
          （multiprocessing.Manager dict，加载一次全组可见）+ L1 worker
          进程本地层（命中后零 IPC）；
        * pipeline = 显存资源，设备绑定——worker 私有（键 = model_id：
          worker 进程内单设备，无需 device 维度），不跨进程共享。

【执行拓扑】
    parent（本类 run()，纯编排零计算）
      ├─ ① 判重预筛（按 result_path 分组批量判重，一次读取）
      ├─ ② multiprocessing.Manager：L2 dataset 共享 dict + 取数锁
      └─ ③ 每设备一个 ProcessPoolExecutor(max_workers=1, spawn,
              initializer=_worker_init(device, ...))
            worker = 原 manager.run() 主循环体（段②③④逐行继承）：
              领单元 → L1/L2 数据缓存 → pipeline 缓存 → run_unit
              → flock 落盘 → ack 回 parent
      ④ 汇总：完成/失败/跳过/未完成 计数；worker 死亡 → 未完成单元上报
      （不自动迁移——续跑天然安全：判重跳过已落盘单元，重跑幂等）

【与原单卡实现的继承关系】
  原 run() 主循环的段②（数据缓存）/段③（pipeline 缓存）/段④（run_unit
  失败隔离）逐行继承为 worker 侧函数（_worker_get_data / _worker_get_pipeline
  / _worker_run_unit）；段①判重挪出执行循环（parent 一次性预筛）；新增的
  仅 spawn/分发/监督骨架。原两个缓存字典（self._datasets / self._pipelines）
  的直系后代 = worker 进程本地的同款字典（_WORKER["datasets"] /
  _WORKER["pipelines"]），实例化位置从"一进程一份"变为"每 worker 一份"，
  dataset 额外获得 L2 共享层。

【复现语义（多卡 ≡ 单卡串行，构造性保证）】
  - 种子：_set_sampling_seed 在 run_unit 开头按单元固定（进程级）——worker
    进程内同一时刻只有一个单元在跑，RNG 流互不污染 → 同一单元并行与串行
    结果逐位一致（验收口径①；predict_batch_size 等口径参数逐字不变）；
  - 单元内保持串行：微批不拆卡（RNG 消耗顺序 = 身份口径，决断 2026-11-23）；
  - 设备不进身份牌（执行资源）；devices 增减不触碰判重与历史结果。

【接口 —— 跨模块契约】
  1. configs: list[UnitConfig]（构造传入）——列表顺序即分发优先序；
  2. SystemConfig（src.config）消费字段：
       devices               多设备列表（多卡拓扑首选形态；None →
                             [chronos_device] 向后兼容；长度 1 = 单卡模式
                             走同一 executor 路径，串行 = workers=1 特例）
       chronos_device        单设备兼容字段（devices=None 时唯一设备；
                             worker 内部视图改写为本 worker 绑定设备）
       lib_build_batch_size  原样透传 run_unit（建库前向微批）
  3. run(skip=True)：批量执行，无返回值——结果由 worker 经 result.store
     的 flock 追加落盘（单元完成即刻持久）；
  4. run_unit(unit_config, system_config, pipeline, data) -> record（同包
     子模块；纯函数，record 落盘在 worker 侧 append_result）；
  5. load_pipeline(chronos_config, device)（src.models.loader）：设备显式
     传参（vendored 实例设备化，无全局注入）；
  6. load_data(data_config)（src.data.data_loader）：数据集加载与划分的
     对外唯一接口（L1/L2 缓存其产物，run_unit 零 IO）；
  7. find_duplicate / filter_duplicates / append_result（src.result）：
     判重（预筛）与结果追加（flock 并发安全）。

【要点提示】
  - spawn 而非 fork：CUDA 初始化后 fork 损坏 CUDA 上下文——mp_context 显式
    spawn；worker 函数必须模块级（pickle by name），本文件 _worker_* 即是；
  - UnitConfig 数据类经 pickle 下发（submit / initargs 均可）；Manager 代理
    （dict / Lock）经 initargs 传给 initializer（Pool 机制原生支持）；
  - 判重预筛口径 = 记录内 config 快照与 unit_config 的 asdict 全量相等
    （与既有逐单元判重一致；文件损坏 → 保守视为无重复，宁可重跑）；
  - 同数据集首次加载竞态：两个 worker 同时 miss → 取数锁串行化（前者加载
    并发布 L2，后者等待后 L2 命中；锁内异常经 with 自动释放）；L2 发布
    按值 pickle 下发（数组跨进程只读分发，共享只读契约不变）；
  - 失败隔离：单元级异常在 worker 内捕获（记 traceback 后 ack 失败，不
    中断该 worker 后续领任务；含数据/资源 OOM——资源决断 2026-11-21：
    放弃该 unit，不降级）；worker 进程死亡（BrokenProcessPool）→ 上报未
    完成单元，其余设备继续；
  - 与原实现的一处语义差异：原段③ pipeline 加载失败会炸整批（无 try），
    现纳入单元级失败隔离（某卡加载失败只放弃该卡的该单元）——与"失败
    隔离不中断批次"的文件头声明对齐。
"""

import logging
import multiprocessing
import time
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    wait,
)
from concurrent.futures.process import BrokenProcessPool  # 子模块命名空间（包级无此名）
from dataclasses import asdict, replace

import torch

from rag_tsfm.config import UnitConfig, SystemConfig
from rag_tsfm.data.data_loader import (
    load_data, SPLIT_METHOD_TEMPORAL, SPLIT_METHOD_SERIES_EXCL,
    SPLIT_METHOD_SERIES_EXCL_STRICT,
)
from rag_tsfm.models.loader import load_pipeline          # 单一消费面薄封装
from rag_tsfm.experiment.run_unit import run_unit
from rag_tsfm.result import append_result, filter_duplicates, layout

logger = logging.getLogger(__name__)


def _fmt_hms(seconds: float) -> str:
    """秒 → H:MM:SS（不足一小时 M:SS）。仅总进度行展示用。"""
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, x = divmod(rem, 60)
    return f"{h}:{m:02d}:{x:02d}" if h else f"{m:02d}:{x:02d}"


# ---------------------------------------------------------------------------
# worker 进程侧（spawn 子进程执行体；必须模块级以支持 pickle by name）
# ---------------------------------------------------------------------------
# worker 进程本地状态：由 _worker_init 填充（spawn 子进程各自独立一份）。
# 键：device / system_config / pipelines / datasets / l2_datasets / data_lock
_WORKER: dict = {}


def _worker_init(
    device: str,
    system_config: SystemConfig,
    l2_datasets,
    data_lock,
) -> None:
    """spawn worker 入口：绑定设备 + 构造进程本地缓存。

    继承关系：本函数承担原 ExperimentManager.__init__ 的缓存字典构造职责
    （self._pipelines / self._datasets 的 worker 侧后代）；system_config
    视图改写 chronos_device = 本 worker 绑定设备（下游消费得到正确视图；
    lib_build_batch_size 等其余字段原样）。
    logging：spawn 子进程不继承父进程 handler 配置，独立 basicConfig。
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    _WORKER["device"] = device
    _WORKER["system_config"] = replace(system_config, chronos_device=device)
    _WORKER["pipelines"] = {}            # 原 self._pipelines（键仍 = model_id）
    _WORKER["datasets"] = {}             # 原 self._datasets（L1，进程本地）
    _WORKER["l2_datasets"] = l2_datasets  # L2 共享层（Manager dict 代理）
    _WORKER["data_lock"] = data_lock      # 同数据集首次加载串行化（Manager Lock 代理）
    logger.info(f"worker 启动: 绑定设备 {device}")


def _data_key(unit_config: UnitConfig):
    """数据缓存键（窄化）——原 ExperimentManager._data_key 逐行继承（模块级
    化供 worker 使用）。

    只含 load_data 输出实际依赖的字段；C/H 不参与 series 划分（键不含它们
    ——同一数据集的全部 C/H 单元共享一次加载）；temporal 划分按序列内最小
    配额消费 C+H，此时键条件追加，防止不同 C/H 的单元错误共享同一划分。
    series_excl*（TODO F 决断 8 缓存键不变式，2026-12-05）：排除集消费测试
    查询几何 = data 的 C/H + evaluation 的 num_rolls/distance——键必须覆盖
    全部四项，否则不同几何的单元静默共享同一（错误）划分。
    """
    d = unit_config.data
    key = (d.hf_repo, d.dataset_name, d.split_method, tuple(d.split_ratios), d.split_seed)
    if d.split_method == SPLIT_METHOD_TEMPORAL:
        key += (d.context_length, d.prediction_length)
    if d.split_method in (SPLIT_METHOD_SERIES_EXCL, SPLIT_METHOD_SERIES_EXCL_STRICT):
        e = unit_config.evaluation
        key += (d.context_length, d.prediction_length, e.num_rolls, e.distance)
    return key


def _worker_get_data(unit_config: UnitConfig):
    """数据获取：L1 进程本地 → L2 共享层 → load_data（原 _get_data 扩展两级）。

    对称性解绑（决断 2026-11-27）：dataset 是主存资源，跨 worker 共享——
    首个 miss 的 worker 加载并发布 L2，其余 worker 经 IPC 秒级取用（替代
    重复跑分钟级 load_data）；pipeline 是显存资源，设备绑定（见
    _worker_get_pipeline，不共享）。首次加载持取数锁：同数据集并发 miss
    串行化——前者加载并发布，后者等待后 L2 命中（锁内异常经 with 自动
    释放）。加载失败直接向上抛——worker 的单元级失败隔离兜底，不设降级
    /回退路径（资源决断 2026-11-21）。
    **共享只读契约**：数组经 Manager 代理按值 pickle 只读分发，消费方
    （run_unit / 检索管线 / 算法）只读不写。
    """
    key = _data_key(unit_config)
    name = f"{unit_config.data.hf_repo}/{unit_config.data.dataset_name}"
    cache = _WORKER["datasets"]

    data = cache.get(key)
    if data is not None:
        logger.debug(f"数据缓存命中(L1): {name}")
        return data

    with _WORKER["data_lock"]:
        data = _WORKER["l2_datasets"].get(key)
        if data is not None:
            logger.info(f"数据缓存命中(L2, 跨 worker 共享): {name}")
        else:
            logger.info(
                f"数据缓存未命中，加载数据集: {name} "
                f"(split_method={unit_config.data.split_method}, "
                f"seed={unit_config.data.split_seed})"
            )
            data = load_data(unit_config)   # 完整身份牌（series_excl* 需 evaluation 几何）
            _WORKER["l2_datasets"][key] = data
            logger.info(f"数据集已发布至 L2 共享层: {name}")
    cache[key] = data
    return data


def _worker_get_pipeline(unit_config: UnitConfig):
    """pipeline 获取（原段③逐行继承）：字典缓存懒加载，设备显式传参。

    键 = model_id：worker 进程绑定单设备（_worker_init），无需 device 维度
    （原文件头"要点提示"预言的 (model_id, device) 扩键在进程拓扑下不需要
    ——设备维度被进程边界吸收）。torch_dtype 是加载精度（影响实验结果，
    随单元身份走）。
    """
    model_id = unit_config.chronos.model_id
    cache = _WORKER["pipelines"]
    if model_id not in cache:
        logger.info(
            f"pipeline 缓存未命中，加载模型: {model_id} "
            f"(device={_WORKER['device']}, dtype={unit_config.chronos.torch_dtype})"
        )
        cache[model_id] = load_pipeline(unit_config.chronos, _WORKER["device"])
    else:
        logger.debug(f"pipeline 缓存命中: {model_id}")
    return cache[model_id]


def _worker_run_unit(payload) -> tuple:
    """单元执行体——原 manager.run() 主循环段②③④逐行继承为单单元函数。

    payload = (idx, unit_config)；返回 (idx, ok, info) ack。
    - data / pipeline 经两级缓存获取（原段②③）；
    - run_unit 纯函数返回 record，落盘在 worker 侧即刻执行（append_result，
      store 内 flock 互斥）——单元完成即持久，父进程崩溃不丢已完成单元；
    - 失败隔离（原段④）：任何异常记录 traceback 后以 ok=False 返回，不
      中断本 worker 后续领任务（含数据/资源阶段 OOM——资源决断：直接放弃
      该 unit，不设降级/回退路径）。
    """
    idx, unit_config = payload
    tag = f"[{_WORKER['device']}][{idx}]"
    try:
        logger.info(
            f"{tag} 开始实验: dataset={unit_config.data.dataset_name}, "
            f"retrieval={unit_config.retrieval.name}, "
            f"model={unit_config.chronos.model_id}"
        )
        data = _worker_get_data(unit_config)
        pipeline = _worker_get_pipeline(unit_config)
        record = run_unit(unit_config, _WORKER["system_config"], pipeline, data)
        append_result(layout.units_path(unit_config), record)
        logger.info(f"{tag} 实验完成")
        return (idx, True, "")
    except Exception as e:
        logger.error(
            f"{tag} 实验失败: dataset={unit_config.data.dataset_name}, "
            f"retrieval={unit_config.retrieval.name}, "
            f"错误: {type(e).__name__}: {e}",
            exc_info=True,
        )
        return (idx, False, f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# ExperimentManager —— 实验执行器（parent 侧：纯编排零计算）
# ---------------------------------------------------------------------------
class ExperimentManager:
    """实验执行器：多卡进程拓扑的批量编排（对外接口与单卡时代一致）。

    编排逻辑（run 方法内逐段展开）：
      ① 判重预筛（一次性，按 result_path 分组批量判重）→ ② 建 L2 dataset
      共享层 → ③ 每设备一个 spawn worker → ④ 动态分发（完成 ack 即领下一
      单元）→ ⑤ 汇总日志 + worker 死亡上报。
    """

    def __init__(self, configs: list[UnitConfig], system_config: SystemConfig):
        """保存实验单元参数列表与系统参数，并解析设备列表（fail-loud）。

        system_config 在本层持有（而非逐单元单独构造）：系统参数是整批实验
        共享的资源口径；设备声明见 SystemConfig 字段注释（devices 首选，
        chronos_device 单设备兼容）。parent 不再持有数据/pipeline 缓存
        （资源所有权下沉至 worker：dataset 两级共享、pipeline 设备私有）。
        """
        # 实验单元参数列表：保存传入的 configs（拷贝为独立列表，顺序即分发
        # 优先序，防止外部对原列表的后续改动影响本批次）
        self.configs = list(configs)
        # 整批共享的系统参数
        self.system_config = system_config
        # 设备列表（启动期 fail-loud 解析，见 _resolve_devices）
        self._devices = self._resolve_devices(system_config)

        logger.info(
            f"ExperimentManager 初始化: {len(self.configs)} 个实验单元, "
            f"devices={self._devices}"
        )

    # ------------------------------------------------------------------
    # 设备解析（启动期一次性）
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_devices(system_config: SystemConfig) -> list:
        """设备解析与 fail-loud 校验。

        devices=None → [chronos_device]（向后兼容：既有脚本单设备构造零改动）。
        校验：非空 / 无重复（同一卡默认单 worker；重复条目直接报错）/
        CUDA 存在性（cuda:X 编号必须 < 可见设备数；裸 "cuda" 合法＝当前
        设备；跨卡过滤建议用 CUDA_VISIBLE_DEVICES，编号越界在此 fail-loud）。
        """
        devices = list(system_config.devices) if system_config.devices else [system_config.chronos_device]
        if not devices:
            raise ValueError(
                "设备列表为空: SystemConfig.devices 与 chronos_device 均未配置"
            )
        seen = set()
        for d in devices:
            if d in seen:
                raise ValueError(
                    f"设备重复配置: {d}（同一卡默认单 worker；如确需单卡多 "
                    f"worker，请显式评估显存与 RNG 语义后自行构造列表）"
                )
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
                        raise RuntimeError(
                            f"设备不存在: {d}（可见设备数 {count}；跨卡过滤请用 "
                            f"CUDA_VISIBLE_DEVICES）"
                        )
        return devices

    # ------------------------------------------------------------------
    # 核心方法：批量执行（多卡动态分发）
    # ------------------------------------------------------------------
    def run(self, skip: bool = True) -> None:
        """多卡批量执行：判重预筛 → 建 L2 共享层 → 每设备一 worker → 动态分发。

        skip=True（默认开启）：执行前判重预筛，已有同身份记录的单元不再
        分发（与既有逐单元判重口径一致，按 result_path 分组一次读取）。
        本方法无返回值——结果由 worker 经 store 落盘；汇总经日志。
        """
        total = len(self.configs)
        t0 = time.monotonic()
        logger.info(
            f"批量实验开始: 共 {total} 个单元 | 设备 {self._devices} | "
            f"(skip={'开启' if skip else '关闭'})"
        )
        succeeded = failed = 0

        # --- 段 ①：判重预筛（原段①挪出执行循环，一次性完成） ---------------
        # 按解算叶子路径分组批量判重：同一结果文件只读一次（逐单元调用会在
        # 大文件上产生 单元数 × 全文件解析 的开销）。分级布局下路径由
        # layout.units_path 按身份解算（result_path = 分级根目录）。
        skipped = 0
        dup = set()
        by_path: dict = {}
        for idx, unit_config in enumerate(self.configs):
            by_path.setdefault(layout.units_path(unit_config), []).append(idx)
        for path, idxs in by_path.items():
            flags = filter_duplicates(
                path, [asdict(self.configs[i]) for i in idxs]
            )
            for i, flag in zip(idxs, flags):
                if flag:
                    dup.add(i)
                    unit_config = self.configs[i]
                    logger.info(
                        f"[{i}] 跳过重复实验: dataset={unit_config.data.dataset_name}, "
                        f"retrieval={unit_config.retrieval.name}, "
                        f"model={unit_config.chronos.model_id}"
                    )
        skipped = len(dup)
        pending = [
            (idx, self.configs[idx])
            for idx in range(total) if idx not in dup
        ]
        if not pending:
            logger.info(
                f"批量实验结束: 共 {total} 个单元 | 完成 0 | 失败 0 | "
                f"跳过 {skipped}（全部判重命中，无需启动 worker）"
            )
            return

        # --- 段 ②③：L2 共享层 + 每设备一个 spawn worker ---------------------
        # L2 dataset 共享层（对称性解绑决断）：Manager dict 承载划分后数组，
        # 取数锁串行化同数据集首次加载；代理经 initargs 下发（pickle 原生支持）。
        # spawn 而非 fork：CUDA 初始化后 fork 损坏 CUDA 上下文（硬约束）——
        # Manager 服务进程同样走 spawn 上下文（统一，杜绝任何 fork 分支）。
        ctx = multiprocessing.get_context("spawn")
        mp_manager = ctx.Manager()
        l2_datasets = mp_manager.dict()
        data_lock = mp_manager.Lock()
        executors = [
            ProcessPoolExecutor(
                max_workers=1,
                mp_context=ctx,
                initializer=_worker_init,
                initargs=(device, self.system_config, l2_datasets, data_lock),
            )
            for device in self._devices
        ]
        executor_device = dict(zip(executors, self._devices))  # 死亡上报用设备标签

        # --- 段 ④：动态分发（worker 完成 ack 即领下一单元） ------------------
        # 单元耗时差两个数量级（ETTh 15.6 万库窗 vs traffic 百万级 + 数据加载
        # 分钟级），静态均分必失配——动态领取天然负载均衡。
        pending_iter = iter(pending)
        inflight: dict = {}       # future -> (executor, payload)
        dead_executors: set = set()  # 已死亡 executor（不再向其分发）
        incomplete: list = []     # 未完成单元 idx（worker 死亡 / 未分发）

        def _submit(executor, payload):
            """向 executor 提交单元；executor 已死亡 → 记未完成并标记。"""
            try:
                fut = executor.submit(_worker_run_unit, payload)
            except BrokenProcessPool:
                dead_executors.add(executor)
                incomplete.append(payload[0])
                logger.error(
                    f"[{payload[0]}] 无法分发（worker 已死亡）: "
                    f"dataset={payload[1].data.dataset_name}"
                )
                return None
            inflight[fut] = (executor, payload)
            return fut

        try:
            # 初始填满：每个 executor（= 每卡）领一个单元
            for ex in executors:
                payload = next(pending_iter, None)
                if payload is None:
                    break
                _submit(ex, payload)

            # 主循环：任一 worker 完成 → 处理 ack → 该 worker 领下一单元
            while inflight:
                done, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
                for fut in done:
                    ex, (idx, unit_config) = inflight.pop(fut)
                    try:
                        ridx, ok, info = fut.result()
                    except BrokenProcessPool:
                        # worker 进程死亡（OOM/段错误）：单元未完成（可能已
                        # 落盘也可能没有——续跑判重兜底）；executor 标记死亡
                        dead_executors.add(ex)
                        incomplete.append(idx)
                        logger.error(
                            f"[{idx}] worker 进程死亡，单元未完成: "
                            f"dataset={unit_config.data.dataset_name} "
                            f"(device={executor_device.get(ex, '未知')})"
                        )
                        continue
                    if ok:
                        succeeded += 1
                        logger.info(
                            f"[{ridx}] 实验完成 ack: dataset={unit_config.data.dataset_name}"
                        )
                    else:
                        failed += 1
                        logger.error(
                            f"[{ridx}] 实验失败 ack: "
                            f"dataset={unit_config.data.dataset_name}, {info}"
                        )
                    # 总进度行（仅 log 行为，V2f）：每次 ack（完成/失败）一行；
                    # 完成分母含判重跳过（与批量开始/结束口径一致）
                    logger.info(
                        f"[总进度] {succeeded + skipped}/{total} | "
                        f"成功 {succeeded} | 失败 {failed} | 跳过 {skipped} | "
                        f"已用 {_fmt_hms(time.monotonic() - t0)}"
                    )
                    # 该 executor（若存活）领下一个单元
                    if ex not in dead_executors:
                        payload_next = next(pending_iter, None)
                        if payload_next is not None:
                            _submit(ex, payload_next)

            # 分发结束：pending 剩余 = 从未分发的单元（全部 executor 死亡等）
            for payload in pending_iter:
                incomplete.append(payload[0])
                logger.error(
                    f"[{payload[0]}] 未分发（无存活 worker）: "
                    f"dataset={payload[1].data.dataset_name}"
                )
        finally:
            for ex in executors:
                ex.shutdown(wait=True, cancel_futures=True)
            mp_manager.shutdown()

        # --- 段 ⑤：汇总日志 --------------------------------------------------
        logger.info(
            f"批量实验结束: 共 {total} 个单元 | 完成 {succeeded} | "
            f"失败 {failed} | 跳过 {skipped} | 未完成 {len(incomplete)} "
            f"（结果文件: 各单元 result_path；判重/续跑幂等）"
        )
        if incomplete:
            logger.error(
                f"未完成单元 {sorted(incomplete)} —— 续跑安全：重跑同命令，"
                f"判重自动跳过已落盘单元"
            )
