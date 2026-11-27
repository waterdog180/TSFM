# src/experiment/manager.py
"""
manager.py —— 实验管理器（run_unit 之上的批量编排层）
====================================================

【功能边界】
  做：持有实验单元参数列表（configs）与整批共享的系统参数（system_config），
      批量遍历执行 run_unit：
        逐单元：skip 判重（访问 result_path，默认开启）→ 获取/加载数据
        （字典缓存，懒加载）→ 获取/加载 Chronos pipeline（字典缓存，避免
        重复加载）→ 执行 run_unit（data / pipeline 注入；try 包裹，失败仅
        记录日志、不中断批次）→ 汇总日志。
      资源统一管理决断 2026-11-21：数据与模型同层管理——本层是两类昂贵
      资源（划分后序列数组、Chronos 管线）生命周期的唯一所有者。
  不做：
      - 实验单元内部的任何逻辑（建库、预测、评估、结果写入均为 run_unit
        职责，本层是纯编排层，不修改不替代）；
      - 实验前置校验（config 合法性检查，滞后按需补）；
      - 权重的解析与冻结（NN 检索算法的 checkpoint 消费，等 weights_registry
        迁移后接入；实验只消费训练结果）；
      - 资源分组重排 / 显式卸载 / fail_fast 等进阶编排（滞后按需补）。

【核心函数】
  ExperimentManager(configs, system_config)
                                  构造：保存 configs 列表与系统参数，
                                  新建 pipeline / data 缓存空字典
  run(skip=True)                  批量执行：判重 → 取 data → 取 pipeline
                                  → run_unit（skip 判重默认开启；失败隔离
                                  不中断批次）
  _get_data(unit_config)          数据获取（字典缓存，懒加载，镜像 pipeline
                                  缓存模式）

【接口 —— 跨模块契约】
  1. configs: list[UnitConfig]（构造传入）——列表顺序即执行顺序，
     每个元素对应一次 run_unit 调用；
  2. SystemConfig（src.config；与 unit 不走同一加载管线——代码内构造，
     不进 yaml）。本文件消费的字段：
       system_config.chronos_device        Chronos_Device：loader 下发 device_map 并
                                           注入 vendored SYS_DEVICE（单设备注入 +
                                           fail-loud 守卫，见 loader 文件头）
       system_config.lib_build_batch_size  原样透传给 run_unit（建库前向微批）
  3. UnitConfig（src.config；yaml 加载经 config.load_experiment_configs）。
     本文件消费的字段：
       unit_config.chronos.model_id        pipeline 缓存字典的键 + 加载来源
       unit_config.chronos.torch_dtype     加载精度（影响实验结果 → UnitConfig 域，
                                           ChronosConfig 字段）
       unit_config.result_path             skip 判重的读取目标（同时是 run_unit
                                           的结果写入目标）
       unit_config.data.*                  数据缓存键（hf_repo / dataset_name /
                                           split_method / split_ratios / split_seed，
                                           temporal 划分条件追加 C+H；仅日志
                                           溯源用 dataset_name）
       unit_config.retrieval.name          仅日志溯源用
  4. run_unit(unit_config, system_config, pipeline, data)（同包子模块，直接
     调用；data = _get_data 注入的预加载数组三元组）
  5. load_data(data_config)（src.data.data_loader）：数据集加载与划分的
     对外唯一接口（本层缓存其产物，run_unit 零 IO）
  6. load_pipeline(chronos_config, system_config)（src.models.loader）：
     Chronos 管线的单一消费面薄封装（消费边界 = 三方法 from_pretrained /
     predict / embed，见其文件头与 vendor/chronos/README）
  7. find_duplicate(result_path, config_snapshot)（src.result）：
     身份判重工具（skip 判重的实现；append_result 在 run_unit 侧调用）

【要点提示】
  - 数据缓存（统一资源管理决断 2026-11-21）：键窄化 = load_data 输出实际
    依赖的字段（hf_repo, dataset_name, split_method, split_ratios,
    split_seed）——C/H 不参与 series 划分，同一数据集的全部 C/H 单元共享
    一次加载（528 单元 → 11 次加载）；temporal 划分消费 C+H（最小配额），
    键条件追加，防止错误共享；懒加载（首次 miss 时加载，非启动全量预载）；
  - **共享只读契约**：_get_data 返回的序列数组被同数据集的全部单元共享，
    下游（run_unit / 检索管线 / 算法）只读不写——契约由本层持有并写入
    文档，显式可见，不藏在模块全局里；
  - pipeline 缓存字典键 = model_id：单一 system_config 下 device / dtype 整批
    常量，故键只需 model_id；若未来出现 per-config 的 device / dtype，键需
    扩展为（model_id, device, dtype）三元组（原仓库 PipelineIdentity 口径）；
  - skip 判重口径 = 记录内 config 快照与当前 unit_config 的 asdict 全量相等
    （列表记录自带身份）；结果文件不存在 → 无重复；文件损坏 → 记警告后
    保守视为无重复（宁可重跑一次，不可误跳真实实验）；
  - 失败隔离：单实验 try/except，失败记录日志（含 traceback）后继续后续
    单元，不中断批次（含数据/资源阶段的 OOM——资源决断 2026-11-21：直接
    raise 放弃该 unit，不设降级/回退路径）；
  - run() 无返回值：结果全部由 run_unit 落盘（实验代码只负责生产数据），
    本层只负责编排与日志。
"""

import logging
from dataclasses import asdict

# ---------------------------------------------------------------------------
# 跨模块 import（契约见文件头"接口"一节；vendored 冻结代码仅经 loader 引用）
# ---------------------------------------------------------------------------
from rag_tsfm.config import UnitConfig, SystemConfig
from rag_tsfm.data.data_loader import load_data, SPLIT_METHOD_TEMPORAL
from rag_tsfm.models.loader import load_pipeline          # 单一消费面薄封装
from rag_tsfm.experiment.run_unit import run_unit
from rag_tsfm.result import find_duplicate                # 结果存储工具（身份判重）

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ExperimentManager —— 实验管理器
# ---------------------------------------------------------------------------
class ExperimentManager:
    """实验管理器：持有 configs 列表与系统参数，批量编排 run_unit 的执行。

    编排逻辑（单个单元的执行顺序，run 方法内逐段展开）：
      ① skip 判重（默认开启）→ ② 获取/加载数据（字典缓存，懒加载）
      → ③ 获取/加载 pipeline（字典缓存）→ ④ 执行 run_unit（try 包裹，
      失败隔离）。
    """

    def __init__(self, configs: list[UnitConfig], system_config: SystemConfig):
        """保存实验单元参数列表与系统参数，并新建 pipeline / data 缓存空字典。

        system_config 在本层持有（而非逐单元单独构造）：系统参数是整批实验
        共享的资源口径（device、建库前向微批等），逐单元仅在调用 run_unit 时
        并列下发。
        """
        # 实验单元参数列表：保存传入的 configs（拷贝为独立列表，顺序即执行顺序，
        # 防止外部对原列表的后续改动影响本批次）
        self.configs = list(configs)
        # 整批共享的系统参数
        self.system_config = system_config
        # pipeline 缓存字典：键 = model_id，值 = 已加载的 ChronosPipeline；
        # 用于跨单元存储与检索 pipeline，避免同一模型被重复加载
        self._pipelines: dict = {}
        # 数据缓存字典：键 = 窄化数据身份（见 _data_key），值 =
        # (train_seqs, valid_seqs, test_seqs)；同一数据集的全部单元共享同一
        # 数组对象（共享只读契约，见文件头"要点提示"）
        self._datasets: dict = {}

        logger.info(
            f"ExperimentManager 初始化: {len(self.configs)} 个实验单元, "
            f"chronos_device={self.system_config.chronos_device}"
        )

    # ------------------------------------------------------------------
    # 资源获取：数据（字典缓存，懒加载）
    # ------------------------------------------------------------------
    def _data_key(self, unit_config: UnitConfig):
        """数据缓存键（窄化）：只含 load_data 输出实际依赖的字段。

        C/H 不参与 series 划分（键不含它们——同一数据集的全部 C/H 单元
        共享一次加载）；temporal 划分按序列内最小配额消费 C+H，此时键
        条件追加，防止不同 C/H 的单元错误共享同一划分。
        """
        d = unit_config.data
        key = (d.hf_repo, d.dataset_name, d.split_method, tuple(d.split_ratios), d.split_seed)
        if d.split_method == SPLIT_METHOD_TEMPORAL:
            key += (d.context_length, d.prediction_length)
        return key

    def _get_data(self, unit_config: UnitConfig):
        """获取/加载划分后的序列数组（字典缓存，懒加载，镜像 pipeline 缓存模式）。

        缓存命中 → debug 日志；未命中 → info 日志 + load_data + 写回缓存。
        加载失败（含 OOM）直接向上抛——run 层的失败隔离兜底，不设降级
        /回退路径（资源决断 2026-11-21）。
        **共享只读契约**：返回值被同数据集的全部单元共享，消费方只读不写
        （契约由本层持有，见文件头"要点提示"）。
        """
        key = self._data_key(unit_config)
        try:
            data = self._datasets[key]
            logger.debug(
                f"数据缓存命中: {unit_config.data.hf_repo}/{unit_config.data.dataset_name}"
            )
            return data
        except KeyError:
            logger.info(
                f"数据缓存未命中，加载数据集: {unit_config.data.hf_repo}/"
                f"{unit_config.data.dataset_name} "
                f"(split_method={unit_config.data.split_method}, "
                f"seed={unit_config.data.split_seed})"
            )
            data = load_data(unit_config.data)
            self._datasets[key] = data
            return data

    # ------------------------------------------------------------------
    # 核心方法：批量执行
    # ------------------------------------------------------------------
    def run(self, skip: bool = True) -> None:
        """遍历 configs 列表，逐单元执行：判重 → 取 data → 取 pipeline → run_unit。

        skip=True（默认开启）：执行前先访问 result_path 判重，已有同身份
        记录的单元直接跳过（continue），避免重复实验。
        失败隔离：数据/资源获取与 run_unit 抛出的任何异常都只记录日志，
        不中断剩余批次。
        本方法无返回值——结果由 run_unit 落盘。
        """
        total = len(self.configs)
        logger.info(f"批量实验开始: 共 {total} 个单元 (skip={'开启' if skip else '关闭'})")
        succeeded = skipped = failed = 0

        for idx, unit_config in enumerate(self.configs):
            # --- 段 ①：skip 判重（默认开启）：已有同身份记录 → 此前已完成 --
            if skip and find_duplicate(unit_config.result_path, asdict(unit_config)):
                logger.info(
                    f"[{idx}] 跳过重复实验: dataset={unit_config.data.dataset_name}, "
                    f"retrieval={unit_config.retrieval.name}, "
                    f"model={unit_config.chronos.model_id}"
                )
                skipped += 1
                continue

            # --- 段 ②：获取数据（字典缓存，懒加载，共享只读契约） ----------------
            try:
                data = self._get_data(unit_config)
            except Exception as e:
                failed += 1
                logger.error(
                    f"[{idx}] 数据获取失败: dataset={unit_config.data.dataset_name}, "
                    f"错误: {type(e).__name__}: {e}",
                    exc_info=True,
                )
                continue

            # --- 段 ③：获取/加载 pipeline（字典缓存） ----------------------------
            model_id = unit_config.chronos.model_id
            try:
                pipeline = self._pipelines[model_id]
                logger.debug(f"[{idx}] pipeline 缓存命中: {model_id}")
            except KeyError:
                logger.info(
                    f"[{idx}] pipeline 缓存未命中，加载模型: {model_id} "
                    f"(chronos_device={self.system_config.chronos_device}, "
                    f"dtype={unit_config.chronos.torch_dtype})"
                )
                # 加载经薄封装（单一消费面）：chronos_device 是系统资源参数
                # （loader 注入 vendored 设备，同进程多设备 fail-loud）；
                # torch_dtype 是加载精度（影响实验结果，随单元身份走）
                pipeline = load_pipeline(unit_config.chronos, self.system_config)
                self._pipelines[model_id] = pipeline

            # --- 段 ④：执行实验单元（失败隔离） ---------------------------------
            logger.info(
                f"[{idx}] 开始实验: dataset={unit_config.data.dataset_name}, "
                f"retrieval={unit_config.retrieval.name}, model={model_id}"
            )
            try:
                run_unit(unit_config, self.system_config, pipeline, data)
                succeeded += 1
                logger.info(f"[{idx}] 实验完成")
            except Exception as e:
                # 记录错误信息与完整 traceback，便于事后定位；不中断批次
                # （含库嵌入超内存的 OOM——资源决断：直接放弃该 unit）
                failed += 1
                logger.error(
                    f"[{idx}] 实验失败: dataset={unit_config.data.dataset_name}, "
                    f"retrieval={unit_config.retrieval.name}, "
                    f"错误: {type(e).__name__}: {e}",
                    exc_info=True,
                )

        # --- 汇总日志 --------------------------------------------------------------
        logger.info(
            f"批量实验结束: 共 {total} 个单元 | 完成 {succeeded} | "
            f"跳过 {skipped} | 失败 {failed} | pipeline 缓存 {len(self._pipelines)} 个"
            f" | 数据缓存 {len(self._datasets)} 个"
        )
