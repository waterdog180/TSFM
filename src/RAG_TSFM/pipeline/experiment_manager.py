"""
experiment_manager.py
=====================
run_unit 之上的实验编排层。
职责：加载复数 config → 预加载 pipeline（按身份去重复用）→ 前置校验 → 批量分发到 run_unit → 汇总结果。
设计约定：
    - 纯上层编排，不修改 run_unit 的任何代码。
    - 不替代 run_unit 的预测、评估、单结果持久化职责。
    - 不引入分布式 / 显存预算等超出编排范畴的能力。

重构新增（权重全生命周期）：
    - V8：提交时解析与冻结——检索权重（NN 算法）与 Chronos 微调引用
      （model_id 的 registry: 前缀）在本层一次性解析，冻结进
      config.weights_resolution / config.resolved_model_id；
      执行期 run_unit 只消费冻结结果，不再查注册表（sweep 内部漂移
      在构造上不可能）。0 命中 → ERROR，错误信息列出全部候选身份
      （待训清单）；GPU 前干掉廉价错误。
    - skip 匹配键纳入权重维度（决策②）：结果依赖的权重 run 不一致
      → 旧结果失效重跑（重训自动引爆，杜绝静默陈旧）。
    - V2 升级：跨 config 的 model_id 按解析后的身份分组
      （registry:.../run-0 与 .../run-2 两个字符串其实是不同版本，
      而 409 字符路径复制粘贴时代已过去）。
"""
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Union

import torch

from RAG_TSFM.pipeline.chronos_local import ChronosPipeline
from RAG_TSFM.config_util import (
    SYS_DEVICE,
    SPLIT_METHOD_SERIES,
    ExperimentConfig,
    load_experiment_configs,
    retrieval_config_snapshot,
    registered_retrieval_methods,
)
from RAG_TSFM.pipeline.run_unit import run_unit
from RAG_TSFM.retrieval import NO_RETRIEVAL, RETRIEVAL_ALGORITHMS
from RAG_TSFM.training.chronos.resolve import resolve_finetune_weights
from RAG_TSFM.training.lifecycle import resolve_retrieval_weights
from RAG_TSFM.weights_registry import (
    WeightResolutionError,
    is_registry_ref,
    resolve_chronos_model_ref,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 当前已实现的检索方法：no_retrieval 哨兵 + 注册表动态发现（match/case 已收敛）
# ---------------------------------------------------------------------------


def _implemented_retrieval_methods() -> set[str]:
    """已实现检索方法集合 = no_retrieval 哨兵 + 算法注册表全部键。"""
    return {"no_retrieval"} | set(RETRIEVAL_ALGORITHMS)


# ---------------------------------------------------------------------------
# Dataclass 定义
# ---------------------------------------------------------------------------
@dataclass
class ManagerConfig:
    """实验管理器的行为控制参数。"""

    fail_fast: bool = False
    skip_existing: bool = True
    torch_dtype: str = "bfloat16"
    device: str | None = None
    preload: bool = True

    def resolved_device(self) -> str:
        return self.device if self.device is not None else SYS_DEVICE


@dataclass(frozen=True)
class PipelineIdentity:
    """Pipeline 的唯一身份标识，用于 cache 去重。"""

    model_id: str
    device: str
    torch_dtype: str


@dataclass
class ValidationIssue:
    """校验结果条目。"""

    level: Literal["ERROR", "WARN"]
    config_index: int | None
    message: str


@dataclass
class UnitResult:
    """单个实验单元的执行结果。"""

    config_index: int
    dataset_name: str
    retrieval_method: str
    status: Literal["success", "skipped", "failed"]
    metrics: dict | None = None
    error: str | None = None
    elapsed_seconds: float = 0.0


@dataclass
class RunReport:
    """批量执行的汇总报告。"""

    total: int
    success: int
    skipped: int
    failed: int
    results: list[UnitResult] = field(default_factory=list)
    pipeline_load_count: int = 0


class ValidationError(Exception):
    """校验存在 ERROR 级别问题时抛出，阻止 run() 执行。"""

    def __init__(self, issues: list[ValidationIssue]):
        self.issues = issues
        error_messages = [f"[{i.level}] {i.message}" for i in issues if i.level == "ERROR"]
        super().__init__(f"校验失败，共 {len(error_messages)} 个错误:\n" + "\n".join(error_messages))


# ---------------------------------------------------------------------------
# ExperimentManager
# ---------------------------------------------------------------------------
class ExperimentManager:
    """实验编排器：加载复数 config，预加载 pipeline 并复用，批量分发到 run_unit。"""
    def __init__(
        self,
        config_source: Union[str, Path, list[ExperimentConfig]],
        *,
        manager_config: ManagerConfig | None = None,
    ):
        self._mc = manager_config or ManagerConfig()
        self._configs: list[ExperimentConfig] | None = None
        self._config_source = config_source
        self._pipeline_cache: dict[PipelineIdentity, ChronosPipeline] = {}
        self._run_report: RunReport | None = None

        # preload=True 时立即加载 config（但不加载 pipeline）
        if self._mc.preload:
            self._load_configs()

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------
    def _load_configs(self) -> list[ExperimentConfig]:
        """从 config_source 加载 ExperimentConfig 列表。"""
        if self._configs is not None:
            return self._configs

        source = self._config_source
        if isinstance(source, list):
            self._configs = list(source)
        elif isinstance(source, (str, Path)):
            self._configs = load_experiment_configs(source)
        else:
            raise TypeError(
                f"config_source 应为 str | Path | list[ExperimentConfig]，"
                f"实际为 {type(source).__name__}"
            )

        logger.info(f"加载 {len(self._configs)} 个实验单元")
        return self._configs

    def _build_pipeline_identity(self, config: ExperimentConfig) -> PipelineIdentity:
        """从 ExperimentConfig 提取 PipelineIdentity。

        model_id 取【解析后】的值：registry: 引用已冻结为具体 checkpoint
        路径（validate 阶段完成；直接构造 config 跳过 validate 的场景
        退回原始 model_id，与旧行为一致）。同一 registry 引用 → 同一
        冻结路径 → 同一 PipelineIdentity → pipeline 正确复用（D1）。
        """
        return PipelineIdentity(
            model_id=config.resolved_model_id or config.chronos_config.model_id,
            device=self._mc.resolved_device(),
            torch_dtype=self._mc.torch_dtype,
        )

    def _get_or_load_pipeline(self, identity: PipelineIdentity) -> ChronosPipeline:
        """获取或加载 pipeline（cache 复用）。"""
        if identity in self._pipeline_cache:
            logger.debug(f"Pipeline cache 命中: {identity}")
            return self._pipeline_cache[identity]

        logger.info(f"Pipeline cache 未命中，加载: {identity}")
        pipeline = ChronosPipeline.from_pretrained(
            identity.model_id,
            device_map=identity.device,
            torch_dtype=identity.torch_dtype,
        )
        self._pipeline_cache[identity] = pipeline
        return pipeline

    def _check_existing_result(self, config: ExperimentConfig) -> bool:
        """检查 result_path 中是否已有"整份 ExperimentConfig 全量相同"的结果记录。

        匹配条件 = data_config / chronos_config / retrieval_config /
        evaluation_config / result_path 五部分全部一致，
        外加【权重维度】（决策②）：
            - 检索权重 run_id 一致（_weights_matches）；
            - Chronos 解析路径一致（_model_resolution_matches，仅 registry 引用）。
        各子项判断独立为 _*_matches 方法，本方法只做组合，不承担子项比较逻辑。
        注：旧格式记录（缺 result_path 或字段不齐）视为不匹配 → 会保守地重跑一次。
        重训出新权重 run 后，冻结的 run_id 与旧记录不一致 → 全部失效重跑
        （重训自动引爆，杜绝"看着旧结果以为是新权重"的静默事故）。
        """
        result_path = Path(config.result_path)
        if not result_path.exists():
            return False

        try:
            with open(result_path, "r", encoding="utf-8") as f:
                records = json.load(f)
        except (json.JSONDecodeError, OSError):
            return False

        if not isinstance(records, list):
            return False

        for record in records:
            if not isinstance(record, dict):
                continue
            stored_config = record.get("config")
            if not isinstance(stored_config, dict):
                continue
            if (
                self._data_config_matches(config, stored_config)
                and self._chronos_config_matches(config, stored_config)
                and self._retrieval_config_matches(config, stored_config)
                and self._evaluation_config_matches(config, stored_config)
                and self._weights_matches(config, record)
                and self._model_resolution_matches(config, record)
                #and self._result_path_matches(config, record)
            ):
                return True

        return False

    def _data_config_matches(self, config: ExperimentConfig, stored_config: dict) -> bool:
        """比较 data_config 子项是否与记录完全一致。

        存量兼容（split_method 开关 2026-11 引入）：默认值 "series" 的行为
        与引入前逐位一致，因此引入前落盘的结果记录不含该键——当前
        config 取默认值时把该键从比较中剔除，存量实验保持 skip 命中、
        不触发全量重跑；显式写 "temporal"（或显式写 "series"）的单元与
        该键参与正常全等比较（temporal ≠ 存量 → 重跑，符合预期）。
        """
        current = asdict(config.data_config)
        stored = stored_config.get("data_config")
        if not isinstance(stored, dict):
            return False
        # 两侧对称归一化：split_method == "series"（默认行为）从比较中剔除——
        # 引入前的存量记录无此键、显式写 "series" 的新记录与不写三者等价；
        # "temporal" 恒参与比较（≠ 存量 → 重跑，符合预期）。
        current = {k: v for k, v in current.items()
                   if k != "split_method" or v != SPLIT_METHOD_SERIES}
        stored = {k: v for k, v in stored.items()
                  if k != "split_method" or v != SPLIT_METHOD_SERIES}
        return current == stored

    def _chronos_config_matches(self, config: ExperimentConfig, stored_config: dict) -> bool:
        """比较 chronos_config 子项是否与记录完全一致。"""
        return asdict(config.chronos_config) == stored_config.get("chronos_config")

    def _retrieval_config_matches(self, config: ExperimentConfig, stored_config: dict) -> bool:
        """比较 retrieval_config 子项是否与记录完全一致。"""
        return retrieval_config_snapshot(config.retrieval_config) == stored_config.get("retrieval_config")

    def _evaluation_config_matches(self, config: ExperimentConfig, stored_config: dict) -> bool:
        """比较 evaluation_config 子项是否与记录完全一致。"""
        return asdict(config.evaluation_config) == stored_config.get("evaluation_config")

    def _result_path_matches(self, config: ExperimentConfig, record: dict) -> bool:
        """比较 result_path 子项是否与记录完全一致。"""
        return record.get("result_path") == config.result_path

    # ------------------------------------------------------------------
    # 权重生命周期：提交时解析与冻结（V8）+ skip 键的权重维度（决策②）
    # ------------------------------------------------------------------
    def _resolve_and_freeze(self, index: int, cfg: ExperimentConfig) -> list[ValidationIssue]:
        """V8：把 config 对权重世界的引用解析成冻结快照，写回 config 本身。

        ① model_id 形如 "registry:<namespace>/<run-id|latest>" → 解析为
           具体 checkpoint 路径，冻结 cfg.resolved_model_id；
           （裸 model_id / HF id 原样通过，旧 YAML 零影响）
        ② NN 检索算法（needs_weights）→ weight_identity(data_config) 查
           注册表（默认编号最大 / retrieval_config.checkpoint 显式锁定），
           冻结 cfg.weights_resolution。

        解析失败 → ERROR（含候选身份清单 = 待训清单）；解析成功 → INFO 日志。
        重复提交（validate 被多次调用）幂等：已冻结则跳过。
        """
        issues: list[ValidationIssue] = []

        # ① Chronos 侧
        model_id = cfg.chronos_config.model_id
        if (
            cfg.resolved_model_id is None
            and cfg.chronos_config.finetune is None
            and is_registry_ref(model_id)
        ):
            # registry: 字符串引用路径（双轨之一）；finetune 参数块出现时
            # model_id 是 init 基座、走 ③ 的参数检索，不经此分支
            try:
                resolution = resolve_chronos_model_ref(model_id)
            except (WeightResolutionError, ValueError) as e:
                issues.append(ValidationIssue("ERROR", index, f"model_id 注册表引用解析失败: {e}"))
            else:
                cfg.resolved_model_id = str(resolution.artifact_path)
                logger.info(
                    f"[{index}] model_id {model_id} → {cfg.resolved_model_id} "
                    f"(run={resolution.run_id}, sha256={resolution.manifest.sha256 or '未记录'})"
                )

        # ② 检索器侧（no_retrieval 是哨兵不是算法：无权重、无需解析，直接通过）
        # 解析逻辑统一走 training.lifecycle.resolve_retrieval_weights（与微调
        # 数据制备 / 编排器共用同一入口，不复制两份）。
        if cfg.weights_resolution is None and cfg.retrieval_name != NO_RETRIEVAL:
            if cfg.retrieval_name not in RETRIEVAL_ALGORITHMS:
                pass  # 未注册算法：交给 V5 报"尚未实现"
                # （存量修复：此前 get_algorithm_class 在这里直接抛 ValueError，
                #  V5 的结构化报错永远到不了，validate 整体 crash）
            elif cfg.active_retrieval_config is None:
                pass  # V5 兜底分支会报"缺少挂载 Config"，不重复报
            else:
                try:
                    cfg.weights_resolution = resolve_retrieval_weights(
                        cfg.retrieval_config, cfg.data_config
                    )
                except WeightResolutionError as e:
                    issues.append(ValidationIssue("ERROR", index, str(e)))
                except ValueError as e:
                    issues.append(ValidationIssue("ERROR", index, f"检索权重解析失败: {e}"))
                else:
                    if cfg.weights_resolution is not None:
                        summary = cfg.weights_resolution
                        # （存量修复：WeightResolution 无 fingerprint 属性，
                        #  此前 INFO 日志里的 resolution.fingerprint 会 AttributeError）
                        logger.info(
                            f"[{index}] 检索权重解析: {summary['namespace']}/"
                            f"{summary['run_id']} (身份指纹 {summary['fingerprint'][:8]})"
                            + (
                                "（checkpoint 显式锁定）"
                                if cfg.retrieval_config.get("checkpoint")
                                else "（默认取最新 final）"
                            )
                        )

        # ③ Chronos 微调参数检索（chronos_config.finetune 块出现即启用；
        # 与 ② 平级对称——config 写微调参数而非 registry: 字符串，提交时
        # 由参数推出身份闭包 → 查 chronos_finetune 注册表 → 冻结加载）。
        # 与训练侧 run_finetune 共用 prepare_finetune_identity（身份唯一推导）。
        ft_block = cfg.chronos_config.finetune
        if ft_block is not None and cfg.resolved_model_id is None:
            try:
                resolution = resolve_finetune_weights(
                    finetune_raw=ft_block,
                    init_model_id=cfg.chronos_config.model_id,
                    data_config=cfg.data_config,
                    retrieval_config=cfg.retrieval_config,
                    weights_summary=cfg.weights_resolution,  # ② 已冻结的检索权重
                )
            except WeightResolutionError as e:
                # message 含候选身份清单 = 待训清单：把 finetune 参数抄进
                # train_chronos 的 Spec 跑一次即可消除
                issues.append(ValidationIssue("ERROR", index, str(e)))
            except (ValueError, KeyError, TypeError) as e:
                issues.append(ValidationIssue("ERROR", index, f"微调参数校验失败: {e}"))
            else:
                cfg.resolved_model_id = str(resolution.artifact_path)
                logger.info(
                    f"[{index}] 微调权重解析: {resolution.namespace}/"
                    f"{resolution.run_id} "
                    f"(身份指纹 {resolution.manifest.identity_fp()[:8]}, "
                    f"init={cfg.chronos_config.model_id})"
                )
        return issues

    def _resolved_model_key(self, cfg: ExperimentConfig) -> str:
        """V2 分组键：解析后的模型身份（registry 引用已冻结为具体路径）。"""
        return cfg.resolved_model_id or cfg.chronos_config.model_id

    def _weights_matches(self, config: ExperimentConfig, record: dict) -> bool:
        """skip 匹配的权重维度（决策②：重训 → 旧结果失效）。

        - 当前无权重依赖（no_retrieval / naive_raf）：旧记录无
          retrieval_weights 键 → 视为一致（旧记录向后兼容，naive 的
          ETTh 既有结果可继续 skip）；
        - 当前有权重依赖：记录的 (namespace, run_id, fingerprint) 必须
          与提交时冻结的完全一致，否则不匹配 → 重跑。
          （重训出新 run → 提交时解析到新 run_id → 旧记录全部失效。）
        """
        current = config.weights_resolution
        if current is None:
            return "retrieval_weights" not in record or record.get("retrieval_weights") is None
        stored = record.get("retrieval_weights")
        if not isinstance(stored, dict):
            return False
        return (
            stored.get("namespace") == current.get("namespace")
            and stored.get("run_id") == current.get("run_id")
            and stored.get("fingerprint") == current.get("fingerprint")
        )

    def _model_resolution_matches(self, config: ExperimentConfig, record: dict) -> bool:
        """skip 匹配的 Chronos 权重维度（仅 registry: 引用参与）。

        裸 model_id（HF id）由 _chronos_config_matches 的字符串全等覆盖，
        且旧记录无 resolved_model_id 键 → 直接兼容；
        registry 引用：记录的解析路径必须与本次冻结一致（latest 引用
        指向了新 run → 旧结果失效重跑）。
        """
        if config.resolved_model_id is None:
            return True
        return record.get("resolved_model_id") == config.resolved_model_id

    def _group_by_pipeline(self, configs: list[ExperimentConfig]) -> list[tuple[int, ExperimentConfig]]:
        """按 PipelineIdentity 分组重排，相同 pipeline 的 config 连续执行（D1）。
        返回 (原始下标, config) 列表。
        """
        groups: dict[PipelineIdentity, list[tuple[int, ExperimentConfig]]] = {}
        for i, cfg in enumerate(configs):
            identity = self._build_pipeline_identity(cfg)
            groups.setdefault(identity, []).append((i, cfg))

        # 按 pipeline 分组拼接，组内保持原始顺序
        ordered: list[tuple[int, ExperimentConfig]] = []
        for group in groups.values():
            ordered.extend(group)
        return ordered

    # ------------------------------------------------------------------
    # 公共方法
    # ------------------------------------------------------------------
    def validate(self) -> list[ValidationIssue]:
        """执行前置校验，返回 ValidationIssue 列表（空列表 = 全部通过）。

        校验与解析顺序（V8 先于 V2：分组要按解析后的身份说话）：
        V1 → V8（解析冻结）→ V2 → V3 → [V4/V5/V7]×unit → V6
        """
        configs = self._load_configs()
        issues: list[ValidationIssue] = []

        # V1: config 列表非空
        if len(configs) == 0:
            issues.append(ValidationIssue("ERROR", None, "config 列表为空：至少需要一个实验单元"))
            return issues  # 空列表无需后续校验

        # V8: 提交时解析与冻结（权重全生命周期的核心环节）
        # ① Chronos model_id 的 registry: 引用 → 具体 checkpoint 路径；
        # ② NN 检索算法权重 → 注册表解析（默认编号最大 / checkpoint 锁定）。
        # 全部冻结进 config（resolved_model_id / weights_resolution），
        # 本提交内所有实验单元共用这一个时点快照；执行期不再查表。
        for i, cfg in enumerate(configs):
            issues.extend(self._resolve_and_freeze(i, cfg))

        # V2: 跨 config model_id 一致性（按【解析后】的身份分组：
        # registry:.../run-0 与 .../run-2 是同身份不同版本，会正确分组）
        model_ids = {self._resolved_model_key(cfg) for cfg in configs}
        if len(model_ids) > 1:
            issues.append(
                ValidationIssue(
                    "WARN",
                    None,
                    f"跨 config 存在 {len(model_ids)} 个不同 model_id: {model_ids}，"
                    f"将触发多次 pipeline 加载",
                )
            )

        # V3: 跨 config device 一致性（当前实现使用统一 device，此项为未来扩展预留）
        # 注：由于 ManagerConfig 使用统一 device，此项在当前实现中不会触发，
        # 但如果未来支持 per-config device 则需要启用。

        for i, cfg in enumerate(configs):
            # V4: result_path 父目录可写
            result_parent = Path(cfg.result_path).parent
            try:
                result_parent.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                issues.append(
                    ValidationIssue(
                        "ERROR",
                        i,
                        f"result_path 父目录不可写: {result_parent} ({e})",
                    )
                )

            # V5: retrieval_method 已实现（注册表动态发现，match/case 已收敛）
            retrieval_name = cfg.retrieval_name
            implemented = _implemented_retrieval_methods()
            if retrieval_name not in implemented:
                issues.append(
                    ValidationIssue(
                        "ERROR",
                        i,
                        f"retrieval_method '{retrieval_name}' 尚未实现，"
                        f"当前支持: {sorted(implemented)}",
                    )
                )
            elif (
                retrieval_name in registered_retrieval_methods()
                and cfg.active_retrieval_config is None
            ):
                # 有独立 Config 的算法必须在 retrieval_config 字典内挂载该 Config
                # （正常经 load_experiment_configs 加载时缺子段会在加载期报错；
                #  此处兜底直接构造的 config 列表）
                issues.append(
                    ValidationIssue(
                        "ERROR",
                        i,
                        f"retrieval_method '{retrieval_name}' 缺少挂载的算法 Config 子段"
                        f"（字典内应有键 '{retrieval_name}'）",
                    )
                )
            # V7: split_ratios 合理性
            ratios = cfg.data_config.split_ratios
            ratio_sum = sum(ratios)
            if abs(ratio_sum - 1.0) > 0.01:
                issues.append(
                    ValidationIssue(
                        "WARN",
                        i,
                        f"split_ratios 之和为 {ratio_sum:.4f}，偏离 1.0 超过 0.01",
                    )
                )

        # V6: result_path 冲突检测（多 config 写入同一路径）
        path_counts: dict[str, list[int]] = {}
        for i, cfg in enumerate(configs):
            path_counts.setdefault(cfg.result_path, []).append(i)
        for path, indices in path_counts.items():
            if len(indices) > 1:
                issues.append(
                    ValidationIssue(
                        "WARN",
                        None,
                        f"多个 config 写入同一 result_path: {path} "
                        f"(config 下标: {indices})，追加模式不冲突但请确认",
                    )
                )

        return issues

    def run(self) -> RunReport:
        """执行全部实验单元，返回 RunReport。
        Raises:
            ValidationError: 校验存在 ERROR 级别问题时
        """
        # 确保 config 已加载
        configs = self._load_configs()

        # 校验
        issues = self.validate()
        errors = [i for i in issues if i.level == "ERROR"]
        if errors:
            for issue in issues:
                if issue.level == "WARN":
                    logger.warning(f"[V] {issue.message}")
            raise ValidationError(issues)

        # 记录 WARN 级别日志
        for issue in issues:
            if issue.level == "WARN":
                logger.warning(f"[校验] {issue.message}")

        # 按 pipeline 分组重排（D1）
        ordered = self._group_by_pipeline(configs)

        results: list[UnitResult] = []
        fail_fast_triggered = False

        for original_idx, cfg in ordered:
            dataset_name = cfg.data_config.name
            retrieval_method = cfg.retrieval_name

            # fail_fast 已触发 → 后续全部标记 failed
            if fail_fast_triggered:
                results.append(
                    UnitResult(
                        config_index=original_idx,
                        dataset_name=dataset_name,
                        retrieval_method=retrieval_method,
                        status="failed",
                        error="前序实验失败，跳过执行 (fail_fast=True)",
                        elapsed_seconds=0.0,
                    )
                )
                continue

            # skip_existing 检查
            if self._mc.skip_existing and self._check_existing_result(cfg):
                logger.warning(
                    f"跳过已完成实验: [{original_idx}] {dataset_name} / {retrieval_method}"
                )
                results.append(
                    UnitResult(
                        config_index=original_idx,
                        dataset_name=dataset_name,
                        retrieval_method=retrieval_method,
                        status="skipped",
                        elapsed_seconds=0.0,
                    )
                )
                continue

            # 获取 pipeline
            identity = self._build_pipeline_identity(cfg)
            pipeline = self._get_or_load_pipeline(identity)

            # 执行 run_unit
            logger.info(
                f"开始实验 [{original_idx}]: dataset={dataset_name}, "
                f"retrieval={retrieval_method}, model={identity.model_id}"
            )
            t0 = time.time()
            try:
                metrics = run_unit(cfg, pipeline)
                elapsed = time.time() - t0
                logger.info(f"实验完成 [{original_idx}]: 耗时 {elapsed:.1f}s")
                logger.debug(f"实验指标 [{original_idx}]: {metrics}")

                results.append(
                    UnitResult(
                        config_index=original_idx,
                        dataset_name=dataset_name,
                        retrieval_method=retrieval_method,
                        status="success",
                        metrics=metrics,
                        elapsed_seconds=elapsed,
                    )
                )
            except Exception as e:
                elapsed = time.time() - t0
                error_msg = f"{type(e).__name__}: {e}"
                logger.error(f"实验失败 [{original_idx}]: {error_msg} (耗时 {elapsed:.1f}s)")

                results.append(
                    UnitResult(
                        config_index=original_idx,
                        dataset_name=dataset_name,
                        retrieval_method=retrieval_method,
                        status="failed",
                        error=error_msg,
                        elapsed_seconds=elapsed,
                    )
                )

                if self._mc.fail_fast:
                    fail_fast_triggered = True

            # 每个 config 执行后清理显存碎片
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 统计 pipeline 加载数
        report = RunReport(
            total=len(configs),
            success=sum(1 for r in results if r.status == "success"),
            skipped=sum(1 for r in results if r.status == "skipped"),
            failed=sum(1 for r in results if r.status == "failed"),
            results=results,
            pipeline_load_count=len(self._pipeline_cache),
        )

        logger.info(
            f"实验批次完成: {report.success}/{report.total} 成功, "
            f"{report.skipped} 跳过, {report.failed} 失败, "
            f"pipeline 加载数: {report.pipeline_load_count}"
        )

        self._run_report = report
        return report

    def get_results(self) -> dict[str, dict | None]:
        """返回最近一次 run 的结果摘要。
        键 = "config_index:dataset_name/retrieval_method"，值为 metrics dict 或 None。
        """
        if self._run_report is None:
            return {}

        return {
            f"{r.config_index}:{r.dataset_name}/{r.retrieval_method}": r.metrics
            for r in self._run_report.results
        }

    def unload(self, identity: PipelineIdentity | None = None) -> None:
        """释放 pipeline 显存。
        Args:
            identity: 指定释放哪个 pipeline；传 None 释放全部（D4）。
        """
        if identity is not None:
            if identity in self._pipeline_cache:
                del self._pipeline_cache[identity]
                logger.info(f"Pipeline 已释放: {identity}")
            else:
                logger.warning(f"Pipeline 不在 cache 中: {identity}")
        else:
            count = len(self._pipeline_cache)
            self._pipeline_cache.clear()
            logger.info(f"全部 Pipeline 已释放 ({count} 个)")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
