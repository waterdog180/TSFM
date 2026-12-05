# src/rag_tsfm/experiment/run_unit.py
"""
run_unit.py —— 最小实验单元的"测试引擎"（experiment 子包）
==========================================================

【功能边界】
  做：接收外界加载好的 Chronos 模型实例 pipeline、外界预加载好的数据
      (train_seqs, valid_seqs, test_seqs)、单元实验参数 unit_config 与
      系统参数 system_config，执行测试闭环（三阶段）：
        构建检索管线（工厂统一分发，无分支）→ 建库触发（retrieval 管线
        prepare）→ 批检索（查询收集 + 一次批打分，retrieval 管线
        resolve_hits）→ 微批预测 → 反归一化 → 评估（消费组装完成的
        TestSample）→ 聚合本次单元实验的结果 → 返回完整结果 record
        （纯函数化决断 2026-11-27：本文件只生产 record，落盘归编排层）。
  不做：
      - 数据集的读取、划分与生命周期（统一资源管理决断 2026-11-21：数据
        与模型同归 manager 生命周期管理并注入本文件，本文件零 IO）；
      - 检索链路的一切（候选窗口切片、建库、批量打分、命中还原、增强
        拼接 → retrieval 子包；本文件只消费拼接完成的 TestSample，
        对检索算法零分支、零感知）；
      - Chronos 模型的加载与生命周期管理（manager 职责）；
      - UnitConfig / SystemConfig 的定义（src/config；消费字段见"接口"一节）；
      - 实验结果的存储与判重（src/result 子包）——落盘时机与并发安全归
        编排层（record 返回后由 worker/编排侧经 store 的 flock 追加，
        决断 2026-11-27）；
      - 批量实验编排与断点续跑（manager 模块的职责）。

【核心函数】
  run_unit(unit_config, system_config, pipeline, data) -> dict
                            最小实验单元：三阶段测试闭环（预测/检索/评估
                            串联），返回完整结果 record（身份牌快照 +
                            逐切片充分统计量 + 单元级聚合指标）。
  _set_sampling_seed(seed)  预测前固定 Chronos 采样专属种子；
  _denormalize_predictions  采样分位数（归一化域）→ 真实尺度；
  评估口径                  迁出至 src/evaluation（决断 2026-11-26 + masked
                            语义修正 2026-11-28：MASE/WQL 的 gluonts 0.15.1 ev
                            镜像口径——池化 WQL / pinball 损失形 / seasonality
                            查表 / max_history=C 截断 insample / 标签与历史的
                            NaN 位置级 masked 剔除 / 预测 NaN→0 于反归一化后，
                            细节见该包文件头）。

【接口】
  1. UnitConfig（src.config）：消费全量字段——data.*（C/H 等窗口几何，
     数组本身经 data 参数注入）、chronos.*（模型/采样口径）、
     retrieval.*（管线分发）、algorithm.*（算法独立参数）、
     evaluation.max_test / quantiles / predict_batch_size、result_path；
  2. SystemConfig（src.config）：chronos_device（本文件不直接消费，
     loader 侧注入 vendored）、lib_build_batch_size（建库前向微批）；
  3. pipeline：vendored Chronos 管线实例（predict / embed，manager 注入）；
  4. data：(train_seqs, valid_seqs, test_seqs)——**共享只读契约**（manager
     缓存注入，同一数据集的全部单元共享同一数组对象，任何消费方不得
     in-place 修改）。
"""

import logging
import random
import time
from dataclasses import asdict
from datetime import datetime
from itertools import islice

import numpy as np
import torch

from rag_tsfm.config import UnitConfig, SystemConfig
from rag_tsfm.evaluation import aggregate_unit_metrics, get_seasonality, slice_metric_terms
from rag_tsfm.retrieval.factory import build_retrieval_pipeline

logger = logging.getLogger(__name__)


def _set_sampling_seed(seed: int) -> None:
    """预测前固定全部随机源（同一 config 重跑逐位复现）。

    Chronos 的采样预测走 torch 多项式采样：torch.manual_seed 同时覆盖 CPU
    与全部 CUDA 随机生成器；np.random / random 一并固定。种子按用途分离：
    本种子只服务 Chronos 采样；检索算法的随机性（如 random_retrieval）用
    其算法配置里的专属种子，与本种子互不共用、互不重置。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    logger.info(f"采样种子已固定: {seed}")


def _denormalize_predictions(prediction: np.ndarray, mean: float, std: float) -> np.ndarray:
    """把归一化域的采样预测还原回真实尺度（样本各自实例统计量口径）。

    prediction 形状 (num_samples, H)；组装（assemble_context）用查询自身
    的 mean/std 做归一化，预测还原用同一组统计量反变换（论文口径——命中
    片段的统计量绝不外溢到预测还原）。std 为含 1e-7 eps 的口径（与
    assemble._zscore 的归一化分母对称——原仓库 mean_std_values 存的就是
    含 eps 的 std，2026-11-28 审计修正）。尾部 NaN→0（镜像原仓库
    denormalize_predictions 的 torch.nan_to_num(prediction, nan=0.0)
    位置——affine 之后；2026-11-28 审计修正：旧实现置于反归一化之前，
    NaN 统计量切片未按 0.0 计数而是以 NaN 毒化聚合层）。±inf 由默认
    替换为 dtype 极值，numpy 与 torch 语义一致。
    """
    return np.nan_to_num(prediction * std + mean, nan=0.0)


def run_unit(unit_config: UnitConfig, system_config: SystemConfig, pipeline, data) -> dict:
    """执行一个最小实验单元（测试引擎闭环），返回完整结果 record（纯函数）。

    data 为 manager 预加载注入的 (train_seqs, valid_seqs, test_seqs)
    （实验只消费 train/test；valid 留给训练侧）——统一资源管理决断
    2026-11-21：数据与 pipeline 同层注入，本文件零 IO、零加载。
    失败即抛异常：批量层的失败隔离由 manager 承担（try 包裹 + 日志）。
    返回的 record 含全量 UnitConfig 快照（身份牌）与逐切片充分统计量；
    落盘由调用方（编排层）经 result.store 的 flock 追加执行（纯函数化
    决断 2026-11-27：存储时机与并发安全归编排层，本文件不写盘）。
    """
    start_time = datetime.now().isoformat()
    _t0 = time.perf_counter()          # 阶段耗时分解（2026-12-04 性能排查）

    # --- ① 数据注入（manager 缓存注入；共享只读契约，本文件不修改数组） ------
    train_seqs, _, test_seqs = data
    context_length = unit_config.data.context_length
    prediction_length = unit_config.data.prediction_length
    logger.info(
        f"数据就绪: train {len(train_seqs)} 条 / test {len(test_seqs)} 条长序列, "
        f"C={context_length}, H={prediction_length}"
    )

    # MASE 季节性滞后（决断 2026-11-26）：DataConfig.freq 已在加载期与数据
    # 真实频率（pd.infer_freq 镜像）fail-loud 校验一致，此处查表得单元级 lag；
    # seasonality >= len(insample)=C 时 seasonal_error 内部按 gluonts 原样
    # 回落 lag=1（见 src/evaluation/seasonality.py）。
    seasonality = get_seasonality(unit_config.data.freq)

    # --- ② 构建检索管线（工厂按 RetrievalConfig.name 分发，本文件对算法零感知） -
    retrieval_pipeline = build_retrieval_pipeline(
        unit_config.retrieval, unit_config.algorithm, pipeline,
        context_length, prediction_length, system_config.lib_build_batch_size,
    )

    # --- ③ 建库触发（no_retrieval 为空操作，接口统一；建库失败早于推理暴露） ----
    retrieval_pipeline.prepare(train_seqs)
    _t_prepare = time.perf_counter()

    # --- ④ 批检索（管线阶段二）：查询收集 + 一次批打分 --------------------------
    # 预测前固定 Chronos 采样专属种子（同 config 重跑逐位复现）。
    _set_sampling_seed(unit_config.chronos.sampling_seed)
    # max_test 在本侧换算为查询数量上限传入（0 = 全部）——评估域语义留在
    # 本文件，管线/算法只收到纯数量参数（retrieval 不感知评估域）。
    # num_rolls / distance 为测试切片滚动口径（EvaluationConfig 身份牌字段，
    # 决断 2026-11-23），两阶段（批检索 / 样本组装）必须取值逐字一致。
    num_rolls = unit_config.evaluation.num_rolls
    distance = unit_config.evaluation.distance
    hits_list = retrieval_pipeline.resolve_hits(
        test_seqs, query_limit=unit_config.evaluation.max_test,
        num_rolls=num_rolls, distance=distance,
    )
    logger.info(
        f"批检索完成: {len(hits_list)} 个查询已解析命中 "
        f"(num_rolls={num_rolls}, distance={distance})"
    )
    _t_resolve = time.perf_counter()

    # --- ⑤ 微批预测 → 反归一化 → 评估（管线阶段三按微批消费） --------------------
    # predict_batch_size 是口径参数（改变 torch 采样 RNG 消耗顺序，随单元
    # 身份牌走；旧逐切片口径作废）。批内不设异常隔离——单元级失败隔离由
    # manager 承担；批内单条坏序列会波及整批（已知边界，决断 2026-11-21）。
    quantiles = unit_config.evaluation.quantiles
    predict_batch_size = unit_config.evaluation.predict_batch_size
    slice_terms = []
    sample_iter = retrieval_pipeline.iter_test_samples(
        test_seqs, hits_list, num_rolls=num_rolls, distance=distance,
    )
    while True:
        batch = list(islice(sample_iter, predict_batch_size))
        if not batch:
            break
        # 输入侧类型适配：assemble_context 产出 numpy 数组，而 vendored
        # Chronos 的 left_pad_and_stack_1D 只接受 torch.Tensor（逐切片旧实现
        # 同样在此转换）——统一转 fp32 张量后整批传入。
        predictions = pipeline.predict(
            [torch.as_tensor(sample.context, dtype=torch.float32) for sample in batch],
            prediction_length=prediction_length,
            num_samples=unit_config.chronos.num_samples,
            limit_prediction_length=False,
            temperature=unit_config.chronos.temperature,
            top_k=unit_config.chronos.top_k,
            top_p=unit_config.chronos.top_p,
        )
        # vendored predict 返回 SYS_DEVICE 域上的张量 (B, num_samples, H)；
        # 评估层是纯 numpy 数值计算——模型输出 → CPU numpy 的类型适配在
        # 本消费点完成（与输入侧 numpy→torch 适配对称，同属消费职责）。
        predictions = predictions.detach().cpu().numpy()
        for i, sample in enumerate(batch):
            # 按切片各自的 (mean, std) 反归一化（批内统计量互不污染）；
            # 预测 NaN→0 在反归一化之后（2026-11-28 审计修正：镜像原仓库
            # denormalize_predictions 的 nan_to_num 位置，见该函数 docstring）
            pred = _denormalize_predictions(predictions[i], sample.mean, sample.std)  # (num_samples, H)
            slice_terms.append({
                "series_idx": sample.series_idx, "roll": sample.roll,
                **slice_metric_terms(pred, sample.ground_truth, quantiles,
                                     sample.insample, seasonality),
            })

    _t_predict = time.perf_counter()

    # --- ⑥ 聚合本次单元实验结果（gluonts 0.15.1 ev 口径镜像，决断 2026-11-26） --
    # metrics = 论文口径（WQL 池化 Σnum/Σden + pinball；MASE 逐切片 Mean）；
    # summary = 逐切片比值分布的 mean/std/n（诊断用途，非论文口径）。
    metrics, summary = aggregate_unit_metrics(slice_terms)
    logger.info(f"单元实验聚合结果: {metrics}")
    _t_end = time.perf_counter()
    # 阶段耗时分解（性能排查口径：GPU 低利用率的时间去向定位——
    # prepare=建库/现嵌、resolve=批检索打分、predict=微批采样生成、
    # eval=指标聚合、total 含数据注入与组装）
    logger.info(
        f"单元耗时分解: prepare={_t_prepare - _t0:.1f}s "
        f"resolve={_t_resolve - _t_prepare:.1f}s "
        f"predict={_t_predict - _t_resolve:.1f}s "
        f"eval={_t_end - _t_predict:.1f}s "
        f"total={_t_end - _t0:.1f}s")

    # --- ⑦ 组装实验结果 record（纯函数出口，落盘归编排层） ----------------------
    # 列表形态：每条记录自带全量 UnitConfig 快照（身份牌）+ 逐切片充分统计量；
    # 调用方（worker/编排侧）经 result.store 的 flock 追加落盘（决断
    # 2026-11-27）；重新格式化由后续数据处理程序完成（result 子包，滞后）。
    record = {
        "timestamp": datetime.now().isoformat(),
        "dataset": unit_config.data.dataset_name,
        "model_id": unit_config.chronos.model_id,
        "retrieval_method": unit_config.retrieval.name,   # 分发字段
        "start_time": start_time,
        "end_time": datetime.now().isoformat(),
        "config": asdict(unit_config),                    # 全量 UnitConfig 快照（身份牌）
        "metrics": metrics,                               # 单元级聚合指标（论文口径）
        "summary": summary,                               # 逐切片比值分布（诊断）
        "slice_results": slice_terms,                     # 逐切片充分统计量（B1 决断 2026-11-26）
    }

    return record
