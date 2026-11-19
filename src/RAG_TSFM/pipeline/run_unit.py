"""
run_unit.py
职责：
    接收一个 ExperimentConfig（dataclass）和一个预加载好的 ChronosPipeline，
    执行  数据加载 → 预测 → 评估  的完整闭环，返回指标 dict。
设计约定：
    - pipeline 由调用方在循环外加载后传入，本模块不负责模型生命周期。
    - config 统一使用 ExperimentConfig dataclass，不使用原生 dict。
    - 检索增强经算法注册表分发（RAG_TSFM.retrieval.build_algorithm）：
      no_retrieval 为哨兵走 normalize_context 基线；其余算法由注册表
      构建，NN 算法用 ExperimentManager 冻结的 weights_resolution
      加载权重（执行期不查注册表——sweep 内权重世界是相干快照）。
    - generate_sample_forecasts 为模块级普通函数，供 run_unit 及外部调用。
    - 采样种子接线：run_unit 在预测前按 chronos_config.sampling_seed
      固定 random / numpy / torch（含全部 CUDA 生成器）——config 里
      声明的种子即承诺：同 config 重跑逐位复现，skip_existing 的
      "跳过 = 结果一致"语义由此兑现。pipeline 被上层复用时，每个
      实验单元提交前重置种子，单元之间互不串扰。

"""
import logging
import random
from typing import Iterable
import numpy as np
import torch
from tqdm.auto import tqdm

#json save
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from gluonts.ev.metrics import MASE, MeanWeightedSumQuantileLoss
from gluonts.itertools import batcher
from gluonts.model.evaluation import evaluate_forecasts
from gluonts.model.forecast import SampleForecast

from RAG_TSFM.pipeline.chronos_local import ChronosPipeline
from RAG_TSFM.config_util import ExperimentConfig, retrieval_config_snapshot
from RAG_TSFM.dataset_util import load_and_split_dataset
from RAG_TSFM.retrieval import build_algorithm, denormalize_predictions, normalize_context

import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 采样种子接线
# ---------------------------------------------------------------------------
def _set_sampling_seed(seed: int) -> None:
    """按 chronos_config.sampling_seed 固定全部随机源。

    Chronos 的采样预测走 torch 多项式采样：torch.manual_seed 同时覆盖
    CPU 与全部 CUDA 生成器；np.random / random 一并固定，覆盖数据侧
    （如检索库抽样等潜在随机消费方）。
    在 run_unit 内、【预测开始前】调用一次——pipeline 被上层
    ExperimentManager 跨单元复用时，每个单元都从同一确定性起点开始，
    同 config 重跑逐位复现。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # 同时初始化 CPU 与全部 CUDA 随机生成器
    logger.info(f"Sampling seed fixed: {seed}")

# ---------------------------------------------------------------------------
# generate_sample_forecasts
# ---------------------------------------------------------------------------
# 逐批取测试窗口 → 检索增强（注册表分发）→ pipeline.predict → 反归一化
# → 包装为 gluonts SampleForecast（预测起始时间 = 序列 start + 上下文长度）。
# 参数说明：
#   train_df            : 训练集（list of dict），检索增强时的检索数据库
#   retrieval_method    : 检索算法分发键，对应 ExperimentConfig.retrieval_config["name"]
#   test_data_input     : 测试数据输入（Iterable）
#   pipeline            : 预加载的 ChronosPipeline
#   prediction_length   : 预测长度 H
#   batch_size          : 推理批大小
#   num_samples         : 采样路径数
#   retrieval_config    : 检索算法配置 dict，算法私有参数从此处读取
#   weights_resolution  : ExperimentManager 冻结的权重解析快照（NN 算法用；
#                         None = 无权重算法或直接调用未走 manager 的旧路径）
#   **predict_kwargs    : 透传 pipeline.predict 的采样参数（temperature / top_k / top_p）
# 返回：
#   list[SampleForecast]
# ---------------------------------------------------------------------------

def generate_sample_forecasts(
    train_df,
    retrieval_method: str,
    test_data_input: Iterable,
    pipeline: ChronosPipeline,
    prediction_length: int,
    batch_size: int,
    num_samples: int,
    retrieval_config: dict | None = None,
    weights_resolution: dict | None = None,
    **predict_kwargs,
):
    # 算法在批循环【外】构建一次：注册表查表 + Config 挂载 + NN 权重加载
    # （权重加载是大对象操作，绝不放进批循环；no_retrieval 哨兵 → None）。
    # 数值行为对 naive_raf 与旧版逐位一致：algo.augment 委托
    # augment_time_series(train_df, pipeline, context, H, cfg) 同一实现。
    algo = build_algorithm(retrieval_config, weights_resolution) if retrieval_config else None

    # Generate forecast samples
    forecast_samples = []
    for batch in tqdm(batcher(test_data_input, batch_size=batch_size)):
        context = [torch.tensor(entry["target"]) for entry in batch]

        if algo is None:
            # no_retrieval 基线：只做查询上下文实例归一化（与检索路径共用
            # 反归一化接口，保证口径一致）
            context, mean_std_values = normalize_context(context)
        else:
            context, mean_std_values = algo.augment(
                train_df, pipeline, context, prediction_length
            )

        prediction = pipeline.predict(
            context,
            prediction_length=prediction_length,
            num_samples=num_samples,
            limit_prediction_length=False,
            **predict_kwargs,
        )
        prediction = denormalize_predictions(prediction, mean_std_values)
        forecast_samples.append(prediction)
        
    # Convert forecast samples into gluonts SampleForecast objects
    sample_forecasts = []
    forecast_samples = np.concatenate(forecast_samples)
    for item, ts in zip(forecast_samples, test_data_input):
        forecast_start_date = ts["start"] + len(ts["target"])
        sample_forecasts.append(
            SampleForecast(samples=item, start_date=forecast_start_date)
        )
    return sample_forecasts
def _save_experiment_result(config: ExperimentConfig,metrics: dict,start_time: str,end_time: str) -> None:
    result_path = Path(config.result_path)
    result_path.parent.mkdir(parents=True, exist_ok=True)

    if result_path.exists():
        with open(result_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = []
    record = {
        "timestamp": datetime.now().isoformat(),
        "dataset": config.data_config.name,
        "model_id": config.chronos_config.model_id,
        # 溯源链补全（权重维度）：结果 → 用的哪个 run 的权重 → 训练配置 → 数据。
        # - resolved_model_id：Chronos 侧 registry: 引用冻结后的实际路径
        #   （裸 model_id 时与 model_id 相同，显式写出便于统一读取）；
        # - retrieval_weights：检索器权重 {namespace, run_id, fingerprint, ...}，
        #   无权重算法（no_retrieval / naive_raf）为 None。
        # 两者同时是 skip 匹配键的组成部分（决策②：重训自动失效）。
        "resolved_model_id": getattr(config, "resolved_model_id", None) or config.chronos_config.model_id,
        "retrieval_weights": getattr(config, "weights_resolution", None),
        "retrieval_method": config.retrieval_name,
        # 微调参数块（可选）：V8 ③ 参数检索的原始输入，随结果落盘供溯源
        # （解析出的具体 run 由 resolved_model_id 承载；重训自动失效走 skip 匹配）
        "finetune_params": getattr(config.chronos_config, "finetune", None),
        "result_path": config.result_path,
        "start_time": start_time,
        "end_time": end_time,
        "config": {
            "data_config": asdict(config.data_config),
            "chronos_config": asdict(config.chronos_config),
            "retrieval_config": retrieval_config_snapshot(config.retrieval_config),
            "evaluation_config": asdict(config.evaluation_config),
        },
        "metrics": metrics,
    }
    results.append(record)
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Experiment result saved to {result_path}")

# ---------------------------------------------------------------------------
# run_unit — 最小实验单元入口
# ---------------------------------------------------------------------------
# 全部运行参数从 ExperimentConfig 读取；pipeline 由调用方预加载后传入。
#
# 参数说明：
#   config   : ExperimentConfig（含 data / chronos / retrieval / evaluation 四段）
#   pipeline : 预加载的 ChronosPipeline
#
# 返回：
#   dict — evaluate_forecasts 输出的原始指标 dict（如 MASE、WQL 等），
#   不含 dataset / model 等元信息，由上层调用方负责拼装。
# ---------------------------------------------------------------------------
#region run_unit
def run_unit(config: ExperimentConfig, pipeline: ChronosPipeline) -> dict:
    '''
    metrics_path: Path,
    batch_size: int = 30,
    num_samples: int = 20,
    temperature: Optional[float] = None,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    augment: bool = True,
    chronos_model_id: str = "amazon/chronos-t5-base",
    device=SYS_DEVICE,
    torch_dtype: str = "bfloat16",

    '''
    start_time = datetime.now().isoformat()

    dc = config.data_config
    cc = config.chronos_config
    rc = config.retrieval_config
    ec = config.evaluation_config
    retrieval_method = config.retrieval_name
    
    _set_sampling_seed(cc.sampling_seed)

    # --- 数据加载与切分 ---
    valid_data, test_data, train_df = load_and_split_dataset(dc)
    logger.info(
        f"Generating forecasts for {dc.name} "
        f"({len(test_data.input)} time series)"
    )
    # --- 生成预测 ---
    sample_forecasts = generate_sample_forecasts(
        train_df=train_df,
        retrieval_method=rc["name"],
        test_data_input=test_data.input,
        pipeline=pipeline,
        prediction_length=dc.prediction_length,
        batch_size=ec.batch_size,
        num_samples=cc.num_samples,
        retrieval_config=rc,
        weights_resolution=getattr(config, "weights_resolution", None),
        temperature=cc.temperature,
        top_k=cc.top_k,
        top_p=cc.top_p,
    )

    # --- 评估 ---
    logger.info(f"Evaluating forecasts for {dc.name}")
    metrics = (
        evaluate_forecasts(
            sample_forecasts,
            test_data=test_data,
            metrics=[
                MASE(),
                MeanWeightedSumQuantileLoss(ec.quantiles),
            ],
            batch_size=ec.batch_size,
        )
        .reset_index(drop=True)
        .to_dict(orient="records")
    )

    # --- 检索质量指标（T5 开关，retrieval_config 段的自由键） ---
    # 与预测指标同 dict 落盘：retrieval_recall@k / future_mse_top1 / oracle。
    # 开关随 config 快照参与 skip 全等匹配——开开关 = 该单元失效重跑
    # （检索指标必须与同次预测同链路计算，不回填旧结果）。
    if isinstance(rc, dict) and rc.get("retrieval_metrics"):
        _merge_retrieval_quality_metrics(
            config, rc, pipeline, train_df, test_data, dc, ec, metrics
        )

    end_time = datetime.now().isoformat()
    _save_experiment_result(config, metrics[0], start_time, end_time)
    return metrics[0]


def _merge_retrieval_quality_metrics(config, rc, pipeline, train_df, test_data, dc, ec, metrics):
    """计算检索质量指标并并入 metrics[0]（run_unit 的私有辅助）。

    独立重建算法实例（与 generate_sample_forecasts 同一构建口径：同一
    rc + 冻结的 weights_resolution）——预测路径零改动；naive_raf 的库
    嵌入缓存随新实例重建（开关是可选仪器，成本可接受）。
    no_retrieval 开开关 → warning 后跳过（无检索可评，不算错误）。
    """
    from RAG_TSFM.pipeline.retrieval_metrics import compute_retrieval_quality_metrics

    algo = build_algorithm(rc, weights_resolution=getattr(config, "weights_resolution", None))
    if algo is None:
        logger.warning(
            "no_retrieval 单元开启 retrieval_metrics：无检索行为可评估，跳过"
            "（该开关只在检索算法单元上有意义）"
        )
        return
    logger.info(f"Computing retrieval quality metrics for {config.retrieval_name}")
    retrieval_metrics = compute_retrieval_quality_metrics(
        algo,
        train_df=train_df,
        pipeline=pipeline,
        test_data=test_data,
        data_config=dc,
        query_batch_size=ec.batch_size,
    )
    metrics[0].update(retrieval_metrics)


if __name__=="__main__":
    print("运行run_unit实验单元测试")
    from RAG_TSFM.config_util import SYS_DEVICE,load_experiment_configs
    print('加载config')
    config=load_experiment_configs("./configs/new_configs/test_config.yaml")[1]
    dc = config.data_config
    cc = config.chronos_config
    rc = config.retrieval_config
    ec = config.evaluation_config
    print('加载pipeline')
    pipeline = ChronosPipeline.from_pretrained(
        cc.model_id,
        device_map=SYS_DEVICE,
        torch_dtype="bfloat16",
        )
    print("run")
    metrics=run_unit(config,pipeline)
    print("metrics:\n",metrics)