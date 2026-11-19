"""data_prep.py — Chronos 微调数据制备（微调域：样本构造 + arrow 落盘）。

归属（基础开发要求"评估侧 pipeline 不感知微调"）：数据制备是微调流水线
的环节，住 training/chronos；对 pipeline 包只复用其推理组件
（chronos_local.ChronosPipeline），评估侧代码不 import 本模块。
原 pipeline/generate_fine_tune_data.py（旧版：依赖平铺模块
time_series_utils / data_utils，且增强实现与推理实现是【两份代码】）
已随本次重构删除；原 v2 版自 pipeline 迁入本模块。

数据口径（与旧版 shipped 箭头逐项对齐）：
- config_util 加载（experiments YAML，与实验配置同格式）
  → retrieval 注册表构建算法（与 run_unit 完全同一条 augment 代码路径）
  → 数据身份 / 权重 run 溯源随产物落盘；
- 查询源 = valid_data（不用 test，避免泄漏）；检索库 = train_df（与推理
  时同源同划分）；
- RAF：past = [检索段(C+H) + 查询(C)]（经 algo.augment，长 2C+H）；
  baseline：past = [查询(C)]（normalize_context）；
- future = 真实标签 H，用查询上下文的 (mean, std) 归一化——
  与推理时 denormalize_predictions 口径一致（训练-推理一致性）；
- combined = cat(past, 归一化标签)，写 arrow（gluonts ArrowWriter，
  chronos_training/train.py 可直接消费）。

传递依赖记录：每个 arrow 旁写 output_<name>.arrow.meta.json，
记录生成时用的检索算法 / 权重 run_id / data 身份——检索器重训后，
"微调数据是否要重新生成"从拍脑袋变成可查证。

实现要点：
- 检索权重解析走 training.lifecycle.resolve_retrieval_weights——
  与实验提交（V8 ②）共用唯一入口，不自持副本（解析口径漂移是
  数据制备侧最隐蔽的 bug 源之一）；
- 算法参与资格 fail-fast（supports_augment 旗标），不等 augment 调用点；
- 单元制备逻辑抽为 generate_unit_finetune_data：本 CLI（实验 YAML
  逐单元循环）与编排器 run_finetune（FinetuneSpec 现场制备）
  共用同一条代码路径——"CLI 制备的数据"与"编排器制备的数据"
  逐字节同源，data_dir 复用时才有可比性。

用法（独立制备，可选——train_chronos.py 默认现场制备）：
    python -m RAG_TSFM.training.chronos.data_prep \
        --config configs/new_configs/test_config.yaml \
        --output-dir RAF_finetune_datasets_v2
"""

import json
import logging
from datetime import datetime
from pathlib import Path

import torch
import typer
from gluonts.itertools import batcher
from tqdm.auto import tqdm

from RAG_TSFM.config_util import (
    SYS_DEVICE,
    load_experiment_configs,
    retrieval_config_snapshot,
    validate_sys_device,
)
from RAG_TSFM.dataset_util import convert_to_arrow, load_and_split_dataset
from RAG_TSFM.pipeline.chronos_local import ChronosPipeline
from RAG_TSFM.retrieval import (
    NO_RETRIEVAL,
    RETRIEVAL_ALGORITHMS,
    build_algorithm,
    normalize_context,
)
from RAG_TSFM.training.lifecycle import resolve_retrieval_weights, stable_weights_summary
from RAG_TSFM.weights_registry import is_registry_ref, resolve_chronos_model_ref

app = typer.Typer(pretty_exceptions_enable=False)
logger = logging.getLogger(__name__)


def assert_finetune_capable(retrieval_config: dict) -> None:
    """微调数据制备的算法资格检查（fail-fast，GPU 前干掉廉价错误）。

    no_retrieval 哨兵 = baseline 制备，合法；未注册 / 不支持增强的算法
    在这里报错，而不是等到 augment 调用点。
    """
    name = retrieval_config.get("name")
    if name == NO_RETRIEVAL:
        return
    algo_cls = RETRIEVAL_ALGORITHMS.get(name)
    if algo_cls is None:
        raise ValueError(
            f"检索算法 '{name}' 未注册，已注册: {sorted(RETRIEVAL_ALGORITHMS)}"
        )
    if not getattr(algo_cls, "supports_augment", False):
        raise ValueError(
            f"算法 '{name}' 不支持微调数据增强（supports_augment=False）——"
            f"微调制备要求算法实现 augment 并声明增强几何；请换算法或补齐实现"
        )


def generate_finetune_datasets(
    train_df,
    pipeline,
    algo,
    valid_data,
    prediction_length: int,
    batch_size: int,
):
    """生成 Chronos 微调样本：返回 (combined 列表, start_times 列表)。

    combined 每条 = cat(增强上下文, 归一化标签)：
    RAF 长度 2C+H+H，baseline 长度 C+H（与旧版 shipped 箭头口径一致：
    C=75,H=10 → 170 / 85）。
    """
    dataset_samples = []
    start_times_array = []
    for batch in tqdm(batcher(valid_data, batch_size=batch_size)):
        # valid_data 迭代产出 (input, output) 对；查询取 input，标签取 output
        context_array = [torch.tensor(entry[0]["target"]) for entry in batch]
        label_array = [entry[1]["target"] for entry in batch]
        starts = [str(entry[0]["start"]) for entry in batch]

        if algo is None:
            # baseline：查询上下文实例归一化（与推理 no_retrieval 同口径）
            normalized_context, mean_std_values = normalize_context(context_array)
        else:
            # RAF：增强上下文（与推理检索增强同一条代码路径）+ 查询统计量
            normalized_context, mean_std_values = algo.augment(
                train_df, pipeline, context_array, prediction_length
            )

        for context_tensor, label, start, (mean, std) in zip(
            normalized_context, label_array, starts, mean_std_values
        ):
            # 标签用查询上下文统计量归一化 ←→ 推理 denormalize 还原
            normalized_label = (torch.tensor(label) - mean) / std
            combined = torch.cat((context_tensor, normalized_label))
            dataset_samples.append(combined.numpy())
            start_times_array.append(start)
    return dataset_samples, start_times_array


def generate_unit_finetune_data(
    data_config,
    retrieval_config: dict,
    chronos_model_id: str,
    output_dir,
    *,
    batch_size: int = 64,
    torch_dtype: str = "bfloat16",
    pipelines: dict | None = None,
    weights_summary: dict | None = None,
) -> tuple[Path, dict]:
    """单个单元的微调数据制备（本 CLI 与 training.chronos 编排器共用）。

    Args:
        data_config / retrieval_config: 与实验 YAML 同格式的两段
            （retrieval_config 须已挂载算法 Config）。
        chronos_model_id: 数据制备用基座（HF id 或 registry: 引用；
            引用在此解析为可加载路径）。
        output_dir: arrow + meta.json 落盘目录。
        pipelines: 可选的 pipeline 缓存（键 = 原始 model_id 字符串），
            跨单元复用加载；None 时本地建一个单元素缓存。
        weights_summary: 可选，已解析的检索权重（编排器先解析后传入，
            避免双重解析）；None 时本函数内部解析（含待训清单报错）。

    Returns:
        (arrow_path, meta)：meta 为溯源字典（与落盘的 meta.json 同内容）。
    """
    assert_finetune_capable(retrieval_config)

    # 设备校验（fail-loud）：制备全程钉在 SYS_DEVICE 上（pipeline 加载 +
    # 库嵌入缓存构建 + 流式检索，bf16 峰值约 2-3 GiB）；满卡时在入口
    # 拒绝启动，而不是跑数小时后 OOM。下限 4 GiB，覆盖峰值 + 余量。
    validate_sys_device(min_free_mb=4096.0)

    if weights_summary is None:
        weights_summary = resolve_retrieval_weights(retrieval_config, data_config)
    # NN 算法：解析即冻结（与 V8 同口径）；naive / no_retrieval → None

    logger.info(f"制备微调数据: {data_config.name} (retrieval={retrieval_config.get('name')})")
    valid_data, _, train_df = load_and_split_dataset(data_config)

    if pipelines is None:
        pipelines = {}
    # registry 引用 → 解析为可加载路径（缓存键用原始 id，同引用只解析一次）
    if is_registry_ref(chronos_model_id):
        resolution = resolve_chronos_model_ref(chronos_model_id)
        loadable_model_id = str(resolution.artifact_path)
    else:
        loadable_model_id = chronos_model_id
    if chronos_model_id not in pipelines:
        logger.info(f"加载 pipeline: {chronos_model_id}")
        pipelines[chronos_model_id] = ChronosPipeline.from_pretrained(
            loadable_model_id, device_map=SYS_DEVICE, torch_dtype=torch_dtype
        )
    pipeline = pipelines[chronos_model_id]

    algo = build_algorithm(retrieval_config, weights_summary)

    samples, starts = generate_finetune_datasets(
        train_df,
        pipeline,
        algo,
        valid_data,
        prediction_length=data_config.prediction_length,
        batch_size=batch_size,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    arrow_path = out / f"output_{data_config.name}.arrow"
    convert_to_arrow(arrow_path, samples, starts)
    logger.info(f"写入 {arrow_path}（{len(samples)} 条，长度 {len(samples[0])}）")

    # 传递依赖记录：这批微调数据由哪个检索器 run 生成 → 检索器重训可查证。
    # weights 存稳定摘要（无绝对路径）：meta 是身份类记录，路径不是语义。
    meta = {
        "generated_at": datetime.now().isoformat(),
        "source": "RAG_TSFM.training.chronos.data_prep",
        "data_config": {
            "name": data_config.name, "hf_repo": data_config.hf_repo,
            "split_seed": data_config.split_seed, "split_ratios": data_config.split_ratios,
            "max_history": data_config.max_history, "prediction_length": data_config.prediction_length,
            "offset": data_config.offset, "num_rolls": data_config.num_rolls, "distance": data_config.distance,
        },
        "retrieval": {
            "config": retrieval_config_snapshot(retrieval_config),
            "weights": stable_weights_summary(weights_summary),  # None = 无权重算法
        },
        "chronos_model_id": chronos_model_id,
        "n_samples": len(samples),
        "sample_length": len(samples[0]) if samples else None,
    }
    meta_path = out / f"output_{data_config.name}.arrow.meta.json"
    with open(meta_path, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2, ensure_ascii=False)
    logger.info(f"写入溯源元数据 {meta_path}")
    return arrow_path, meta


@app.command()
def main(
    config: str = typer.Option(..., help="实验 YAML（experiments: 列表，与实验配置同格式）"),
    output_dir: str = typer.Option(..., help="输出目录（如 RAF_finetune_datasets_v2）"),
    batch_size: int = typer.Option(64, help="查询批大小"),
    torch_dtype: str = typer.Option("bfloat16", help="pipeline 精度"),
):
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s")
    configs = load_experiment_configs(config)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 按 model_id 去重加载 pipeline（与实验编排同思路）
    pipelines: dict = {}
    for idx, cfg in enumerate(configs):
        dc, cc, rc = cfg.data_config, cfg.chronos_config, cfg.retrieval_config
        logger.info(f"[{idx}] Loading {dc.name} (retrieval={rc.get('name')})")
        generate_unit_finetune_data(
            dc, rc, cc.model_id, out,
            batch_size=batch_size, torch_dtype=torch_dtype, pipelines=pipelines,
        )

    print(f"=== 微调数据生成完成：{len(configs)} 个单元 → {out} ===")


if __name__ == "__main__":
    app()
