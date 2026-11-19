#!/usr/bin/env python3
"""run_split_comparison.py — 数据划分方法受控对比实验（论文附录口径）。

研究问题
========
控制变量法对比两种数据划分方法（唯一对比变量 = data_config.split_method）：
  series   = 以整条序列为单位随机划分（论文原口径，复现组）
  temporal = 每条序列内部前中后时间划分（新增，对比组；窗口互不跨段）

控制变量（论文附录 B Table 5 / 附录 E / 附录 D 口径，与项目既有复现一致）
  数据集      = 论文 Benchmark I 六数据集中的 temporal 可行子集（见下）
  划分        = 0.7 / 0.1 / 0.2 @ seed 42（Table 5"Database Formation /
                Validation / Testing"行）
  C / H       = 75 / 10（附录 E："context-horizon were fixed to C = 75
                and H = 10"）
  模型        = Chronos-Base（附录 E 同时覆盖 Mini/Base；本实验固定 Base，
                MAX_STEPS=1000 为 Base 档；如需 Mini 改两个常量即可）
  采样        = num_samples 20 / temperature 1.0 / top_k 50 / top_p 1.0
                / sampling_seed 42（附录 B"20 samples 取均值"+ seed 固定）
  指标        = [wql, ase]，分位点 0.1–0.9
  检索        = naive_raf（原研究的 Chronos encoder 嵌入 + L2 逐点距离，
                附录 D.1；top_n=1 附录 D.3；库步长 / 微批 = 项目现行复现
                工作参数 step_size 8 / embed_batch_size 256）——
                不使用 window_encoder 等新增可学习检索算法
  微调        = Advanced RAF 口径（附录 E / Table 5）：上下文派生 2C+H=160、
                min_past 60、epochs 1000（Base）、lr 1e-5、AdamW、linear
                调度、grad_accum 1、dropout 0.2（chronos 训练侧默认）

三种条件（论文 Table 17 的列口径）
  baseline      = 不检索（no_retrieval 零样本）
  naive_raf     = 检索不微调（Naive RAF 零样本）
  advanced_raf  = 检索 + 微调（Advanced RAF：先 FT 训练注册 namespace，
                  后评估单元经 chronos_config.finetune 引用）

数据集（temporal 可行子集，4 个）
  ETTh / monash_weather / monash_traffic（3 个）—— temporal 划分要求
  序列全长 ≥ ceil(C+H+(rolls-1)·d = 85 / valid比例 0.1) = 850（见
  dataset_load._split_within_series 的可行性校验）。论文 Benchmark I
  其余三个数据集实测不可行，排除在对比之外：monash_fred_md（728，
  月度）、monash_covid_deaths（约 187，日度）、nn5（实测 791——
  2026-11-10 train 阶段被划分器 fail-loud 拦下，段长 554/79/158）。

用法（项目根目录；两阶段，先 train 后 eval）
  HF_DATASETS_OFFLINE=1 python scripts/run_split_comparison.py train
      # 6 个 FT 训练（3 数据集 × 2 划分；spec 在内存构建、临时落盘提交）
  HF_DATASETS_OFFLINE=1 python scripts/run_split_comparison.py eval
      # 18 个评估单元（3 数据集 × 2 划分 × 3 条件）经 ExperimentManager 批量执行
  train 阶段可选：--smoke --force --batch-size N --torch-dtype s
  eval  阶段可选：--no-skip（默认 skip_existing=True）

结果（每单元独立 json，满足"result 下单独保存不同文件"）
  results/split_cmp/{数据集}/{划分方法}/{baseline|naive_raf|advanced_raf}.json

评估前置说明：advanced_raf 评估单元依赖 train 阶段注册的 namespace 权重
（V8 提交时解析）——未训练先 eval 会被实验管理器 fail-loud 拦下并列出
待训清单，属预期防护，无需本脚本做任何预判断。
"""
import argparse
import json
import tempfile
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# 论文口径常量（附录 B Table 5 / 附录 E；改动即偏离论文口径，慎重）
# ---------------------------------------------------------------------------
MODEL_ID = "amazon/chronos-t5-base"     # 附录 E 含 Mini/Base 两档；本实验固定 Base
MAX_STEPS = 1000                        # Table 5：Chronos Base 1000 epochs
LEARNING_RATE = 1.0e-05                 # Table 5：Learning Rate 行
CONTEXT_LENGTH = 75                     # 附录 E：C = 75
PREDICTION_LENGTH = 10                  # 附录 E：H = 10
SPLIT_RATIOS = [0.7, 0.1, 0.2]          # Table 5：Database Formation/Validation/Testing
SPLIT_SEED = 42
NUM_ROLLS = 1
DISTANCE = 20
SAMPLING_SEED = 42

SPLIT_METHODS = ["series", "temporal"]  # 对比变量：划分方法的两个水平

RAF_PARAMS = {                          # naive_raf：论文原版检索（encoder + L2）
    "top_n": 1,                         # 附录 D.3：k=1
    "step_size": 8,                     # 项目复现现行工作参数
    "batch_size": 10,
    "embed_batch_size": 256,
}

FT_TRAINING = {                         # Table 5 微调超参（chronos 训练侧）
    "max_steps": MAX_STEPS,
    "learning_rate": LEARNING_RATE,
    "per_device_train_batch_size": 32,
    "gradient_accumulation_steps": 1,
    "save_steps": 100000,
    "log_steps": 100,
    "seed": SPLIT_SEED,
    "lr_scheduler_type": "linear",
    "warmup_ratio": 0.0,
    "shuffle_buffer_length": 100000,
}

DATASETS = {                            # 论文 Benchmark I 的 temporal 可行子集
    "ETTh": "autogluon/chronos_datasets_extra",
    "monash_weather": "autogluon/chronos_datasets",
    "monash_traffic": "autogluon/chronos_datasets",
    # nn5 已排除（2026-11-10 实测序列全长 791 < 850，temporal 段 554/79/158
    # 放不下 85 点实例窗，划分器 fail-loud 拦下；与 fred_md 728 / covid 187
    # 同属不可行集。series 划分的 nn5 FT run 已在注册表中，无引用、无害）
}

NAMESPACE_FMT = "splitcmp_{dataset}_{split}_base_raf"   # FT run 注册身份
RESULT_ROOT = "./results/split_cmp"


# ---------------------------------------------------------------------------
# 单元/Spec 公共段构建（论文口径的单一事实源；无任何分支逻辑）
# ---------------------------------------------------------------------------
def data_config(dataset: str, split: str | None = None) -> dict:
    dc = {
        "name": dataset,
        "hf_repo": DATASETS[dataset],
        "split_seed": SPLIT_SEED,
        "split_ratios": list(SPLIT_RATIOS),
        "offset": -PREDICTION_LENGTH,
        "prediction_length": PREDICTION_LENGTH,
        "num_rolls": NUM_ROLLS,
        "max_history": CONTEXT_LENGTH,
        "distance": DISTANCE,
    }
    if split is not None:
        dc["split_method"] = split
    return dc


def chronos_config() -> dict:
    return {
        "model_id": MODEL_ID,
        "sampling_seed": SAMPLING_SEED,
        "num_samples": 20,
        "temperature": 1.0,
        "top_k": 50,
        "top_p": 1.0,
    }


def evaluation_config(batch_size: int) -> dict:
    return {
        "metrics": ["wql", "ase"],
        "quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        "batch_size": batch_size,
    }


def unit_template(dataset: str, split: str | None = None, eval_batch_size: int = 64) -> dict:
    """评估单元模板（data_config 已含 split_method；retrieval_config 由调用方装配）。"""
    return {
        "data_config": data_config(dataset, split),
        "chronos_config": chronos_config(),
        "evaluation_config": evaluation_config(eval_batch_size),
        "result_path": None,   # 由 config_expander 的路径模板填充
    }


def raf_retrieval_config() -> dict:
    return {"name": "naive_raf", "naive_raf": dict(RAF_PARAMS)}


# ---------------------------------------------------------------------------
# eval 阶段：config_expander 在内存展开 18 个评估单元（无中间文件）
# ---------------------------------------------------------------------------
def build_eval_units() -> list[dict]:
    from RAG_TSFM.config_util import expand_naive_raf, expand_no_retrieval

    units: list[dict] = []
    for dataset in DATASETS:
        # 条件① baseline（不检索）：data_grid 一次展开两种划分方法
        tpl = unit_template(dataset)
        tpl["retrieval_config"] = {"name": "no_retrieval"}
        units += expand_no_retrieval(
            tpl,
            data_grid={"split_method": SPLIT_METHODS},
            result_path_pattern=f"{RESULT_ROOT}/{{split_method}}/{dataset}/baseline.json",
        )

        # 条件② naive_raf（检索不微调）：同上
        tpl = unit_template(dataset)
        tpl["retrieval_config"] = raf_retrieval_config()
        units += expand_naive_raf(
            tpl,
            data_grid={"split_method": SPLIT_METHODS},
            result_path_pattern=f"{RESULT_ROOT}/{{split_method}}/{dataset}/naive_raf.json",
        )

        # 条件③ advanced_raf（检索+微调）：namespace 含划分方法（权重身份），
        # 因此逐划分方法各展一次；评估批大小与 t17 既有单元一致（30）
        for split in SPLIT_METHODS:
            tpl = unit_template(dataset, split, eval_batch_size=300)
            tpl["chronos_config"]["finetune"] = {
                "namespace": NAMESPACE_FMT.format(dataset=dataset, split=split),
                "method": "chronos_sft",
                "augmentation_model_id": None,
                "context_length": None,   # null = 由 C/H 派生 2C+H=160（附录 E）
                "min_past": 60,           # Table 5：Advanced RAF 最小过去步
                "training": dict(FT_TRAINING),
            }
            tpl["retrieval_config"] = raf_retrieval_config()
            units += expand_naive_raf(
                tpl,
                result_path_pattern=f"{RESULT_ROOT}/{split}/{dataset}/advanced_raf.json",
            )
    return units


def stage_eval(args) -> None:
    from RAG_TSFM.config_util import build_experiment_configs
    from RAG_TSFM.pipeline.experiment_manager import ExperimentManager, ManagerConfig

    units = build_eval_units()
    configs = build_experiment_configs(units)
    print(f"评估阶段：{len(configs)} 个单元"
          f"（{len(DATASETS)} 数据集 × {len(SPLIT_METHODS)} 划分 × 3 条件）")

    report = ExperimentManager(
        configs,
        manager_config=ManagerConfig(skip_existing=not args.no_skip),
    ).run()

    for r in report.results:
        print(r.config_index, r.dataset_name, r.retrieval_method, r.status, r.metrics)


# ---------------------------------------------------------------------------
# train 阶段：6 个 FT Spec（内存构建 → 临时落盘提交 → run_finetune 注册）
# ---------------------------------------------------------------------------
def build_ft_specs() -> list[dict]:
    specs = []
    for dataset in DATASETS:
        for split in SPLIT_METHODS:
            specs.append({
                "chronos_finetune": {
                    "namespace": NAMESPACE_FMT.format(dataset=dataset, split=split),
                    "init_model_id": MODEL_ID,
                    "method": "chronos_sft",
                    "augmentation_model_id": None,
                    "data_dir": None,
                    "context_length": None,   # null = 由 C/H 派生（raf → 2C+H=160）
                    "min_past": 60,
                },
                "data_config": data_config(dataset, split),
                "retrieval_config": raf_retrieval_config(),
                "training": dict(FT_TRAINING),
            })
    return specs


def stage_train(args) -> None:
    from RAG_TSFM.training.chronos.run import run_finetune
    from RAG_TSFM.training.chronos.spec import load_finetune_spec

    specs = build_ft_specs()
    print(f"训练阶段：{len(specs)} 个 FT Spec"
          f"（{len(DATASETS)} 数据集 × {len(SPLIT_METHODS)} 划分）")

    with tempfile.TemporaryDirectory() as td:
        for i, spec in enumerate(specs):
            spec_path = Path(td) / f"spec_{i:02d}.yaml"
            spec_path.write_text(
                yaml.safe_dump(spec, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            namespace = spec["chronos_finetune"]["namespace"]
            print(f"[{i + 1}/{len(specs)}] FT 训练：{namespace}")
            report = run_finetune(
                load_finetune_spec(spec_path),
                smoke=args.smoke,
                force=args.force,
                batch_size=args.batch_size,
                torch_dtype=args.torch_dtype,
            )
            print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


# ---------------------------------------------------------------------------
# 入口（两阶段共用；无任何实验判断/处理逻辑）
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="数据划分方法受控对比实验（series vs temporal，论文附录口径）"
    )
    sub = parser.add_subparsers(dest="stage", required=True)

    p_train = sub.add_parser("train", help="FT 训练（advanced_raf 的权重制备）")
    p_train.add_argument("--smoke", action="store_true", help="烟测（max_steps=1）")
    p_train.add_argument("--force", action="store_true", help="同身份已注册仍重训")
    p_train.add_argument("--batch-size", type=int, default=64, help="数据制备查询批")
    p_train.add_argument("--torch-dtype", default="bfloat16")

    p_eval = sub.add_parser("eval", help="24 单元批量评估（ExperimentManager）")
    p_eval.add_argument("--no-skip", action="store_true",
                        help="禁用 skip_existing（默认开启）")

    args = parser.parse_args()
    {"train": stage_train, "eval": stage_eval}[args.stage](args)


if __name__ == "__main__":
    main()
