# scripts/test_scripts/run_baseline_comparison.py
"""
run_baseline_comparison.py —— RAF 论文零样本矩阵复现入口（test_scripts）
=========================================================================

【定位】对齐文献复现（应用户要求，2026-11-21）：复现论文 Tire, Taga, Idiz,
Oymak (2026)《Retrieval Augmented Time Series Forecasting》(arXiv:2411.08249v2)
的 Table 1/2 零样本矩阵。口径逐项对齐原仓库论文复现配置
（原仓库 configs/new_configs/raf_paper_reproduction.yaml，552 单元）：
    Benchmark I  432 = 6 长序列数据集 × H{10,15,20} × C{50,75,100,150}
                       × 模型{tiny,mini,base} × 算法{naive_raf, no_retrieval}
    Benchmark II 360 = 5 月/季频数据集 × H{3,4,5} × C{10,15,18,21}
                       × 模型{tiny,mini,base} × 算法{naive_raf, no_retrieval}
  （三模型同地位、按 --models 过滤控制展开规模；论文对照仅 t/b 行有意义
   ——论文 Table 行 "m"（作者称 Mini）实为 chronos-t5-tiny，行键映射与
   论文别名见 run_paper_repro.PAPER_ROW_ALIAS / NOTE §6.6。默认实验口径
   tiny，无特别指定不改。）
  （Table 17 微调 24 单元不在本脚本范围：训练编排层 run.py 迁移滞后，
   weights_registry 衔接滞后——见 NOTE 备忘录 §6。）

【与论文的口径对齐清单】（逐项核对原复现配置）
  - 数据集/C/H/频率：附录 I Table 32 口径，见下方 B1/B2 常量区；
  - 检索：naive_raf top_n=1（论文口径，top_n>1 为已知偏差）、step_size=1
    （镜像原仓库硬编码；2026-11-22 决断）、检索窗口几何 Cr/Hr = C/H
    （满足 Cr==C 硬约束）；
  - 划分：仅 series 比例划分 [0.7,0.1,0.2] @ split_seed=42；
    测试切片 = offset=-H 末段锚定（重构 iter_test_windows 天然等价）；
  - 采样：num_samples=20, temperature=1.0, top_k=50, top_p=1.0,
    sampling_seed=42, torch_dtype=bfloat16（CPU 验收可改 float32，身份
    牌随之变化属预期）；
  - 指标：MASE + WQL，quantiles 0.1..0.9；
  - 预测口径：predict_batch_size=64 微批 predict（性能优化口径切换点
    2026-11-21：旧逐切片口径的 zeroshot.json 报废，本矩阵全量重跑）。
  【性能优化适配说明】（src 三件套已合并，本脚本无需感知实现）：
    manager 数据缓存（同数据集 24 个 C/H 单元共享一次加载）、naive_raf
    库外环翻转（PCIe = 1× 库大小）、微批预测自动生效；
  【已知口径残差】（记录，不阻塞复现）：
    - random_retrieval 不在论文矩阵（论文只对比 naive_raf vs 基线），
      扩展口径的三方对比另行安排，不混入本复现结果文件；
    - 重构 MASE 为一阶差分口径（评估子包滞后，TODO 与原仓库 gluonts
      对拍），wQL 严格可比；
    - 原仓库的 NaN mask 分支暂未引入（assemble.py 已注）：个别数据集
      若含缺失值，MASE 可能为 NaN（wQL 不受影响）。

【规模提示】论文矩阵单元众多且 B1 检索库巨大（如 traffic：数百条长序列
  × 数千窗口 / step 8 → 数十万级窗口需嵌入，mini/base 模型）。建议先跑
  B2（月度小库）或用 --max-test / --datasets / --models 缩小首轮规模；
  --max-test 默认 0 = 论文口径全量测试流。

【功能边界】
  做：矩阵展开（代码内构造 UnitConfig，判重/pipeline 缓存/失败隔离由
      manager 承担）→ 批量执行 → 对比汇总（按 基准/数据集/C/H/模型
      分组、逐算法对齐 MASE/wQL/切片数；控制台打印 + CSV 落盘）。
  不做：src 内任何逻辑（纯编排入口）；微调单元（Table 17）；结果的
      深度后处理；环境搭建与依赖安装（按 NOTE 协议，运行与验收由
      用户手动执行）。

【核心函数】
  build_paper_units(result_path)        展开 B1+B2 矩阵 → list[UnitConfig]
  _build_unit(...)                      单组合 → UnitConfig（代码内构造）
  summarize(result_path, summary_path)  读取结果文件 → 分组对照表 + CSV
  _resolve(path)                        相对路径锚定仓库根

【接口】src 对外接口消费：load_experiment_configs 不用（代码内构造）；
  UnitConfig / DataConfig / ChronosConfig / RetrievalConfig /
  EvaluationConfig / SystemConfig（src.config）；ExperimentManager
  （src.experiment.manager）；NO_RETRIEVAL_NAME（src.retrieval.algorithm.
  no_retrieval）；NaiveRafConfig（src.retrieval.algorithm.naive_raf）。

【要点提示】
  - 结果路径默认 results/paper_reproduction/zeroshot.json（与原仓库复现
    配置的落盘位置同名隔离，不污染扩展口径 results）；
  - 判重按全量 UnitConfig 快照：同矩阵重跑直接 skip，--force-rerun 追加；
  - 汇总同时读取文件中的历史记录（含跨轮累积），分组键含模型，可区分；
  - 命令行过滤器只缩规模、不改口径（单元构造与论文配置一一对应）。
"""

import argparse
import csv
import logging
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))   # rag_tsfm 导入前注入仓库根（可编辑安装后为兜底）

from rag_tsfm.config import (
    UnitConfig, DataConfig, ChronosConfig, RetrievalConfig,
    EvaluationConfig, SystemConfig,
)
from rag_tsfm.experiment.manager import ExperimentManager
from rag_tsfm.retrieval.algorithm.no_retrieval import NO_RETRIEVAL_NAME
from rag_tsfm.retrieval.algorithm.naive_raf import NaiveRafConfig

logger = logging.getLogger("run_baseline_comparison")

# ---------------------------------------------------------------------------
# 论文矩阵常量（口径对齐原复现配置；改动即偏离论文，请勿随意调整）
# ---------------------------------------------------------------------------
B1_DATASETS = {                          # Benchmark I：长序列（hourly/daily）
    "ETTh":                {"hf_repo": "autogluon/chronos_datasets_extra", "freq": "H"},
    "monash_weather":      {"hf_repo": "autogluon/chronos_datasets",       "freq": "D"},      # 数据真实频率=日度（fail-loud 守卫实测拦截确认：pd.infer_freq='D'；Monash weather 为 3010 条日序列——2026-11-26 修正，早前误设 10min/H 均错）
    "monash_traffic":      {"hf_repo": "autogluon/chronos_datasets",       "freq": "H"},
    "monash_fred_md":      {"hf_repo": "autogluon/chronos_datasets",       "freq": "M"},
    "monash_covid_deaths": {"hf_repo": "autogluon/chronos_datasets",       "freq": "D"},
    "nn5":                 {"hf_repo": "autogluon/chronos_datasets",       "freq": "D"},
}
B1_H_GRID = [10, 15, 20]
B1_C_GRID = [50, 75, 100, 150]

B2_DATASETS = {                          # Benchmark II：月/季频短序列
    "monash_tourism_monthly":    {"hf_repo": "autogluon/chronos_datasets", "freq": "M"},
    "monash_tourism_quarterly":  {"hf_repo": "autogluon/chronos_datasets", "freq": "Q"},
    "monash_m1_monthly":         {"hf_repo": "autogluon/chronos_datasets", "freq": "M"},
    "uber_tlc_daily":            {"hf_repo": "autogluon/chronos_datasets", "freq": "D"},
    "monash_cif_2016":           {"hf_repo": "autogluon/chronos_datasets", "freq": "M"},
}
B2_H_GRID = [3, 4, 5]
B2_C_GRID = [10, 15, 18, 21]

MODELS = ["amazon/chronos-t5-tiny", "amazon/chronos-t5-mini", "amazon/chronos-t5-base"]
# 三模型同地位（NOTE §6.6 行键决断 2026-11-28）：论文 Table 行 "m"（作者称
# Mini）实为 tiny——tiny 验证 FRED-MD/ETTh wQL -2.2%/-0.4% vs mini
# -26.9%/-9.4%；后续实验无特别指定一律用 tiny，--models 过滤控制展开规模。
TORCH_DTYPE = "bfloat16"                 # 论文口径（CPU 验收可改 "float32"）
NUM_SAMPLES = 20                         # 论文采样口径
TEMPERATURE = 1.0
CHRONOS_TOP_K = 50
TOP_P = 1.0
SAMPLING_SEED = 42

ALGORITHMS = [NO_RETRIEVAL_NAME, "naive_raf"]   # 论文只对比这两方
RETRIEVAL_TOP_K = 1                      # 论文口径 top_n=1（禁 top_n>1）
RETRIEVAL_STEP_SIZE = 1                  # 镜像原仓库 find_best_matches_full_series_batch
                                         #   硬编码 step_size=1（原注释"论文口径取 8"
                                         #   有误——论文/公开仓库均无 stride=8 依据；
                                         #   决断 2026-11-22，与 stride-1 运行日志
                                         #   156,249 窗口互证）

SPLIT_METHOD = "series"                  # 论文唯一划分口径
SPLIT_RATIOS = [0.7, 0.1, 0.2]
SPLIT_SEED = 42

PREDICT_BATCH_SIZE = 64                  # 预测微批口径（口径切换点 2026-11-21：
                                         #   旧逐切片口径作废、历史结果报废重跑）

DEFAULT_RESULT_FILE = "results/paper_reproduction/zeroshot.json"


def _resolve(path) -> Path:
    """相对路径锚定仓库根（与冒烟脚本同口径）。"""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _build_unit(benchmark, ds_name, ds_spec, h, c, model, algorithm, result_path,
                num_rolls=1, distance=None) -> UnitConfig:
    """单组合 → UnitConfig（与原复现配置的单元一一对应，代码内构造）。"""
    if algorithm == NO_RETRIEVAL_NAME:
        retrieval = RetrievalConfig(name=NO_RETRIEVAL_NAME)   # 其余参数 None 约定
        n_raf_config = None
    elif algorithm == "naive_raf":
        retrieval = RetrievalConfig(
            name="naive_raf", top_k=RETRIEVAL_TOP_K,          # 论文 top_n=1
            context_length=c, prediction_length=h,            # Cr/Hr = C/H
        )
        n_raf_config = NaiveRafConfig(step_size=RETRIEVAL_STEP_SIZE)
    else:
        raise ValueError(f"论文矩阵不含算法: {algorithm}")

    return UnitConfig(
        data=DataConfig(
            dataset_name=ds_name, hf_repo=ds_spec["hf_repo"],
            context_length=c, prediction_length=h, freq=ds_spec["freq"],
            split_method=SPLIT_METHOD, split_ratios=SPLIT_RATIOS,
            split_seed=SPLIT_SEED,
        ),
        chronos=ChronosConfig(
            model_id=model, torch_dtype=TORCH_DTYPE,
            num_samples=NUM_SAMPLES, temperature=TEMPERATURE,
            top_k=CHRONOS_TOP_K, top_p=TOP_P,
            sampling_seed=SAMPLING_SEED,
        ),
        retrieval=retrieval,
        result_path=result_path,
        algorithm=n_raf_config,
        evaluation=EvaluationConfig(
            max_test=0, predict_batch_size=PREDICT_BATCH_SIZE,
            num_rolls=num_rolls, distance=distance,   # 测试切片滚动口径（身份牌字段）
        ),
                                                              # max_test=0 = 全量测试流
                                                              #   （论文口径）；微批 64
                                                              #   为批化口径切换后的新身份
    )


def build_paper_units(result_path: str, benchmark: str, dataset_filter, model_filter,
                      max_test: int, num_rolls: int = 1, distance=None):
    """展开论文零样本矩阵 → list[UnitConfig]（过滤器只缩规模不改口径）。"""
    benchmarks = {"b1": ("B1", B1_DATASETS, B1_H_GRID, B1_C_GRID),
                  "b2": ("B2", B2_DATASETS, B2_H_GRID, B2_C_GRID)}
    if benchmark == "both":
        selected = list(benchmarks.values())
    else:
        selected = [benchmarks[benchmark]]

    units = []
    for bench_name, datasets, h_grid, c_grid in selected:
        for ds_name, ds_spec in datasets.items():
            if dataset_filter and not any(f in ds_name for f in dataset_filter):
                continue
            for h in h_grid:
                for c in c_grid:
                    for model in MODELS:
                        if model_filter and not any(f in model for f in model_filter):
                            continue
                        for algorithm in ALGORITHMS:
                            unit = _build_unit(bench_name, ds_name, ds_spec, h, c, model,
                                               algorithm, result_path,
                                               num_rolls=num_rolls, distance=distance)
                            unit.evaluation.max_test = max_test   # 0 = 论文全量口径
                            units.append(unit)
    return units


def summarize(result_path, summary_path):
    """读取结果 JSON → 按（基准/数据集/C/H/模型）分组逐算法对照 → 打印 + CSV。"""
    records = json_load(result_path)
    if not records:
        logger.info("结果文件暂无记录，跳过汇总")
        return
    groups = defaultdict(dict)
    for rec in records:
        cfg = rec.get("config", {})
        data = cfg.get("data", {})
        key = (data.get("dataset_name"), data.get("context_length"),
               data.get("prediction_length"), cfg.get("chronos", {}).get("model_id"))
        algo = rec.get("retrieval_method")
        groups[key][algo] = (rec.get("metrics", {}), len(rec.get("slice_results", [])))

    print("\n========== 论文零样本复现汇总（MASE / wQL，越低越好） ==========")
    rows = []
    for (ds, c, h, model) in sorted(groups, key=str):
        print(f"\n[{ds}] C={c} H={h} model={model.split('/')[-1]}")
        print(f"  {'algorithm':<20}{'MASE':>12}{'wQL':>12}{'n_slices':>10}")
        for algo, (metrics, n) in groups[(ds, c, h, model)].items():
            print(f"  {algo:<20}{metrics.get('MASE', float('nan')):>12.4f}"
                  f"{metrics.get('wQL', float('nan')):>12.4f}{n:>10}")
        for algo, (metrics, n) in groups[(ds, c, h, model)].items():
            rows.append({
                "dataset": ds, "C": c, "H": h, "model": model,
                "retrieval_method": algo,
                "MASE": metrics.get("MASE"), "wQL": metrics.get("wQL"),
                "n_slices": n,
            })

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n汇总已写入: {summary_path}")


def json_load(path):
    import json
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []
    except json.JSONDecodeError as e:
        logger.warning(f"结果文件损坏，汇总跳过: {path} ({e})")
        return []


def main():
    parser = argparse.ArgumentParser(description="RAF 论文零样本矩阵复现（对齐文献口径）")
    parser.add_argument("--benchmark", choices=["b1", "b2", "both"], default="both",
                        help="只跑某基准（默认 both；B1 检索库巨大，首轮建议 b2）")
    parser.add_argument("--datasets", default="",
                        help="逗号分隔的数据集名子串过滤（如 monash_m1_monthly,nn5）")
    parser.add_argument("--models", default="",
                        help="逗号分隔的模型名子串过滤（如 mini 或 base）")
    parser.add_argument("--max-test", type=int, default=0,
                        help="每单元测试切片上限（0 = 论文口径全量；冒烟可设小值）")
    parser.add_argument("--num-rolls", type=int, default=1,
                        help="每测试序列滚动窗口数（1=论文单窗口径；>1=噪声诊断口径）")
    parser.add_argument("--distance", type=int, default=None,
                        help="滚动步长（缺省=H，相邻窗口真值不重叠；<H 时真值重叠）")
    parser.add_argument("--result-file", default=DEFAULT_RESULT_FILE,
                        help="结果累积文件（相对路径锚定仓库根）")
    parser.add_argument("--device", default="cuda", help="Chronos 推理设备（如 cuda:3 / cpu）")
    parser.add_argument("--devices", default="",
                        help="多设备列表（逗号分隔，如 cuda:2,cuda:5,cuda:7；"
                             "每设备一个 worker 进程，动态分发；留空 = 单设备 "
                             "--device 路径。设备是执行资源不进身份牌——增减"
                             "不影响判重与历史结果）")
    parser.add_argument("--lib-build-batch-size", type=int, default=256, help="建库向量映射批大小")
    parser.add_argument("--force-rerun", action="store_true", help="关闭判重强制重跑")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    result_path = _resolve(args.result_file)
    summary_path = result_path.with_name(result_path.stem + "_summary.csv")

    # --- ① 展开论文矩阵 ---------------------------------------------------------
    units = build_paper_units(
        str(result_path), args.benchmark,
        [s for s in args.datasets.split(",") if s],
        [s for s in args.models.split(",") if s],
        args.max_test,
        num_rolls=args.num_rolls, distance=args.distance,
    )
    logger.info(f"矩阵展开: {len(units)} 单元 (num_rolls={args.num_rolls}, "
                f"distance={args.distance or 'H'})")
    for unit in units:   # 结果落盘目标锚定仓库根
        unit.result_path = str(_resolve(unit.result_path))
    logger.info(f"① 矩阵展开完成: {len(units)} 个单元（过滤后；三模型全量 792）")

    # --- ② 系统参数构造 -----------------------------------------------------------
    # 多卡执行拓扑（决断 2026-11-27）：--devices 逗号分隔透传（每设备一个
    # spawn worker）；留空 = 单设备 --device 兼容路径（devices=None），行为
    # 与多卡改造前逐字一致。设备是执行资源，不进身份牌。
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    if devices:
        system_config = SystemConfig(
            devices=devices, chronos_device=devices[0],
            lib_build_batch_size=args.lib_build_batch_size,
        )
    else:
        system_config = SystemConfig(
            chronos_device=args.device,
            lib_build_batch_size=args.lib_build_batch_size,
        )
    logger.info(f"② 系统参数: devices={system_config.devices or [system_config.chronos_device]}, "
                f"lib_build_batch_size={system_config.lib_build_batch_size}")

    # --- ③ 批量执行 ---------------------------------------------------------------
    manager = ExperimentManager(units, system_config)
    manager.run(skip=not args.force_rerun)

    # --- ④ 对比汇总 ---------------------------------------------------------------
    logger.info(f"④ 结果文件: {result_path}")
    summarize(result_path, summary_path)


if __name__ == "__main__":
    main()
