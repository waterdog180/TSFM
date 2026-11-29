# scripts/test_scripts/run_paper_repro.py
"""
run_paper_repro.py —— 论文 Table 1/2 一比一复现执行 + 逐格核验入口
====================================================================

【定位】在 run_baseline_comparison.py 的矩阵展开（三模型同地位：B1 432 +
B2 360 = 792 单元；论文对照仅 t/b 行有意义——论文行 "m" 实为 tiny）之上
做三件事（应用户"先准确复现、再核验"的流程要求，2026-11-23）：
  1. 以论文口径锁死测试切片参数：num_rolls=1、distance=20（镜像原仓库
     benchmark yaml；单窗下 distance 惰性）——核验期间禁用多窗诊断口径；
  2. 复用主线 build_paper_units 展开矩阵（**零漂移**：数据集/C/H/算法/
     采样/划分全部继承主线常量），ExperimentManager 批量执行（判重/
     失败隔离沿用）；结果与主线共用同一结果文件（记录带身份牌，可混合）；
  3. 聚合到 Table 1/2 形状（每格 = H 三格均值）并与**论文数值逐格对照**
     （论文数值从 PDF 提取内嵌于本脚本），打印 + CSV 落盘；含 Average 列
     的 gmean 相对分复算（口径 = compute_scores.py：gmean_d( RAF_d/Base_d )）。

【论文报告的可核验数据清单】
  可一比一核验（本脚本覆盖）：
    - Table 1（B1 零样本）：6 数据集 × C{50,75,100,150} × {t,m,b}×{RAF,Base}
      × {WQL,MASE}，格 = H{10,15,20} 均值（行键映射见 PAPER_ROW_ALIAS：
      t 对照论文行 m，m 为真实 mini 审计对照行无论文数值，b 对照论文 b）；
    - Table 2（B2 零样本）：5 数据集 × C{10,15,18,21} × 同上，H{3,4,5}；
  二阶核验目标（本脚本不展开，附录 F 逐 H 全表）；
  不可一比一核验（模型层/编排层滞后或非 Chronos 范围）：
    - Table 3（四 TSFM 架构对比：Moirai/TimesFM/Lag-Llama）、Table 17
      （微调）、Figure 1-2（合成实验）、附录 G（腐蚀鲁棒性）。

【论文数值提取说明】Table 1/2 数值取自 arXiv:2411.08249v2 PDF 版式文本
  逐格转录（pdftotext -layout）；转录时以"每 C 块 4 行（m-RAF/m-Base/
  b-RAF/b-Base）× 6/5 数据集 × 2 指标"交叉校验。Average 列论文原文未
  完整提取，由脚本从表格数值复算（与 compute_scores.py 同口径）。

【预期残差】（对照表如实标注，不视为复现失败——已知口径残差）
  - 评估口径已镜像 gluonts 0.15.1 ev masked 语义（2026-11-26 口径波次 +
    2026-11-28 masked 审计修正，细节见 evaluation 包文件头）：季节性查表 /
    max_history=C 截断 insample / 池化 WQL / NaN 位置级掩蔽均与论文仓库
    同栈同版本，口径性系统偏离已消除；
  - 残余偏差来源 = 采样随机性（论文侧未设种子，本重构逐单元固定
    sampling_seed）与小样本格（ETTh 每格仅 4 切片）；
  - 核验判据 = 逐格相对偏差量级 + RAF/Base 方向一致性；
  - 论文 H∈{10,15} 的 config 未随仓库公开（公开 yaml 仅 H=20/H=5），
    按公开条目规则构造（prediction_length=H、offset=-H、max_history=C、
    num_rolls=1、distance=20 惰性）——规则唯一、无自由度。

【用法】（建议分阶段，规模见 run_baseline_comparison.py 头部提示）
  # 阶段 0：自检聚合与对照逻辑（无 GPU，秒级）
  python scripts/test_scripts/run_paper_repro.py --selftest
  # 阶段 1：ETTh 全量（48 单元）——核验论文 ETTh1 列（注意：论文该列
  #   仅 3-4 个评估切片，见"切片数评估"，核验判据宜宽）
  python scripts/test_scripts/run_paper_repro.py --benchmark b1 \
      --datasets ETTh --device cuda:5
  # 阶段 2：FRED-MD / NN5 / Covid（小库）→ 阶段 3：B2 全量（小库）
  # 阶段 4：Traffic / Weather（大库，步长 1 后检索耗时显著，放最后）
  # 只核验不跑（结果已齐时）：
  python scripts/test_scripts/run_paper_repro.py --verify-only

【功能边界】纯编排入口；不做 src 内逻辑；微调（Table 17）与四 TSFM
  对比（Table 3）不在范围；多窗诊断口径不得混入本结果文件（身份牌
  num_rolls 字段天然隔离，聚合层亦显式过滤）。
"""

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from statistics import geometric_mean

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

# 矩阵与运行时组件全部从主线脚本继承（import 前缀随环境自适配，
# 矩阵口径与主线逐字一致——核验脚本不复制任何矩阵常量）
from run_baseline_comparison import (  # noqa: E402
    build_paper_units, _resolve,
    B1_H_GRID, B1_C_GRID, B2_H_GRID, B2_C_GRID,
    NO_RETRIEVAL_NAME, ExperimentManager, SystemConfig,
)

logger = logging.getLogger("run_paper_repro")

# ---------------------------------------------------------------------------
# 论文报告数值（arXiv:2411.08249v2 Table 1 / Table 2 逐格转录）
# 键：(行, C) → {数据集名(重构命名): (WQL, MASE)}
# 行 = {m,b} × {RAF, Base}；数据集列序 = 论文表格列序
# ---------------------------------------------------------------------------
PAPER_TABLE1 = {
    ("m-RAF", 50):  {"monash_weather": (0.168, 1.677), "monash_traffic": (0.254, 2.114),
                     "ETTh": (0.124, 1.136), "monash_fred_md": (0.164, 0.794),
                     "monash_covid_deaths": (0.011, 12.097), "nn5": (0.210, 0.698)},
    ("m-RAF", 75):  {"monash_weather": (0.167, 1.575), "monash_traffic": (0.250, 2.301),
                     "ETTh": (0.127, 1.312), "monash_fred_md": (0.107, 0.682),
                     "monash_covid_deaths": (0.009, 14.921), "nn5": (0.222, 0.739)},
    ("m-RAF", 100): {"monash_weather": (0.167, 1.505), "monash_traffic": (0.256, 2.798),
                     "ETTh": (0.095, 1.167), "monash_fred_md": (0.113, 0.685),
                     "monash_covid_deaths": (0.008, 11.781), "nn5": (0.200, 0.642)},
    ("m-RAF", 150): {"monash_weather": (0.163, 1.094), "monash_traffic": (0.246, 1.973),
                     "ETTh": (0.108, 0.979), "monash_fred_md": (0.069, 0.441),
                     "monash_covid_deaths": (0.008, 11.491), "nn5": (0.199, 0.618)},
    ("m-Base", 50):  {"monash_weather": (0.173, 1.729), "monash_traffic": (0.253, 1.994),
                      "ETTh": (0.148, 1.250), "monash_fred_md": (0.191, 0.940),
                      "monash_covid_deaths": (0.015, 12.362), "nn5": (0.212, 0.702)},
    ("m-Base", 75):  {"monash_weather": (0.173, 1.606), "monash_traffic": (0.266, 2.400),
                      "ETTh": (0.142, 1.369), "monash_fred_md": (0.164, 0.791),
                      "monash_covid_deaths": (0.012, 15.574), "nn5": (0.223, 0.729)},
    ("m-Base", 100): {"monash_weather": (0.172, 1.507), "monash_traffic": (0.267, 2.854),
                      "ETTh": (0.144, 1.457), "monash_fred_md": (0.131, 0.724),
                      "monash_covid_deaths": (0.010, 11.456), "nn5": (0.205, 0.670)},
    ("m-Base", 150): {"monash_weather": (0.166, 1.070), "monash_traffic": (0.261, 2.058),
                      "ETTh": (0.163, 1.253), "monash_fred_md": (0.070, 0.497),
                      "monash_covid_deaths": (0.012, 11.401), "nn5": (0.193, 0.597)},
    ("b-RAF", 50):  {"monash_weather": (0.158, 1.667), "monash_traffic": (0.225, 2.123),
                     "ETTh": (0.067, 0.871), "monash_fred_md": (0.045, 0.660),
                     "monash_covid_deaths": (0.009, 8.822), "nn5": (0.171, 0.552)},
    ("b-RAF", 75):  {"monash_weather": (0.158, 1.574), "monash_traffic": (0.231, 2.274),
                     "ETTh": (0.057, 0.837), "monash_fred_md": (0.045, 0.613),
                     "monash_covid_deaths": (0.008, 13.892), "nn5": (0.150, 0.519)},
    ("b-RAF", 100): {"monash_weather": (0.162, 1.500), "monash_traffic": (0.226, 2.827),
                     "ETTh": (0.048, 0.815), "monash_fred_md": (0.091, 0.603),
                     "monash_covid_deaths": (0.006, 10.699), "nn5": (0.155, 0.490)},
    ("b-RAF", 150): {"monash_weather": (0.166, 1.132), "monash_traffic": (0.223, 2.029),
                     "ETTh": (0.054, 0.693), "monash_fred_md": (0.036, 0.377),
                     "monash_covid_deaths": (0.010, 10.443), "nn5": (0.153, 0.499)},
    ("b-Base", 50):  {"monash_weather": (0.158, 1.784), "monash_traffic": (0.246, 2.319),
                      "ETTh": (0.110, 1.059), "monash_fred_md": (0.209, 0.917),
                      "monash_covid_deaths": (0.021, 10.037), "nn5": (0.196, 0.609)},
    ("b-Base", 75):  {"monash_weather": (0.160, 1.613), "monash_traffic": (0.234, 2.443),
                      "ETTh": (0.117, 1.175), "monash_fred_md": (0.148, 0.710),
                      "monash_covid_deaths": (0.007, 15.343), "nn5": (0.180, 0.577)},
    ("b-Base", 100): {"monash_weather": (0.166, 1.569), "monash_traffic": (0.235, 2.870),
                      "ETTh": (0.127, 1.266), "monash_fred_md": (0.095, 0.675),
                      "monash_covid_deaths": (0.007, 11.345), "nn5": (0.180, 0.533)},
    ("b-Base", 150): {"monash_weather": (0.166, 1.129), "monash_traffic": (0.225, 2.006),
                      "ETTh": (0.122, 1.034), "monash_fred_md": (0.030, 0.464),
                      "monash_covid_deaths": (0.010, 10.907), "nn5": (0.185, 0.533)},
}
PAPER_TABLE2 = {
    ("m-RAF", 10): {"monash_tourism_monthly": (0.190, 0.797), "monash_tourism_quarterly": (0.146, 2.319),
                    "monash_m1_monthly": (0.174, 1.277), "uber_tlc_daily": (0.221, 1.234),
                    "monash_cif_2016": (0.055, 1.259)},
    ("m-RAF", 15): {"monash_tourism_monthly": (0.576, 2.411), "monash_tourism_quarterly": (0.092, 1.238),
                    "monash_m1_monthly": (0.170, 1.324), "uber_tlc_daily": (0.183, 1.112),
                    "monash_cif_2016": (0.051, 1.180)},
    ("m-RAF", 18): {"monash_tourism_monthly": (0.176, 1.629), "monash_tourism_quarterly": (0.090, 1.046),
                    "monash_m1_monthly": (0.160, 1.121), "uber_tlc_daily": (0.173, 0.983),
                    "monash_cif_2016": (0.056, 0.812)},
    ("m-RAF", 21): {"monash_tourism_monthly": (0.086, 1.271), "monash_tourism_quarterly": (0.089, 1.134),
                    "monash_m1_monthly": (0.155, 1.073), "uber_tlc_daily": (0.159, 0.990),
                    "monash_cif_2016": (0.053, 0.867)},
    ("m-Base", 10): {"monash_tourism_monthly": (0.613, 0.931), "monash_tourism_quarterly": (0.214, 3.066),
                     "monash_m1_monthly": (0.201, 1.300), "uber_tlc_daily": (0.271, 1.369),
                     "monash_cif_2016": (0.056, 1.136)},
    ("m-Base", 15): {"monash_tourism_monthly": (0.543, 2.278), "monash_tourism_quarterly": (0.134, 1.510),
                     "monash_m1_monthly": (0.168, 1.300), "uber_tlc_daily": (0.215, 1.235),
                     "monash_cif_2016": (0.060, 1.290)},
    ("m-Base", 18): {"monash_tourism_monthly": (0.357, 1.736), "monash_tourism_quarterly": (0.126, 1.263),
                     "monash_m1_monthly": (0.168, 1.155), "uber_tlc_daily": (0.203, 1.092),
                     "monash_cif_2016": (0.057, 0.963)},
    ("m-Base", 21): {"monash_tourism_monthly": (0.287, 1.317), "monash_tourism_quarterly": (0.095, 1.163),
                     "monash_m1_monthly": (0.160, 1.120), "uber_tlc_daily": (0.167, 1.044),
                     "monash_cif_2016": (0.066, 0.927)},
    ("b-RAF", 10): {"monash_tourism_monthly": (0.459, 0.859), "monash_tourism_quarterly": (0.101, 1.467),
                    "monash_m1_monthly": (0.170, 1.280), "uber_tlc_daily": (0.212, 1.171),
                    "monash_cif_2016": (0.070, 1.281)},
    ("b-RAF", 15): {"monash_tourism_monthly": (0.279, 2.631), "monash_tourism_quarterly": (0.085, 1.166),
                    "monash_m1_monthly": (0.159, 1.300), "uber_tlc_daily": (0.188, 1.078),
                    "monash_cif_2016": (0.060, 1.293)},
    ("b-RAF", 18): {"monash_tourism_monthly": (0.135, 1.584), "monash_tourism_quarterly": (0.088, 1.071),
                    "monash_m1_monthly": (0.170, 1.071), "uber_tlc_daily": (0.143, 0.892),
                    "monash_cif_2016": (0.057, 1.026)},
    ("b-RAF", 21): {"monash_tourism_monthly": (0.074, 1.213), "monash_tourism_quarterly": (0.080, 1.013),
                    "monash_m1_monthly": (0.157, 0.930), "uber_tlc_daily": (0.146, 0.936),
                    "monash_cif_2016": (0.048, 0.724)},
    ("b-Base", 10): {"monash_tourism_monthly": (0.562, 0.888), "monash_tourism_quarterly": (0.093, 1.203),
                     "monash_m1_monthly": (0.180, 1.298), "uber_tlc_daily": (0.272, 1.394),
                     "monash_cif_2016": (0.073, 1.310)},
    ("b-Base", 15): {"monash_tourism_monthly": (0.320, 2.688), "monash_tourism_quarterly": (0.091, 1.188),
                     "monash_m1_monthly": (0.167, 1.307), "uber_tlc_daily": (0.186, 1.134),
                     "monash_cif_2016": (0.064, 1.373)},
    ("b-Base", 18): {"monash_tourism_monthly": (0.371, 1.696), "monash_tourism_quarterly": (0.095, 1.124),
                     "monash_m1_monthly": (0.175, 1.117), "uber_tlc_daily": (0.188, 1.005),
                     "monash_cif_2016": (0.060, 1.044)},
    ("b-Base", 21): {"monash_tourism_monthly": (0.370, 1.331), "monash_tourism_quarterly": (0.086, 1.113),
                     "monash_m1_monthly": (0.174, 1.077), "uber_tlc_daily": (0.156, 0.986),
                     "monash_cif_2016": (0.047, 0.924)},
}

PAPER_TABLES = {"b1": (PAPER_TABLE1, B1_H_GRID, B1_C_GRID),
                "b2": (PAPER_TABLE2, B2_H_GRID, B2_C_GRID)}
# 论文表格列名 ↔ 重构数据集名（打印对照用）
PAPER_COLUMN = {
    "monash_weather": "Weather", "monash_traffic": "Traffic", "ETTh": "ETTh1",
    "monash_fred_md": "FRED-MD", "monash_covid_deaths": "Covid Deaths", "nn5": "NN5",
    "monash_tourism_monthly": "Tourism (M.)", "monash_tourism_quarterly": "Tourism (Q.)",
    "monash_m1_monthly": "M1 (M.)", "uber_tlc_daily": "Uber TLC", "monash_cif_2016": "CIF-2016",
}
METRICS = ("wQL", "MASE")   # 展示序：WQL 在前（与论文列序一致）
# 论文行别名（行键决断 2026-11-28，NOTE §6.6）：论文 Table 行 "m"（作者称
# Mini）实为 chronos-t5-tiny——核验层 tiny 行键 "t" 对照论文行键 "m"；
# 真实 mini 行键 "m" 无论文对照（论文不含真实 mini 行），仅作审计对照。
PAPER_ROW_ALIAS = {"t": "m"}
# 各基准的数据集遍历序（Average 列 gmean 的分子序；与论文列序一致）
PAPER_BENCH_DATASETS = {
    "b1": ["monash_weather", "monash_traffic", "ETTh", "monash_fred_md",
           "monash_covid_deaths", "nn5"],
    "b2": ["monash_tourism_monthly", "monash_tourism_quarterly", "monash_m1_monthly",
           "uber_tlc_daily", "monash_cif_2016"],
}


def _model_key(model_id: str):
    """model_id → 行键（三模型同地位，NOTE §6.6 行键决断 2026-11-28）：
    tiny→"t"（论文行 "m" 的真实底本）、mini→"m"（真实 mini，审计对照行）、
    base→"b"；其余返回 None（论文矩阵外模型）。"""
    if model_id.endswith("tiny"):
        return "t"
    if model_id.endswith("mini"):
        return "m"
    if model_id.endswith("base"):
        return "b"
    return None


def _algo_key(retrieval_method: str):
    """retrieval_method → 论文行后缀（RAF/Base）；其余 None。"""
    if retrieval_method == "naive_raf":
        return "RAF"
    if retrieval_method == NO_RETRIEVAL_NAME:
        return "Base"
    return None


def collect_units(records):
    """结果记录 → {(ds, m, algo, C, H): (metrics, n_slices)}。

    只收论文口径记录（evaluation.num_rolls == 1 齐全；旧格式无此字段
    一并排除——身份牌口径切换后旧记录全量报废）；同键多次记录取
    最后一条（重跑追加语义）。
    """
    units, skipped = {}, 0
    for rec in records:
        cfg = rec.get("config", {})
        ev = cfg.get("evaluation", {})
        if ev.get("num_rolls") != 1:
            skipped += 1
            continue
        data = cfg.get("data", {})
        model = _model_key(cfg.get("chronos", {}).get("model_id", ""))
        algo = _algo_key(rec.get("retrieval_method", ""))
        if model is None or algo is None:
            skipped += 1
            continue
        key = (data.get("dataset_name"), model, algo,
               data.get("context_length"), data.get("prediction_length"))
        units[key] = (rec.get("metrics", {}), len(rec.get("slice_results", [])))
    return units, skipped


def aggregate_cell(units, ds, model, algo, c, h_grid):
    """Table 1/2 单格：H 三格均值（任一 H 缺失 → None）。返回 (cell, n_slices)。"""
    vals = [units.get((ds, model, algo, c, h)) for h in h_grid]
    if any(v is None for v in vals):
        return None, sum(v[1] for v in vals if v is not None)
    n = sum(v[1] for v in vals)
    return ({m: sum(v[0][m] for v in vals) / len(vals) for m in METRICS}, n)


def verify_tables(records, benchmark, csv_path):
    """聚合 → 与论文逐格对照 → 控制台打印 + CSV。返回 (done, missing) 格数。"""
    paper_table, h_grid, c_grid = PAPER_TABLES[benchmark]
    units, skipped = collect_units(records)
    if skipped:
        logger.info(f"已排除 {skipped} 条非论文口径/旧格式记录（身份牌过滤）")
    datasets = sorted({k[0] for k in units if k[0] in PAPER_COLUMN})
    rows = []
    done = missing = 0
    for ds in datasets:
        for model in ("t", "m", "b"):
            for algo in ("RAF", "Base"):
                row_key = f"{model}-{algo}"
                note = ("  (真实 mini 审计对照：论文 m 行实为 tiny，对照见 t 行)"
                        if model == "m" else "")
                print(f"\n[{PAPER_COLUMN.get(ds, ds)}] {row_key} "
                      f"(每格 = H{h_grid} 均值){note}")
                print(f"  {'C':>4} | {'WQL ours/paper(dev%)':^34} | "
                      f"{'MASE ours/paper(dev%)':^34} | slices")
                for c in c_grid:
                    cell, n = aggregate_cell(units, ds, model, algo, c, h_grid)
                    if model == "m":
                        ref = None     # 论文无真实 mini 行（论文 m 行实为 tiny）
                    else:
                        paper_row = PAPER_ROW_ALIAS.get(model, model)
                        ref = paper_table.get((f"{paper_row}-{algo}", c), {}).get(ds)
                    if cell is None:
                        missing += 1
                        print(f"  {c:>4} | {'— 缺失 —':^34} | "
                              f"{'—':^34} | {n}")
                        continue
                    done += 1
                    cells = []
                    for m in METRICS:
                        ours = cell[m]
                        if ref is None:
                            cells.append(f"{ours:.4f}/   —    (  —  )")
                            rows.append({"dataset": PAPER_COLUMN.get(ds, ds),
                                         "model": model, "algo": algo, "C": c,
                                         "metric": m, "ours": round(ours, 6),
                                         "paper": None, "rel_dev_pct": None,
                                         "n_slices": n})
                            continue
                        paper = ref[0] if m == "wQL" else ref[1]
                        dev = (ours - paper) / paper * 100 if paper else float("nan")
                        cells.append(f"{ours:.4f}/{paper:.4f} ({dev:+.1f}%)")
                        rows.append({"dataset": PAPER_COLUMN.get(ds, ds), "model": model,
                                     "algo": algo, "C": c, "metric": m,
                                     "ours": round(ours, 6), "paper": paper,
                                     "rel_dev_pct": round(dev, 2), "n_slices": n})
                    print(f"  {c:>4} | {cells[0]:^34} | {cells[1]:^34} | {n}")
    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                               ["dataset", "model", "algo", "C", "metric",
                                "ours", "paper", "rel_dev_pct", "n_slices"])
            w.writeheader()
            w.writerows(rows)
        print(f"\n核验明细已落盘: {csv_path} (完成格 {done}, 缺失格 {missing})")
    else:
        print(f"\n完成格 {done}, 缺失格 {missing}")
    return done, missing


def verify_average(records, benchmark):
    """Average 列复算：对每个 (模型, 算法行, C) 求跨数据集 gmean(RAF_d/Base_d)，
    ours 与 paper 各算一份并并排——对照论文 Table 1/2 的 Average 列
    （口径 = compute_scores.py 的 agg_relative_score）。模型行 = t/b
    （t 经 PAPER_ROW_ALIAS 对照论文行 m）；真实 mini 行（"m"）无论文对照，
    不入 Average。任一数据集格缺失则该行标"—"（Average 语义要求全部
    数据集齐格）。"""
    paper_table, h_grid, c_grid = PAPER_TABLES[benchmark]
    units, _ = collect_units(records)
    datasets = list(PAPER_BENCH_DATASETS[benchmark])
    print(f"\n===== {benchmark.upper()} Average 列（gmean_d(RAF_d/Base_d)，<1 = RAF 更优） =====")
    print("  (行 = t/b；m 行为真实 mini 审计对照，无论文行可对照，不入 Average)")
    for model in ("t", "b"):
        alias_note = "  (论文行别名 m=tiny)" if model == "t" else ""
        print(f"  [{model}-RAF / {model}-Base]{alias_note}")
        print(f"  {'C':>4} | {'WQL ours':>9}{'paper':>8} | {'MASE ours':>10}{'paper':>8}")
        for c in c_grid:
            vals = {}
            for src in ("ours", "paper"):
                ratios = {m: [] for m in METRICS}
                ok = True
                for ds in datasets:
                    raf, _ = aggregate_cell(units, ds, model, "RAF", c, h_grid)
                    base, _ = aggregate_cell(units, ds, model, "Base", c, h_grid)
                    if src == "paper":
                        paper_model = PAPER_ROW_ALIAS.get(model, model)
                        pr = paper_table.get((f"{paper_model}-RAF", c), {}).get(ds)
                        pb = paper_table.get((f"{paper_model}-Base", c), {}).get(ds)
                        raf = {"wQL": pr[0], "MASE": pr[1]} if pr else None
                        base = {"wQL": pb[0], "MASE": pb[1]} if pb else None
                    if raf is None or base is None:
                        ok = False
                        break
                    for m in METRICS:
                        if base[m] <= 1e-12:
                            ok = False
                            break
                        ratios[m].append(raf[m] / base[m])
                vals[src] = {m: (geometric_mean(ratios[m]) if ok and ratios[m] else None)
                             for m in METRICS}
            line = f"  {c:>4} |"
            for m in METRICS:
                o, p = vals["ours"][m], vals["paper"][m]
                line += f" {o:.4f}" if o is not None else f" {'—':>8}"
                line += f"{p:.4f} |" if p is not None else f"{'—':>8} |"
            print(line)


def _fake_record(ds, model_id, algo, c, h, mase, wql, n_slices):
    """自检用最小记录（与 store 落盘 schema 同构的字段子集）。"""
    return {
        "config": {
            "data": {"dataset_name": ds, "context_length": c, "prediction_length": h},
            "chronos": {"model_id": model_id},
            "evaluation": {"num_rolls": 1, "distance": 20},
        },
        "retrieval_method": algo,
        "metrics": {"MASE": mase, "wQL": wql},
        "slice_results": [{}] * n_slices,
    }


def selftest():
    """无 GPU 自检：伪造 ETTh tiny 双算法 × H 三格 × C 两格 → 聚合 + 对照
    （t 行经 PAPER_ROW_ALIAS 对照论文 m-Base 数值，覆盖别名路径）。"""
    import random
    rng = random.Random(42)
    records = []
    base_map = {50: (0.148, 1.250), 75: (0.142, 1.369)}      # 论文 m-Base ETTh
    for c, (wql, mase) in base_map.items():
        for h in (10, 15, 20):
            records.append(_fake_record("ETTh", "amazon/chronos-t5-tiny",
                                        NO_RETRIEVAL_NAME, c, h,
                                        mase * (1 + rng.uniform(-0.1, 0.1)),
                                        wql * (1 + rng.uniform(-0.1, 0.1)), n_slices=4))
            # t-RAF：基线值 ×0.85（模拟论文方向：RAF 更优）
            records.append(_fake_record("ETTh", "amazon/chronos-t5-tiny",
                                        "naive_raf", c, h,
                                        mase * 0.85 * (1 + rng.uniform(-0.1, 0.1)),
                                        wql * 0.85 * (1 + rng.uniform(-0.1, 0.1)), n_slices=4))
    records.append(_fake_record("ETTh", "amazon/chronos-t5-tiny", NO_RETRIEVAL_NAME,
                                50, 20, 9.9, 9.9, n_slices=1))       # 旧格式无 evaluation→被过滤
    records[0]["config"]["evaluation"].pop("num_rolls")              # 再造一条旧格式
    print("========== 自检：聚合 + 逐格对照（伪造 ETTh tiny 记录） ==========")
    verify_tables(records, "b1", csv_path=None)
    verify_average(records, "b1")
    print("\n自检要点：旧格式记录应被过滤（上方日志应有 skipped=1）；"
          "C=50/75 两格应完成、C=100/150 缺失；t 行 RAF dev 应显著为负"
          "（构造值低 15%）；Average 列应出现 t 行（论文行别名 m=tiny）。")


def main():
    parser = argparse.ArgumentParser(
        description="论文 Table 1/2 一比一复现执行 + 逐格核验（矩阵复用主线脚本）")
    parser.add_argument("--benchmark", default="b1", choices=["b1", "b2", "both"])
    parser.add_argument("--datasets", default="",
                        help="逗号分隔的数据集名子串过滤（如 ETTh / monash_fred_md,nn5）")
    parser.add_argument("--models", default="",
                        help="逗号分隔的模型名子串过滤（如 mini 或 base）")
    parser.add_argument("--device", default="cuda",
                        help="单设备兼容参数（--devices 留空时生效；如 cuda:5）")
    parser.add_argument("--devices", default="",
                        help="多设备列表（逗号分隔，如 cuda:2,cuda:5,cuda:7；"
                             "每设备一个 worker 进程，动态分发；留空 = 单设备 "
                             "--device 路径。设备是执行资源不进身份牌——增减"
                             "不影响判重与历史结果）")
    parser.add_argument("--lib-build-batch-size", type=int, default=256)
    parser.add_argument("--result-file", default="results/paper_reproduction/zeroshot.json",
                        help="结果文件（与主线共用；身份牌判重隔离）")
    parser.add_argument("--force-rerun", action="store_true", help="关闭判重强制重跑")
    parser.add_argument("--verify-only", action="store_true",
                        help="跳过实验执行，仅聚合核验")
    parser.add_argument("--selftest", action="store_true",
                        help="无 GPU 自检（伪造记录验证聚合/对照逻辑）")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    if args.selftest:
        selftest()
        return

    result_path = _resolve(args.result_file)
    csv_path = result_path.with_name("table12_verify.csv")

    if not args.verify_only:
        # 论文口径锁死：num_rolls=1、distance=20（镜像原仓库 yaml，单窗惰性）
        units = build_paper_units(
            str(result_path), args.benchmark,
            [s for s in args.datasets.split(",") if s],
            [s for s in args.models.split(",") if s],
            0,                      # max_test=0 = 论文口径全量测试流
            num_rolls=1, distance=20,
        )
        for unit in units:
            unit.result_path = str(_resolve(unit.result_path))
        logger.info(f"论文矩阵（{args.benchmark}）：{len(units)} 单元 "
                    f"(num_rolls=1, distance=20, step_size 镜像原仓库=1)")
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
        logger.info(
            f"系统参数: devices={system_config.devices or [system_config.chronos_device]}, "
            f"lib_build_batch_size={system_config.lib_build_batch_size}"
        )
        manager = ExperimentManager(units, system_config)
        manager.run(skip=not args.force_rerun)

    with open(result_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    benchmarks = ["b1", "b2"] if args.benchmark == "both" else [args.benchmark]
    for bench in benchmarks:
        print(f"\n{'=' * 74}\n===== {bench.upper()}：复现 vs 论文逐格对照 =====\n{'=' * 74}")
        verify_tables(records, bench, str(csv_path))
        verify_average(records, bench)


if __name__ == "__main__":
    main()
