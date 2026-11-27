# scripts/analysis/visualize_split_mode.py
"""划分方式对比可视化（不同 C/H × series vs temporal，读实验落盘数据）
======================================================================

【定位】读取 results/split_mode_comparison/split_mode.json（实验入口
run_split_mode_comparison.py 落盘），每个数据集一张图，在 (C,H) 网格上
对比两种数据划分方式下各检索算法的预测表现。不 import rag_tsfm——
结果文件是唯一数据源。

【图结构（每数据集一张 fig_<数据集名>.png）】
  行 = 模型（mini/base），列 = 指标（MASE / wQL）共四面板；
  面板内 x 轴 = (C, H) 条件槽位（C 块间竖虚线分隔），槽内四个柱 =
  [series: 蓝, 橙] | [temporal: 蓝(斜纹), 橙(斜纹)]——颜色区分算法、
  斜纹区分划分方式；**每个划分方式组上方标注 Δ%**（naive_raf 相对
  no_retrieval：绿 = 更低更好 / 红 = 更差 / 灰 NaN）——核心信息 =
  "检索增益随划分方式与 C/H 的变化"。

【去重口径】同 (split_method, C, H, model, algorithm) 取 timestamp 最新。

【运行】（前置：run_split_mode_comparison.py 已产出结果文件）
  python scripts/analysis/visualize_split_mode.py [--result-file ...] [--out-dir ...]
"""

import argparse
import csv
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# 中文标注字体回退：服务器常见 CJK 字体逐个探测，命中即设为默认（防豆腐块）
for _f in ["Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Zen Hei",
           "Microsoft YaHei", "SimHei", "PingFang SC"]:
    if any(_f.lower() in x.name.lower()
           for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_f]
        plt.rcParams["axes.unicode_minus"] = False
        break

METRICS = ["MASE", "wQL"]                       # 两指标（均为越低越好）
MODEL_ORDER = ["mini", "base"]
ALGO_ORDER = ["no_retrieval", "naive_raf", "random"]
ALGO_COLORS = {"no_retrieval": "#4C72B0", "naive_raf": "#DD8452",
               "random": "#55A868"}
SPLIT_ORDER = ["series", "temporal"]
SPLIT_HATCH = {"series": "", "temporal": "//"}
SPLIT_LABELS = {"series": "series (整条列随机拆分)", "temporal": "temporal (前70%建库/后20%测试)"}


def nan_stats(values: list) -> dict:
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return {
        "n": int(arr.size),
        "nan_ratio": float(np.isnan(arr).mean()) if arr.size else 0.0,
        "finite_mean": float(finite.mean()) if finite.size else None,
    }


def load_units(result_file: str) -> list:
    with open(result_file, "r", encoding="utf-8") as f:
        records = json.load(f)
    latest = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        cfg = rec.get("config", {})
        data = cfg.get("data", {})
        key = (rec.get("dataset"), data.get("split_method"),
               data.get("context_length"), data.get("prediction_length"),
               rec.get("model_id"), rec.get("retrieval_method"))
        old = latest.get(key)
        if old is None or str(rec.get("timestamp", "")) > str(old.get("timestamp", "")):
            latest[key] = rec

    units = []
    for (ds, mode, c, h, model_id, algo), rec in latest.items():
        units.append({
            "dataset": ds, "mode": mode, "C": c, "H": h,
            "model": model_id.split("/")[-1].replace("chronos-t5-", ""),
            "algo": algo,
            "metrics": rec.get("metrics", {}),
            "slices": rec.get("slice_results", []),
        })
    return units


def model_order(units: list) -> list:
    present = {u["model"] for u in units}
    return [m for m in MODEL_ORDER if m in present] + sorted(present - set(MODEL_ORDER))


def algo_order(units: list) -> list:
    present = {u["algo"] for u in units}
    return [a for a in ALGO_ORDER if a in present] + sorted(present - set(ALGO_ORDER))


def plot_dataset(units: list, ds: str, out_dir: Path) -> None:
    models = model_order(units)
    algos = algo_order(units)
    unit_stats = {
        (u["mode"], u["C"], u["H"], u["model"], u["algo"]):
            {m: nan_stats([sl.get(m) for sl in u["slices"]]) for m in METRICS}
        for u in units
    }
    combos = sorted({(u["C"], u["H"]) for u in units}, key=lambda t: (t[0], t[1]))
    splits = [s for s in SPLIT_ORDER if s in {u["mode"] for u in units}] + \
             sorted({u["mode"] for u in units} - set(SPLIT_ORDER))

    pair_w = 0.8 / len(splits)               # 每槽位内各划分方式的柱对宽度
    bar_w = pair_w / len(algos)

    fig, axes = plt.subplots(len(models), 2, figsize=(16, 4.8 * len(models)),
                             squeeze=False)
    for ri, model in enumerate(models):
        for ci, metric in enumerate(METRICS):
            ax = axes[ri][ci]
            panel_vals = []
            for u in units:
                if u["model"] != model:
                    continue
                st = unit_stats[(u["mode"], u["C"], u["H"], model, u["algo"])][metric]
                if st["finite_mean"] is not None:
                    panel_vals.append(st["finite_mean"])
            ymax = (max(panel_vals) * 1.20 + 1e-9) if panel_vals else 1.0

            for xi, (c, h) in enumerate(combos):
                for si, mode in enumerate(splits):
                    pair_x0 = xi - 0.4 + si * pair_w
                    pair_vals = []
                    for ai, algo in enumerate(algos):
                        st = unit_stats.get((mode, c, h, model, algo), {}).get(metric)
                        x_pos = pair_x0 + (ai + 0.5) * bar_w
                        v = st["finite_mean"] if st and st["finite_mean"] is not None else 0.0
                        ax.bar(x_pos, v, width=bar_w * 0.94,
                               color=ALGO_COLORS.get(algo, "#888888"),
                               hatch=SPLIT_HATCH.get(mode, ""),
                               edgecolor="white", linewidth=0.4)
                        if st is None:
                            tag = "缺"
                        elif st["finite_mean"] is None:
                            tag = "NaN" if st["n"] else "空"
                        else:
                            tag = ""
                        if tag:
                            ax.text(x_pos, 0.012 * ymax, tag, ha="center",
                                    va="bottom", fontsize=5.5, color="#666666")
                        if st and st["finite_mean"] is not None:
                            pair_vals.append(st["finite_mean"])
                    # Δ% 标注（组内算法对比：raf 相对 none）
                    if len(algos) >= 2 and {"no_retrieval", "naive_raf"} <= set(algos):
                        s0 = unit_stats.get((mode, c, h, model, "no_retrieval"), {}).get(metric)
                        s1 = unit_stats.get((mode, c, h, model, "naive_raf"), {}).get(metric)
                        if s0 and s1 and s0["finite_mean"] is not None \
                                and s1["finite_mean"] is not None:
                            delta = (s1["finite_mean"] - s0["finite_mean"]) / s0["finite_mean"] * 100
                            txt = f"{delta:+.1f}%"
                            color = "#2E8B57" if delta < 0 else "#C0392B"
                            fw = "bold"
                        else:
                            txt, color, fw = "NaN", "#888888", "normal"
                        y_ann = (max(pair_vals) * 1.03 + 0.01 * ymax) if pair_vals else 0.02 * ymax
                        ax.text(pair_x0 + pair_w / 2, y_ann, txt, ha="center",
                                va="bottom", fontsize=6.5, color=color,
                                fontweight=fw, rotation=90)
            # C 块分隔虚线 + 块标注
            for i in range(1, len(combos)):
                if combos[i][0] != combos[i - 1][0]:
                    ax.axvline(i - 0.5, color="0.75", lw=0.8, ls=":")
            ax.set_xticks(range(len(combos)))
            ax.set_xticklabels([f"C{c}\nH{h}" for c, h in combos], fontsize=7.5)
            ax.set_ylim(0, ymax)
            ax.set_ylabel(f"{metric} 有限值均值", fontsize=10)
            ax.set_title(f"{model} — {metric}（越低越好）", fontsize=11)
            ax.grid(axis="y", alpha=0.3)

    handles = [mpatches.Patch(facecolor=ALGO_COLORS[a], label=a)
               for a in algos if a in ALGO_COLORS]
    handles += [mpatches.Patch(facecolor="0.85", hatch=SPLIT_HATCH[s],
                               edgecolor="white", label=SPLIT_LABELS.get(s, s))
                for s in splits]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               fontsize=8.5, frameon=False)
    fig.suptitle(f"{ds}：不同划分方式 × 检索算法对比（Δ% = naive_raf 相对 "
                 f"no_retrieval，绿 = 更低更好）", y=0.02, va="bottom", fontsize=9,
                 color="#444444")
    fig.tight_layout(rect=[0, 0.035, 1, 0.93])
    out = out_dir / f"fig_{ds}.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"已输出: {out}")


def write_summary_csv(units: list, out_dir: Path) -> Path:
    path = out_dir / "split_mode_summary.csv"
    rows = []
    for u in sorted(units, key=lambda u: (u["dataset"], SPLIT_ORDER.index(u["mode"])
                                          if u["mode"] in SPLIT_ORDER else 99,
                                          u["C"], u["H"],
                                          MODEL_ORDER.index(u["model"])
                                          if u["model"] in MODEL_ORDER else 99,
                                          u["algo"])):
        stats = {m: nan_stats([sl.get(m) for sl in u["slices"]]) for m in METRICS}
        rows.append({
            "dataset": u["dataset"], "split_method": u["mode"],
            "C": u["C"], "H": u["H"], "model": u["model"], "algorithm": u["algo"],
            "n_slices": stats["MASE"]["n"],
            "MASE_finite_mean": stats["MASE"]["finite_mean"],
            "MASE_nan%": round(stats["MASE"]["nan_ratio"] * 100, 2),
            "wQL_finite_mean": stats["wQL"]["finite_mean"],
            "wQL_nan%": round(stats["wQL"]["nan_ratio"] * 100, 2),
        })
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def main():
    parser = argparse.ArgumentParser(description="划分方式对比可视化（C/H 网格）")
    parser.add_argument("--result-file",
                        default="results/split_mode_comparison/split_mode1s.json")
    parser.add_argument("--out-dir", default=None,
                        help="默认 = 结果文件同级 figures/")
    args = parser.parse_args()

    result_path = Path(args.result_file)
    if not result_path.is_absolute():
        repo_root = Path(__file__).resolve().parents[2]
        result_path = repo_root / result_path
    out_dir = (Path(args.out_dir) if args.out_dir
               else result_path.parent / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    units = load_units(str(result_path))
    print(f"读取 {result_path}: {len(units)} 个有效单元（同身份去重后）")
    if not units:
        return

    datasets = sorted({u["dataset"] for u in units})
    print(f"待绘图数据集（{len(datasets)} 个）: {', '.join(datasets)}")
    for ds in datasets:
        plot_dataset([u for u in units if u["dataset"] == ds], ds, out_dir)

    csv_path = write_summary_csv(units, out_dir)
    print(f"汇总表: {csv_path}")

    # 控制台一览：(划分, 模型, 算法) 聚合（跨 C/H）；逐单元明细见 CSV
    agg = defaultdict(lambda: {m: {"n": 0, "nan_sum": 0.0, "finite": []} for m in METRICS})
    for u in units:
        for m in METRICS:
            s = nan_stats([sl.get(m) for sl in u["slices"]])
            cell = agg[(u["mode"], u["model"], u["algo"])][m]
            cell["n"] += s["n"]
            cell["nan_sum"] += s["nan_ratio"] * s["n"]
            if s["finite_mean"] is not None:
                cell["finite"].append(s["finite_mean"])
    print(f"\n{'split':<10}{'model/algo':<26}{'units':>6}{'slices':>8}"
          f"{'MASE_nan%':>10}{'wQL_nan%':>9}{'MASE_finite':>13}{'wQL_finite':>11}")
    for (mode, model, algo), cell in sorted(agg.items(), key=str):
        n_units = len({(u["C"], u["H"]) for u in units
                       if u["mode"] == mode and u["model"] == model
                       and u["algo"] == algo})
        row = f"{mode:<10}{model}/{algo:<20}{n_units:>6}{cell['MASE']['n']:>8}"
        row += f"{cell['MASE']['nan_sum'] / max(1, cell['MASE']['n']) * 100:>9.1f}%"
        row += f"{cell['wQL']['nan_sum'] / max(1, cell['wQL']['n']) * 100:>8.1f}%"
        row += f"{str(np.mean(cell['MASE']['finite']) if cell['MASE']['finite'] else None):>13}"
        row += f"{str(np.mean(cell['wQL']['finite']) if cell['wQL']['finite'] else None):>11}"
        print(row)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
