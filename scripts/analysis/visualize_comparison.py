# scripts/analysis/visualize_comparison.py
"""对比实验结果可视化（核心：检索算法间的预测表现对比）
======================================================================

【核心展示需求（2026-11-22 定稿）】比较**不同检索算法**下的预测表现，
按 MASE / wQL 两个指标分面板呈现。每数据集一张图：
  - 图 = 两个面板（上 MASE / 下 wQL），算法对比在面板内直接展开；
  - x 轴 = (C, H) 条件槽位（C 块间加分隔线），每个槽位内按
    [模型 × 算法] 排布相邻柱（mini 实心 / base 斜纹区分模型，
    蓝 = no_retrieval / 橙 = naive_raf 区分算法）；
  - **每组模型内两算法柱对上方标注相对差 Δ%**（naive_raf 相对
    no_retrieval：绿 = 更低更好 / 红 = 更差 / NaN 标灰）——算法间
    差距一眼可读，这是本图的核心信息。

【剔除名单】--exclude 默认 "nn5"：nn5 数据含缺失值导致评估 NaN（见
入口脚本头部已知滞后项），其结果在 NaN 口径修复前不参与对比展示。

【数据源】results/paper_reproduction/zeroshot.json（store.py 追加写入
的 JSON 列表文件，不 import rag_tsfm——结果文件是唯一数据源）。

【去重口径】同一 (dataset, C, H, model, algorithm) 多条记录时取 timestamp
最新的一条（与入口脚本 summarize 的覆盖式汇总口径一致）。

【产物】
  fig_<数据集名>.png      每数据集一张（MASE/wQL 两面板，算法对比 + Δ% 标注）
  comparison_summary.csv  逐单元汇总表（有限值均值 / NaN 比例 / 切片数）
  控制台汇总表            各（数据集, 模型, 算法）NaN 比例与有限值均值一览

【运行】
  python scripts/analysis/visualize_comparison.py \
      [--result-file results/paper_reproduction/zeroshot.json] \
      [--out-dir ...] [--exclude nn5]
依赖：numpy + matplotlib（独立运行）。
"""

import argparse
import csv
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # 无显示环境出图
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

METRICS = ["MASE", "wQL"]
METRIC_NOTE = {"MASE": "MASE (lower is better)", "wQL": "wQL (lower is better)"}
ALGO_ORDER = ["no_retrieval", "naive_raf", "random"]          # 规范序，额外算法追加在后
ALGO_COLORS = {"no_retrieval": "#7A93C4", "naive_raf": "#E49344", "random": "#55A868"}
MODEL_ORDER = ["mini", "base"]                                 # 规范序
MODEL_HATCH = {"mini": "", "base": "//"}


# ---------------------------------------------------------------------------
# 读取与去重（与入口脚本 summarize 的覆盖式口径一致：同身份取最新 timestamp）
# ---------------------------------------------------------------------------
def load_units(result_file: str, exclude: set) -> list:
    with open(result_file, "r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError(f"结果文件格式异常（非列表）: {result_file}")

    latest = {}
    excluded_seen = set()
    for rec in records:
        ds = str(rec.get("dataset", ""))
        if ds in exclude:
            excluded_seen.add(ds)
            continue
        data = rec.get("config", {}).get("data", {})
        key = (ds,
               int(data.get("context_length", -1)),
               int(data.get("prediction_length", -1)),
               str(rec.get("model_id", "")),
               str(rec.get("retrieval_method", "")))
        ts = str(rec.get("timestamp", ""))
        if key not in latest or ts > latest[key]["timestamp"]:
            latest[key] = {
                "timestamp": ts,
                "dataset": ds,
                "C": int(data.get("context_length", -1)),
                "H": int(data.get("prediction_length", -1)),
                "model": str(rec.get("model_id", "")).split("/")[-1].replace("chronos-t5-", ""),
                "model_id": str(rec.get("model_id", "")),
                "algo": str(rec.get("retrieval_method", "")),
                "metrics": rec.get("metrics", {}),
                "slices": rec.get("slice_results", []) or [],
            }
    if excluded_seen:
        print(f"已按剔除名单跳过数据集: {', '.join(sorted(excluded_seen))}")
    return list(latest.values())


def nan_stats(values: list) -> dict:
    """逐切片指标 → {n, nan_ratio, finite_mean}（inf 归入非有限，不计 NaN 比例）。"""
    arr = np.asarray([v for v in values if isinstance(v, (int, float))], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "nan_ratio": 0.0, "finite_mean": None}
    finite = arr[np.isfinite(arr)]
    return {
        "n": int(arr.size),
        "nan_ratio": float(np.isnan(arr).mean()),
        "finite_mean": float(finite.mean()) if finite.size else None,
    }


def group_slices(units: list, key_fn) -> dict:
    out = defaultdict(lambda: {m: {"n": 0, "nan_sum": 0.0, "finite": []} for m in METRICS})
    for u in units:
        st = out[key_fn(u)]
        for m in METRICS:
            s = nan_stats(u["slices"] and
                          [sl.get(m) for sl in u["slices"] if isinstance(sl, dict)])
            st[m]["n"] += s["n"]
            st[m]["nan_sum"] += s["nan_ratio"] * s["n"]
            if s["finite_mean"] is not None:
                st[m]["finite"].append(s["finite_mean"])
    merged = {}
    for k, st in out.items():
        merged[k] = {}
        for m in METRICS:
            d = st[m]
            merged[k][m] = {
                "n": d["n"],
                "nan_ratio": (d["nan_sum"] / d["n"]) if d["n"] else 0.0,
                "finite_mean": float(np.mean(d["finite"])) if d["finite"] else None,
            }
    return merged


def algo_order(units: list) -> list:
    present = {u["algo"] for u in units}
    return [a for a in ALGO_ORDER if a in present] + sorted(present - set(ALGO_ORDER))


def model_order(units: list) -> list:
    present = {u["model"] for u in units}
    return [m for m in MODEL_ORDER if m in present] + sorted(present - set(MODEL_ORDER))


# ---------------------------------------------------------------------------
# 逐数据集绘图：两指标面板 + [模型×算法] 相邻柱 + Δ% 算法差标注
# ---------------------------------------------------------------------------
def plot_dataset(units: list, ds: str, out_dir: Path) -> None:
    algos = algo_order(units)
    models = model_order(units)
    combos = sorted({(u["C"], u["H"]) for u in units})
    unit_stats = {}
    for u in units:
        unit_stats[(u["C"], u["H"], u["model"], u["algo"])] = {
            m: nan_stats([sl.get(m) for sl in u["slices"] if isinstance(sl, dict)])
            for m in METRICS
        }

    fig, axes = plt.subplots(len(METRICS), 1, figsize=(15, 8.6), squeeze=False)
    pair_w = 0.8 / max(1, len(models))          # 每槽位内一个模型对的宽度
    bar_w = pair_w / max(1, len(algos))         # 单柱宽度

    for mi, metric in enumerate(METRICS):
        ax = axes[mi][0]

        # 该指标的全部有限值 → y 上限
        finite_all = [s[metric]["finite_mean"]
                      for s in unit_stats.values()
                      if s[metric]["finite_mean"] is not None]
        ymax = max(finite_all) if finite_all else 1.0

        for xi, (c, h) in enumerate(combos):
            for mj, model in enumerate(models):
                pair_x0 = xi - 0.4 + mj * pair_w
                vals = []
                for ai, algo in enumerate(algos):
                    st = unit_stats.get((c, h, model, algo), {}).get(metric)
                    x_pos = pair_x0 + (ai + 0.5) * bar_w
                    if st and st["finite_mean"] is not None:
                        v = st["finite_mean"]
                    else:
                        v = 0.0   # NaN/缺单元画零高占位（柱底文字标注）
                    ax.bar(x_pos, v, width=bar_w * 0.94,
                           color=ALGO_COLORS.get(algo, "#888888"),
                           hatch=MODEL_HATCH.get(model, ""),
                           edgecolor="white", linewidth=0.4)
                    if st is None:
                        tag = "缺"        # 该 (C,H,模型,算法) 无单元
                    elif st["finite_mean"] is None:
                        tag = "NaN" if st["n"] else "空"   # 全 NaN / 零切片
                    else:
                        tag = ""
                    if tag:
                        ax.text(x_pos, 0.01 * ymax, tag, ha="center", va="bottom",
                                fontsize=6, color="#666666")
                    vals.append((algo, st))
                # Δ% 标注：naive_raf 相对 no_retrieval（同模型对内，算法对比核心）
                dmap = dict(vals)
                if "no_retrieval" in dmap and "naive_raf" in dmap:
                    s0, s1 = dmap["no_retrieval"], dmap["naive_raf"]
                    pair_vals = [s["finite_mean"] for s in (s0, s1)
                                 if s and s["finite_mean"] is not None]
                    if s0 and s1 and s0["finite_mean"] is not None \
                            and s1["finite_mean"] is not None:
                        delta = (s1["finite_mean"] - s0["finite_mean"]) / s0["finite_mean"] * 100
                        txt = f"{delta:+.1f}%"
                        color = "#2E8B57" if delta < 0 else "#C0392B"
                        fw = "bold"
                    else:
                        color, txt, fw = "#888888", "NaN", "normal"
                    y_ann = (max(pair_vals) * 1.02 + 0.01 * ymax) if pair_vals else 0.02 * ymax
                    ax.text(pair_x0 + pair_w / 2, y_ann,
                            txt, ha="center", va="bottom",
                            fontsize=6.8, color=color, fontweight=fw)

        # C 块分隔虚线 + 块标注
        cs = [c for c, _ in combos]
        for i in range(1, len(combos)):
            if cs[i] != cs[i - 1]:
                ax.axvline(i - 0.4, color="0.75", lw=0.8, ls=":")
        ax.set_xticks(range(len(combos)))
        ax.set_xticklabels([f"C{c}\nH{h}" for c, h in combos],
                           fontsize=7 if len(combos) > 8 else 8)
        ax.set_xlim(-0.55, len(combos) - 0.45)
        ax.set_ylabel(f"{metric}\nfinite mean")
        ax.set_title(METRIC_NOTE[metric], fontsize=10, loc="left")
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, ymax * 1.16)   # 顶部留 Δ% 标注空间

    # 图例：算法颜色 × 模型纹理
    handles = [mpatches.Patch(facecolor=ALGO_COLORS.get(a, "#888888"),
                              hatch=MODEL_HATCH.get(m, ""), edgecolor="white",
                              label=f"{a} ({m})")
               for m in models for a in algos]
    fig.legend(handles=handles, loc="upper center", ncol=max(2, len(handles)),
               fontsize=8, frameon=False)
    fig.suptitle(f"{ds}: prediction performance by retrieval algorithm "
                 f"(green Δ = naive_raf better)", fontsize=12, y=0.02, va="bottom")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    out = out_dir / f"fig_{ds}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  已生成 {out.name}（{len(units)} 单元 / "
          f"{sum(len(u['slices']) for u in units)} 切片）")


# ---------------------------------------------------------------------------
# 汇总表
# ---------------------------------------------------------------------------
def write_summary_csv(units: list, out_dir: Path) -> Path:
    path = out_dir / "comparison_summary.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "C", "H", "model", "algo", "n_slices",
                    "MASE_finite_mean", "MASE_nan%",
                    "wQL_finite_mean", "wQL_nan%"])
        for u in sorted(units, key=lambda u: (u["dataset"], u["C"], u["H"],
                                              MODEL_ORDER.index(u["model"]) if u["model"] in MODEL_ORDER else 99,
                                              ALGO_ORDER.index(u["algo"]) if u["algo"] in ALGO_ORDER else 99)):
            row = [u["dataset"], u["C"], u["H"], u["model"], u["algo"], len(u["slices"])]
            for m in METRICS:
                st = nan_stats([sl.get(m) for sl in u["slices"] if isinstance(sl, dict)])
                row += [st["finite_mean"], f"{st['nan_ratio'] * 100:.1f}"]
            w.writerow(row)
    return path


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main() -> None:
    default_result = Path(__file__).resolve().parents[2] / "results" / "paper_reproduction" / "zeroshot.json"
    ap = argparse.ArgumentParser(description="对比实验可视化（逐数据集，算法对比核心）")
    ap.add_argument("--result-file", default=str(default_result))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--exclude", default="nn5",
                    help="逗号分隔的剔除数据集名单（空串 = 不剔除）")
    args = ap.parse_args()

    exclude = {s.strip() for s in args.exclude.split(",") if s.strip()}
    out_dir = (Path(args.out_dir) if args.out_dir
               else Path(args.result_file).resolve().parent / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    units = load_units(args.result_file, exclude)
    print(f"读取 {args.result_file}: {len(units)} 个有效单元（同身份去重后）")
    if not units:
        return

    datasets = sorted({u["dataset"] for u in units})
    print(f"待绘图数据集（{len(datasets)} 个）: {', '.join(datasets)}")
    for ds in datasets:
        plot_dataset([u for u in units if u["dataset"] == ds], ds, out_dir)

    csv_path = write_summary_csv(units, out_dir)
    print(f"汇总表: {csv_path}")

    stats = group_slices(units, lambda u: (u["dataset"], u["model"], u["algo"]))
    print(f"\n{'dataset':<22}{'model/algo':<26}{'slices':>7}"
          f"{'MASE_nan%':>10}{'wQL_nan%':>9}{'MASE_finite':>13}{'wQL_finite':>11}")
    for (ds, model, algo), st in sorted(stats.items()):
        row = f"{ds:<22}{model}/{algo:<20}{st['MASE']['n']:>7}"
        row += f"{st['MASE']['nan_ratio'] * 100:>9.1f}%{st['wQL']['nan_ratio'] * 100:>8.1f}%"
        row += f"{str(st['MASE']['finite_mean']):>13}{str(st['wQL']['finite_mean']):>11}"
        print(row)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
