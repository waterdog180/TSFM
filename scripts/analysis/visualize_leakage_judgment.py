# scripts/analysis/visualize_leakage_judgment.py
"""泄漏判定可视化（三划分模式 × 检索臂 × (C,H) 网格；读实验落盘数据）
======================================================================

【定位】读取分级 result 树（results/<数据集>/<模型>/<算法>/units.json——
run_leakage_judgment.py 落盘；series 记录与主线同叶子，series_excl* 以
split_method 身份牌区分），每数据集一张图：检索增益（MASE：base − arm，
正 = 检索有益）在 (C,H) 槽位上按三划分模式分组柱状对比，槽内标注泄漏
贡献率（1 − gain(excl)/gain(series)：<20% 稳健 / >50% 主导 / 混合）。
不 import rag_tsfm——结果文件是唯一数据源。

【去重口径】同 (split_method, C, H, model, algorithm) 取 timestamp 最新
（last-wins，与主线核验一致）。no_retrieval 基线取 series 记录（三模式恒等，
由入口脚本的恒等探针实证）。

【图结构（每数据集一张 leakage_judgment_<数据集名>.png）】
  行 = 检索臂（naive_raf / random_retrieval）；x 轴 = (C,H) 槽位（C 块间
  竖虚线分隔）；槽内三柱 = [series: 蓝, series_excl: 橙, series_excl_strict:
  绿]；柱上方标注泄漏贡献率（灰 = gain(series) ≤ 0 时 n/a）。

【运行】（前置：run_leakage_judgment.py 已产出结果）
  python scripts/analysis/visualize_leakage_judgment.py [--results-root results] [--out-dir ...]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SPLIT_METHODS = ("series", "series_excl", "series_excl_strict")
MODE_LABEL = {"series": "series", "series_excl": "excl(loose)",
              "series_excl_strict": "excl(strict)"}
MODE_COLOR = {"series": "#4C72B0", "series_excl": "#DD8452",
              "series_excl_strict": "#55A868"}
RETRIEVAL_ARMS = ("naive_raf", "random_retrieval")
NO_RETRIEVAL = "no_retrieval"


def load_json_records(source: Path) -> list:
    files = sorted(source.glob("*/*/*/units.json"))
    if not files:
        raise FileNotFoundError(f"目录下无叶子文件（*/<模型>/<算法>/units.json）: {source}")
    records = []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            records.extend(r for r in data
                           if isinstance(r, dict) and not r.get("_layout_header"))
    return records


def index_latest(records) -> dict:
    """(ds, model, C, H, mode, arm) → metrics（last-wins）。"""
    idx = {}
    for rec in records:
        metrics = rec.get("metrics")
        if not isinstance(metrics, dict):
            continue
        cfg = rec.get("config", {}) or {}
        data = cfg.get("data", {}) or {}
        key = (data.get("dataset_name"), (cfg.get("chronos", {}) or {}).get("model_id"),
               data.get("context_length"), data.get("prediction_length"),
               data.get("split_method"), rec.get("retrieval_method"))
        idx[key] = metrics
    return idx


def leak_ratio(g_series, g_excl):
    if g_series is None or g_excl is None or g_series <= 0:
        return None
    return 1.0 - g_excl / g_series


def leak_color(lr):
    if lr is None:
        return "gray"
    return "green" if lr < 0.2 else ("red" if lr > 0.5 else "darkorange")


def plot_dataset(ds, model, idx, out_path, c_grid, h_grid):
    fig, axes = plt.subplots(len(RETRIEVAL_ARMS), 1, figsize=(13, 4.6 * len(RETRIEVAL_ARMS)),
                             squeeze=False)
    slots = [(c, h) for c in c_grid for h in h_grid]
    for ax, arm in zip(axes[:, 0], RETRIEVAL_ARMS):
        base = {s: idx.get((ds, model, s[0], s[1], "series", NO_RETRIEVAL)) for s in slots}
        gains = {m: [] for m in SPLIT_METHODS}
        for s in slots:
            b = base[s]
            for m in SPLIT_METHODS:
                met = idx.get((ds, model, s[0], s[1], m, arm))
                gains[m].append(
                    (b["MASE"] - met["MASE"])
                    if b and met and b.get("MASE") is not None and met.get("MASE") is not None
                    else float("nan"))
        w = 0.26
        xs = range(len(slots))
        for k, m in enumerate(SPLIT_METHODS):
            ax.bar([x + (k - 1) * w for x in xs], gains[m], width=w,
                   color=MODE_COLOR[m], label=MODE_LABEL[m])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([f"C{c}\nH{h}" for c, h in slots], fontsize=8)
        # 图内文本一律 ASCII（matplotlib 默认字体无 CJK 字形——项目惯例，
        # 镜像 visualize_rag_comparison）；中文说明留在控制台/文档
        ax.set_ylabel("MASE gain (base - arm)")
        ax.set_title(f"{ds} | {arm} | {model.split('/')[-1]}   "
                     f"(positive = retrieval helps; tag = leak ratio)", fontsize=10)
        # 泄漏贡献率标注
        for x, (g_s, g_l) in enumerate(zip(gains["series"], gains["series_excl"])):
            lr = leak_ratio(g_s, g_l)
            txt = "n/a" if lr is None else f"{lr:.0%}"
            finite = [v for v in (g_s, g_l) if v == v]        # NaN 过滤
            if lr is None and finite and max(finite) <= 0:
                # 全负增益（检索无益）：n/a 标在柱底，避免与上方面板重叠
                ax.annotate(txt, xy=(x, min(finite)), xytext=(0, -14),
                            textcoords="offset points", va="top",
                            ha="center", fontsize=8, color="gray")
                continue
            top = max([0.0] + finite)
            ax.annotate(txt, xy=(x, top), xytext=(0, 12), textcoords="offset points",
                        ha="center", fontsize=8, color=leak_color(lr), fontweight="bold")
        ax.margins(y=0.18)                                    # 顶部标注留白
        # C 块分隔虚线
        for i in range(len(h_grid), len(slots), len(h_grid)):
            ax.axvline(i - 0.5, color="gray", ls="--", lw=0.7, alpha=0.6)
        ax.legend(fontsize=8, ncol=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"已写出: {out_path}")


def main():
    ap = argparse.ArgumentParser(description="泄漏判定可视化（TODO F P3）")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--out-dir", default="picture/split_mode",
                    help="默认 = picture/split_mode/（分治：分析产物不进 results/）")
    ap.add_argument("--model", default="amazon/chronos-t5-tiny")
    ap.add_argument("--datasets", default="ETTh,monash_traffic")
    args = ap.parse_args()

    records = load_json_records(Path(args.results_root))
    idx = index_latest(records)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grids = {"ETTh": ([50, 75, 100, 150], [10, 15, 20]),
             "monash_traffic": ([50, 75, 100, 150], [10, 15, 20])}
    for ds in [s.strip() for s in args.datasets.split(",") if s.strip()]:
        c_grid, h_grid = grids.get(ds, (sorted({k[2] for k in idx if k[0] == ds and k[2]}),
                                        sorted({k[3] for k in idx if k[0] == ds and k[3]})))
        plot_dataset(ds, args.model, idx, out_dir / f"leakage_judgment_{ds}.png",
                     c_grid, h_grid)


if __name__ == "__main__":
    main()
