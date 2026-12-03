# scripts/analysis/visualize_comparison.py
"""对比实验结果可视化（2026-11-29 整体重写版）
======================================================================

【为什么重写】旧版（2026-11-22）从 slice_results 逐切片读 "MASE"/"wQL"
标量字段——2026-11-21 充分统计量波次后切片级只存
mase_num / mase_den / wql_num / abs_y_sum，旧字段已不存在，旧版读出
全 None / NaN。本版按复现原始研究的需求重写数据读取层，展示设计沿用
2026-11-22 定稿的核心形态。

【本版数据口径】（与项目当前记录结构对齐）
  - 数值 = 记录级 rec["metrics"]["MASE" / "wQL"]——V3 masked 语义聚合
    值（den=0 / NaN 切片剔除），与 run_paper_repro 核验表
    （aggregate_unit_metrics）同源同值；
  - 去重 = 同 (dataset, C, H, model_id, algo) 取 timestamp 最新一条
    （与 collect_units 的 last-wins 口径一致；nn5 双代历史记录因此
    自动取新代）；
  - n_slices = len(slice_results)（充分统计量条数，仅展示规模用）；
  - 非有限指标（如 nn5 force-rerun 落盘前的旧代 NaN）画零高占位 +
    "NaN" 角标；无记录的 (C,H,模型,算法) 槽位标 "缺"。

【核心展示需求】（沿用 2026-11-22 定稿）比较**不同检索算法**下的预测
表现，按 MASE / wQL 两指标分面板，每数据集一张图：
  - x 轴 = (C, H) 条件槽位（C 块间加分隔线），每个槽位内按
    [模型 × 算法] 排布相邻柱（**tiny 实心 / mini 反斜纹 / base 斜纹**
    区分模型——三模型同地位，tiny 为默认实验口径；
    蓝 = no_retrieval / 橙 = naive_raf 区分算法）；
  - **每模型组柱对上方标注相对差 Δ%**（naive_raf 相对 no_retrieval：
    绿 = 更低更好 / 红 = 更差 / 灰 = 有一侧缺失）——算法间差距一眼可读，
    这是本图的核心信息。

【与核验的分工】与论文数值的逐格对照 = run_paper_repro --verify-only
（读论文转录值算相对偏差）；本图只做实验内部的算法/模型对比，
不读论文数值。

【数据源】分级 result 树 results/<数据集>/<模型>/<算法>/units.json
（store.py 追加写入；首元素为自描述文件头，读取时跳过；不 import
rag_tsfm——结果文件是唯一数据源）。--results-root 传目录聚合全部
叶子文件，传单个文件则直接读取（兼容旧平面文件）。

【产物】
  fig_<数据集名>.png      每数据集一张（MASE/wQL 两面板 + Δ% 标注）
  comparison_summary.csv  逐单元汇总表（dataset/C/H/model/algo/n_slices/MASE/wQL）
  控制台汇总表            各（数据集, 模型, 算法）跨槽位有限值均值一览

【运行】
  python scripts/analysis/visualize_comparison.py \
      [--results-root results] \
      [--out-dir ...] [--exclude ...]
依赖：numpy + matplotlib（独立运行，无 rag_tsfm 依赖）。
"""

import argparse
import csv
import json
import math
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
MODEL_ORDER = ["tiny", "mini", "base"]                         # 规范序（三模型同地位，2026-11-29）
MODEL_HATCH = {"tiny": "", "mini": "\\\\", "base": "//"}       # tiny 实心（默认实验口径）/mini 反斜纹/base 斜纹


def _is_finite(v) -> bool:
    """标量有限性（bool 显式排除；None/NaN/±inf 均为非有限）。"""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _model_name(model_id: str) -> str:
    """model_id → 展示名：已知三模型取 tail 去前缀（tiny/mini/base）；
    未知模型按原名展示（追加在规范序之后）。"""
    return str(model_id).split("/")[-1].replace("chronos-t5-", "")


# ---------------------------------------------------------------------------
# 读取与去重（last-wins：同 (dataset, C, H, model_id, algo) 取最新 timestamp，
# 与 collect_units 口径一致）
# ---------------------------------------------------------------------------
def load_json_records(source: str) -> list:
    """读取记录：目录 → 聚合 <root>/*/*/*/units.json（跳过文件头）；
    单文件 → 直接读取（跳过文件头，兼容旧平面文件）。"""
    path = Path(source)
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(path.glob("*/*/*/units.json"))
        if not files:
            print(f"目录下无叶子文件（*/<模型>/<算法>/units.json）: {path}")
    else:
        raise FileNotFoundError(f"结果路径不存在: {source}")
    records: list = []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            records.extend(r for r in data
                           if isinstance(r, dict) and not r.get("_layout_header"))
    return records


def load_units(source: str, exclude: set) -> list:
    records = load_json_records(source)
    if not records:
        return []

    latest = {}
    excluded_seen, skipped_no_metrics = set(), 0
    for rec in records:
        ds = str(rec.get("dataset", ""))
        if ds in exclude:
            excluded_seen.add(ds)
            continue
        metrics = rec.get("metrics")
        if not isinstance(metrics, dict):
            skipped_no_metrics += 1        # 无评估块的旧格式/异常记录，不参与展示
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
                "model": _model_name(str(rec.get("model_id", ""))),
                "model_id": str(rec.get("model_id", "")),
                "algo": str(rec.get("retrieval_method", "")),
                "metrics": {m: metrics.get(m) for m in METRICS},
                "n_slices": len(rec.get("slice_results") or []),
            }
    if excluded_seen:
        print(f"已按剔除名单跳过数据集: {', '.join(sorted(excluded_seen))}")
    if skipped_no_metrics:
        print(f"已跳过 {skipped_no_metrics} 条无评估块记录（旧格式/异常）")
    return list(latest.values())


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
    unit_map = {(u["C"], u["H"], u["model"], u["algo"]): u for u in units}

    fig, axes = plt.subplots(len(METRICS), 1, figsize=(16.5, 8.6), squeeze=False)
    pair_w = 0.8 / max(1, len(models))          # 每槽位内一个模型组的宽度
    bar_w = pair_w / max(1, len(algos))         # 单柱宽度

    for mi, metric in enumerate(METRICS):
        ax = axes[mi][0]

        # 该指标的全部有限值 → y 上限
        finite_all = [u["metrics"][metric] for u in units
                      if _is_finite(u["metrics"].get(metric))]
        ymax = max(finite_all) if finite_all else 1.0

        for xi, (c, h) in enumerate(combos):
            for mj, model in enumerate(models):
                pair_x0 = xi - 0.4 + mj * pair_w
                vals = []
                for ai, algo in enumerate(algos):
                    u = unit_map.get((c, h, model, algo))
                    v = u["metrics"].get(metric) if u else None
                    v = v if _is_finite(v) else None
                    x_pos = pair_x0 + (ai + 0.5) * bar_w
                    ax.bar(x_pos, v if v is not None else 0.0, width=bar_w * 0.94,
                           color=ALGO_COLORS.get(algo, "#888888"),
                           hatch=MODEL_HATCH.get(model, ""),
                           edgecolor="white", linewidth=0.4)
                    if u is None:
                        tag = "miss"        # 该 (C,H,模型,算法) 无单元（ASCII 标签：
                                            # matplotlib 默认字体无 CJK 字形）
                    elif v is None:
                        tag = "NaN"         # 记录存在但指标非有限（未修复旧代等）
                    else:
                        tag = ""
                    if tag:
                        ax.text(x_pos, 0.01 * ymax, tag, ha="center", va="bottom",
                                fontsize=6, color="#666666")
                    vals.append((algo, v))
                # Δ% 标注：naive_raf 相对 no_retrieval（同模型组内，算法对比核心）
                dmap = dict(vals)
                base_v, raf_v = dmap.get("no_retrieval"), dmap.get("naive_raf")
                if base_v is not None and raf_v is not None:
                    delta = (raf_v - base_v) / base_v * 100
                    txt, color, fw = f"{delta:+.1f}%", \
                        ("#2E8B57" if delta < 0 else "#C0392B"), "bold"
                else:
                    txt, color, fw = "NaN", "#888888", "normal"
                y_ann = 0.02 * ymax
                if base_v is not None or raf_v is not None:
                    y_ann = max(x for x in (base_v, raf_v) if x is not None) * 1.02 \
                        + 0.01 * ymax
                ax.text(pair_x0 + pair_w / 2, y_ann, txt, ha="center", va="bottom",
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
        ax.set_ylabel(f"{metric}\n(unit-level masked)")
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
          f"{sum(u['n_slices'] for u in units)} 切片）")


# ---------------------------------------------------------------------------
# 汇总表 + 控制台一览
# ---------------------------------------------------------------------------
def write_summary_csv(units: list, out_dir: Path) -> Path:
    path = out_dir / "comparison_summary.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "C", "H", "model", "algo", "n_slices",
                    "MASE", "wQL"])
        for u in sorted(units, key=lambda u: (u["dataset"], u["C"], u["H"],
                                              MODEL_ORDER.index(u["model"]) if u["model"] in MODEL_ORDER else 99,
                                              ALGO_ORDER.index(u["algo"]) if u["algo"] in ALGO_ORDER else 99)):
            mase = u["metrics"]["MASE"]
            wql = u["metrics"]["wQL"]
            w.writerow([u["dataset"], u["C"], u["H"], u["model"], u["algo"],
                        u["n_slices"],
                        f"{mase:.6f}" if _is_finite(mase) else "NaN",
                        f"{wql:.6f}" if _is_finite(wql) else "NaN"])
    return path


def console_summary(units: list) -> None:
    """各（数据集, 模型, 算法）跨槽位有限值均值 + 有限格数。"""
    groups = {}
    for u in units:
        groups.setdefault((u["dataset"], u["model"], u["algo"]), []).append(u)
    print(f"\n{'dataset':<22}{'model/algo':<26}{'cells':>6}"
          f"{'MASE_mean':>12}{'wQL_mean':>11}   （均值 = 跨槽位有限值；NaN = 含非有限格）")
    for (ds, model, algo), us in sorted(
            groups.items(),
            key=lambda kv: (kv[0][0],
                            MODEL_ORDER.index(kv[0][1]) if kv[0][1] in MODEL_ORDER else 99,
                            ALGO_ORDER.index(kv[0][2]) if kv[0][2] in ALGO_ORDER else 99)):
        row = f"{ds:<22}{model}/{algo:<20}{len(us):>6}"
        for m in METRICS:
            finite = [u["metrics"][m] for u in us if _is_finite(u["metrics"].get(m))]
            row += f"{np.mean(finite):>12.4f}" if finite else f"{'NaN':>12}"
        print(row)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main() -> None:
    default_root = Path(__file__).resolve().parents[2] / "results"
    ap = argparse.ArgumentParser(
        description="对比实验可视化（逐数据集，算法对比核心；读记录级 metrics，"
                    "支持分级结果根目录或单个结果文件）")
    ap.add_argument("--results-root", default=str(default_root))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--exclude", default="",
                    help="逗号分隔的剔除数据集名单（空串 = 不剔除；nn5 force-rerun"
                         "落盘前其旧代记录为 NaN，可临时 --exclude nn5）")
    args = ap.parse_args()

    exclude = {s.strip() for s in args.exclude.split(",") if s.strip()}
    source = Path(args.results_root)
    out_dir = (Path(args.out_dir) if args.out_dir
               else Path("picture/comparison"))   # 分治决断 2026-12-02：分析产物出 results/
    out_dir.mkdir(parents=True, exist_ok=True)

    units = load_units(str(source), exclude)
    print(f"读取 {source}: {len(units)} 个有效单元（同身份去重后）")
    if not units:
        print("无有效单元——检查结果文件与 --exclude 名单")
        return

    datasets = sorted({u["dataset"] for u in units})
    print(f"待绘图数据集（{len(datasets)} 个）: {', '.join(datasets)}")
    for ds in datasets:
        plot_dataset([u for u in units if u["dataset"] == ds], ds, out_dir)

    csv_path = write_summary_csv(units, out_dir)
    print(f"汇总表: {csv_path}")
    console_summary(units)


if __name__ == "__main__":
    main()
