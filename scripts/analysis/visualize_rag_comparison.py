# scripts/analysis/visualize_rag_comparison.py
"""RAG 四方法对比可视化（no_retrieval / random_retrieval / naive_raf / cnn）
======================================================================

【定位】TODO B 阶段 4 起检索对比实验的专用可视化（2026-11-30，五臂）：
镜像 visualize_comparison.py 的展示形态（逐数据集一张图、x=(C,H) 槽位、
算法相邻柱、Δ% 标注、CSV + 控制台一览），扩展点：
  1. 算法集 = 五臂（no_retrieval / random_retrieval / naive_raf / cnn /
     transformer——第 2 个网络族 2026-11-30 上线），
     默认过滤聚焦本轮实验（ETTh + monash_tourism_monthly × tiny）——
     naive_raf / no_retrieval 槽位复用主线 baseline 记录（判重跨脚本
     同身份，与四臂直接可比）；
  2. 指标面板 = MASE / wQL / **MAE**（2026-11-29 MAE 扩展决断）。MAE
     为绝对量纲读数——**跨数据集不可比**（每数据集独立坐标轴），
     臂间对比只在同数据集内解读；旧记录经 code_tool/backfill_mae.py
     补算的 MAE 在 CSV/控制台以 `*` 标注（溯源 = 记录级 mae_backfill
     标记）；
  3. Δ% 标注改为**逐臂**（各检索臂相对 no_retrieval：绿 = 更低更好 /
     红 = 更差）——四臂差距一眼可读，这是本图的核心信息。

【本版数据口径】（与 visualize_comparison.py 逐字同源）
  - 数值 = 记录级 rec["metrics"]["MASE" / "wQL" / "MAE"]——masked 语义
    聚合值（与 aggregate_unit_metrics 同源同值）；
  - **可学习臂代际过滤**（2026-11-30 决断：扩张后规模）：cnn/transformer
    记录按内嵌 config.algorithm.checkpoint 的变体后缀反解代际，--variant
    过滤（缺省 **large**，与 run_rag_experiment.py 的 --variant 同轴
    同步）；多代 checkpoint 并存时只显示匹配代际——未覆盖槽位标 miss，
    **不混代展示**（旧代数据绝不混入图面）；查看首轮小模型 = --variant ""；
  - 去重 = 同 (dataset, C, H, model_id, algo) 取 timestamp 最新一条
    （last-wins，与 collect_units 口径一致；代际过滤在去重之前）；
  - n_slices = len(slice_results)（仅展示规模用——ETTh 每槽位 4 切片，
    臂间差距的噪声带请结合切片数解读）；
  - 非有限指标画零高占位 + "NaN" 角标；无记录槽位标 "miss"。

【数据源】分级 result 树 results/<数据集>/<模型>/<算法>/units.json
（不 import rag_tsfm——结果文件是唯一数据源；--results-root 传目录
聚合全部叶子文件，传单个文件则直接读取）。

【产物】
  rag_<数据集名>.png          每数据集一张（MASE/wQL/MAE 三面板 + Δ% 标注）
  rag_comparison_units.csv    逐单元汇总表（含 MAE 与来源标注列）
  控制台汇总表                各（数据集, 模型, 算法）跨槽位有限值均值一览

【运行】
  python scripts/analysis/visualize_rag_comparison.py \
      [--results-root results] [--out-dir ...] \
      [--datasets ETTh,monash_tourism_monthly] [--models tiny] \
      [--arms no_retrieval,random_retrieval,naive_raf,cnn,transformer] \
      [--variant large]
  过滤器为子串匹配、缺省即本轮实验口径；传空串展开全部记录（含主线
  base/mini 网格）。
依赖：numpy + matplotlib（独立运行，无 rag_tsfm 依赖）。
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # 无显示环境出图
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

METRICS = ["MASE", "wQL", "MAE"]
METRIC_NOTE = {
    "MASE": "MASE (lower is better; scale-free vs seasonal-naive)",
    "wQL": "wQL (lower is better; distributional, |y|-normalized)",
    "MAE": "MAE (lower is better; ABSOLUTE units — compare arms within a dataset only)",
}
ALGO_ORDER = ["no_retrieval", "random_retrieval", "naive_raf",
              "cnn", "transformer"]      # 五臂（决断 2026-11-30：transformer 上线）
ALGO_COLORS = {"no_retrieval": "#7A93C4", "random_retrieval": "#55A868",
               "naive_raf": "#E49344", "cnn": "#B0578D",
               "transformer": "#1F77B4"}
MODEL_ORDER = ["tiny", "mini", "base"]
MODEL_HATCH = {"tiny": "", "mini": "\\\\", "base": "//"}

DEFAULT_DATASETS = "ETTh,monash_tourism_monthly"       # 本轮实验口径（空串 = 全部）
DEFAULT_MODELS = "tiny"
DEFAULT_ARMS = "no_retrieval,random_retrieval,naive_raf,cnn,transformer"
DEFAULT_VARIANT = "large"                # 可学习臂（cnn/transformer）代际口径
                                         #   （2026-11-30：扩张后规模；与
                                         #   run_rag_experiment.py --variant 同轴）


def _is_finite(v) -> bool:
    """标量有限性（bool 显式排除；None/NaN/±inf 均为非有限）。"""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# 可学习臂 checkpoint 变体反解（cnn/transformer 两族通用——逻辑名 =
# <数据集>/<族>/C<C>_H<H>_seed<S>[_<variant>]，与 run_rag_experiment.py /
# run_rag_comparison.py 的拼装口径一致）
_LEARNED_CKPT_RE = re.compile(
    r"/(?:cnn|transformer)/C\d+_H\d+_seed\d+(?:_(?P<variant>[^/]+))?$")


def _cnn_variant_of(rec):
    """记录 → 可学习臂 checkpoint 变体标签（cnn/transformer 两族；其他臂
    返回 None = 不参与过滤）。从记录内嵌 config 反解代际，供 --variant
    过滤（多代 checkpoint 并存时只显示匹配代际，旧代数据绝不混入图面）。"""
    if str(rec.get("retrieval_method", "")) not in ("cnn", "transformer"):
        return None
    ckpt = str(rec.get("config", {}).get("algorithm", {}).get("checkpoint", ""))
    m = _LEARNED_CKPT_RE.search(ckpt)
    if m is None:
        return ""                        # 结构不可识别 → 按首轮无后缀代际处理
    return m.group("variant") or ""


def _model_name(model_id: str) -> str:
    """model_id → 展示名：已知三模型取 tail 去前缀；未知模型按原名展示。"""
    return str(model_id).split("/")[-1].replace("chronos-t5-", "")


# ---------------------------------------------------------------------------
# 读取与去重（last-wins：同 (dataset, C, H, model_id, algo) 取最新 timestamp）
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


def _substring_hit(value: str, filters: list) -> bool:
    return (not filters) or any(f in value for f in filters)


def load_units(source: str, ds_filter, model_filter, arm_filter,
               cnn_variant: str = DEFAULT_VARIANT) -> list:
    """记录 → 展示单元（过滤器子串匹配，缺省 = 本轮实验口径）。

    可学习臂（cnn/transformer）记录先按变体代际过滤（--variant，缺省
    large = 扩张后规模；多代 checkpoint 并存时只显示匹配代际、未覆盖
    槽位标 miss），再进入 last-wins 去重——旧代记录绝不遮蔽或混入图面。"""
    records = load_json_records(source)
    if not records:
        return []

    latest = {}
    skipped_no_metrics = 0
    skipped_variant = 0
    for rec in records:
        ds = str(rec.get("dataset", ""))
        model_id = str(rec.get("model_id", ""))
        algo = str(rec.get("retrieval_method", ""))
        if not (_substring_hit(ds, ds_filter) and _substring_hit(model_id, model_filter)
                and _substring_hit(algo, arm_filter)):
            continue
        variant = _cnn_variant_of(rec)
        if variant is not None and variant != cnn_variant:
            skipped_variant += 1         # 其他代际的可学习臂记录（如首轮小模型）
            continue
        metrics = rec.get("metrics")
        if not isinstance(metrics, dict):
            skipped_no_metrics += 1        # 无评估块的旧格式/异常记录，不参与展示
            continue
        data = rec.get("config", {}).get("data", {})
        key = (ds,
               int(data.get("context_length", -1)),
               int(data.get("prediction_length", -1)),
               model_id, algo)
        ts = str(rec.get("timestamp", ""))
        if key not in latest or ts > latest[key]["timestamp"]:
            mae_src = ""
            if _is_finite(metrics.get("MAE")):
                mae_src = "backfill" if rec.get("mae_backfill") else "native"
            latest[key] = {
                "timestamp": ts,
                "dataset": ds,
                "C": int(data.get("context_length", -1)),
                "H": int(data.get("prediction_length", -1)),
                "model": _model_name(model_id),
                "model_id": model_id,
                "algo": algo,
                "cnn_variant": variant or "",   # 溯源列（仅可学习臂有值）
                "metrics": {m: metrics.get(m) for m in METRICS},
                "n_slices": len(rec.get("slice_results") or []),
                "mae_src": mae_src,            # MAE 来源标注（backfill/native/空 = 缺失）
            }
    if skipped_variant:
        print(f"已按可学习臂代际口径过滤掉 {skipped_variant} 条记录"
              f"（variant != {cnn_variant!r}）")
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
# 逐数据集绘图：三指标面板 + 四臂相邻柱 + 逐臂 Δ% vs no_retrieval 标注
# ---------------------------------------------------------------------------
def plot_dataset(units: list, ds: str, out_dir: Path) -> None:
    algos = algo_order(units)
    models = model_order(units)
    combos = sorted({(u["C"], u["H"]) for u in units})
    unit_map = {(u["C"], u["H"], u["model"], u["algo"]): u for u in units}

    fig, axes = plt.subplots(len(METRICS), 1, figsize=(16.5, 11.8), squeeze=False)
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
                base_v = None
                if unit_map.get((c, h, model, "no_retrieval")):
                    bv = unit_map[(c, h, model, "no_retrieval")]["metrics"].get(metric)
                    base_v = bv if _is_finite(bv) else None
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
                        tag = "NaN"         # 记录存在但指标非有限（未补算旧记录等）
                    else:
                        tag = ""
                    if tag:
                        ax.text(x_pos, 0.01 * ymax, tag, ha="center", va="bottom",
                                fontsize=6, color="#666666")
                    # 逐臂 Δ% vs no_retrieval（四臂对比核心信息；基线臂自身不标）
                    if algo != "no_retrieval" and v is not None and base_v is not None:
                        delta = (v - base_v) / base_v * 100
                        ax.text(x_pos, v * 1.01 + 0.008 * ymax, f"{delta:+.1f}%",
                                ha="center", va="bottom", rotation=90, fontsize=6,
                                color=("#2E8B57" if delta < 0 else "#C0392B"),
                                fontweight="bold")

        # C 块分隔虚线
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
        ax.set_ylim(0, ymax * 1.34)   # 顶部留逐臂竖排 Δ% 标注空间

    # 图例：算法颜色 × 模型纹理
    handles = [mpatches.Patch(facecolor=ALGO_COLORS.get(a, "#888888"),
                              hatch=MODEL_HATCH.get(m, ""), edgecolor="white",
                              label=f"{a} ({m})")
               for m in models for a in algos]
    fig.legend(handles=handles, loc="upper center", ncol=max(2, len(handles)),
               fontsize=8, frameon=False)
    fig.suptitle(f"{ds}: four-arm retrieval comparison "
                 f"(vertical tags = Δ% vs no_retrieval; green = better)",
                 fontsize=12, y=0.02, va="bottom")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    out = out_dir / f"rag_{ds}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  已生成 {out.name}（{len(units)} 单元 / "
          f"{sum(u['n_slices'] for u in units)} 切片）")


# ---------------------------------------------------------------------------
# 汇总表 + 控制台一览
# ---------------------------------------------------------------------------
def _fmt(v) -> str:
    return f"{v:.6f}" if _is_finite(v) else "NaN"


def write_summary_csv(units: list, out_dir: Path) -> Path:
    path = out_dir / "rag_comparison_units.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "C", "H", "model", "algo", "cnn_variant",
                    "n_slices", "MASE", "wQL", "MAE", "MAE_src"])
        for u in sorted(units, key=lambda u: (u["dataset"], u["C"], u["H"],
                                              MODEL_ORDER.index(u["model"]) if u["model"] in MODEL_ORDER else 99,
                                              ALGO_ORDER.index(u["algo"]) if u["algo"] in ALGO_ORDER else 99)):
            w.writerow([u["dataset"], u["C"], u["H"], u["model"], u["algo"],
                        u["cnn_variant"], u["n_slices"],
                        _fmt(u["metrics"]["MASE"]), _fmt(u["metrics"]["wQL"]),
                        _fmt(u["metrics"]["MAE"]), u["mae_src"]])
    return path


def console_summary(units: list) -> None:
    """各（数据集, 模型, 算法）跨槽位有限值均值 + 有限格数。"""
    groups = {}
    for u in units:
        groups.setdefault((u["dataset"], u["model"], u["algo"]), []).append(u)
    print(f"\n{'dataset':<24}{'model/algo':<26}{'cells':>6}"
          f"{'MASE_mean':>12}{'wQL_mean':>11}{'MAE_mean':>12}   "
          "（均值 = 跨槽位有限值；* = MAE 为后计算补算值）")
    for (ds, model, algo), us in sorted(
            groups.items(),
            key=lambda kv: (kv[0][0],
                            MODEL_ORDER.index(kv[0][1]) if kv[0][1] in MODEL_ORDER else 99,
                            ALGO_ORDER.index(kv[0][2]) if kv[0][2] in ALGO_ORDER else 99)):
        row = f"{ds:<24}{model}/{algo:<20}{len(us):>6}"
        mae_star = "*" if any(u["mae_src"] == "backfill" for u in us) else " "
        for m in METRICS:
            finite = [u["metrics"][m] for u in us if _is_finite(u["metrics"].get(m))]
            row += f"{np.mean(finite):>12.4f}" if finite else f"{'NaN':>12}"
        print(row + mae_star)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main() -> None:
    default_root = Path(__file__).resolve().parents[2] / "results"
    ap = argparse.ArgumentParser(
        description="RAG 四方法对比可视化（读记录级 metrics；缺省过滤 = 本轮实验口径）")
    ap.add_argument("--results-root", default=str(default_root))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--datasets", default=DEFAULT_DATASETS,
                    help="逗号分隔数据集子串过滤（本轮口径缺省；空串 = 全部记录）")
    ap.add_argument("--models", default=DEFAULT_MODELS,
                    help="逗号分隔模型子串过滤（本轮口径缺省 tiny；空串 = 全部）")
    ap.add_argument("--arms", default=DEFAULT_ARMS,
                    help="逗号分隔算法子串过滤（本轮口径缺省四臂；空串 = 全部）")
    ap.add_argument("--variant", default=DEFAULT_VARIANT,
                    help="可学习臂（cnn/transformer）代际过滤（缺省 large = "
                         "扩张后规模，与 run_rag_experiment.py --variant 同轴"
                         "同步；空串 = 首轮小模型；其他代际记录不进图面，"
                         "避免混代）")
    args = ap.parse_args()

    ds_filter = [s.strip() for s in args.datasets.split(",") if s.strip()]
    model_filter = [s.strip() for s in args.models.split(",") if s.strip()]
    arm_filter = [s.strip() for s in args.arms.split(",") if s.strip()]
    source = Path(args.results_root)
    out_dir = (Path(args.out_dir) if args.out_dir
               else (source / "figures_rag" if source.is_dir()
                     else source.resolve().parent / "figures_rag"))
    out_dir.mkdir(parents=True, exist_ok=True)

    units = load_units(str(source), ds_filter, model_filter, arm_filter,
                       cnn_variant=args.variant)
    print(f"读取 {source}: {len(units)} 个有效单元（同身份去重后；"
          f"过滤器 datasets={ds_filter or '全部'}, models={model_filter or '全部'}, "
          f"arms={arm_filter or '全部'}, variant={args.variant!r}）")
    if not units:
        print("无有效单元——检查结果文件与过滤器")
        return

    datasets = sorted({u["dataset"] for u in units})
    print(f"待绘图数据集（{len(datasets)} 个）: {', '.join(datasets)}")
    for ds in datasets:
        plot_dataset([u for u in units if u["dataset"] == ds], ds, out_dir)

    csv_path = write_summary_csv(units, out_dir)
    print(f"汇总表: {csv_path}")
    console_summary(units)
    print("\n读数提示: MAE 为绝对量纲——跨数据集不可比，臂间对比只在同数据集内"
          "解读；ETTh 每槽位仅 4 测试切片，臂间差距请结合切片数评估噪声带；"
          "MAE_src=backfill 的值来自 code_tool/backfill_mae.py 的精确后计算"
          "（记录级 mae_backfill 标记可溯源）。")


if __name__ == "__main__":
    main()
