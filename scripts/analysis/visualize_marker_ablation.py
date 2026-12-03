# scripts/analysis/visualize_marker_ablation.py
"""
visualize_marker_ablation.py —— 段间标记消融可视化（TODO C 实验面配图）
========================================================================

【定位】run_marker_ablation.py 的配套可视化（NOTE §6.9：analysis 自足，
  只读结果树，不 import rag_tsfm；scripts 之间严禁互调——ARMS 臂表为
  内联副本，锚点 = run_marker_ablation.ARMS，改动须人工同步）。

【分治决断（2026-12-02 用户指令）】输出默认 **picture/marker_ablation/**
  ——results/ 只保存 run_unit 的运行结果，一切分析产物（图/汇总 CSV）
  一律出 results/。

【图语义（2026-12-03 用户三轮指令定稿）】**x 轴 = marker 实验臂**：
  - 每一组"marker 以外的实验参数"（数据集 × 格 × 算法）单独一份子图；
  - 同一数据集的所有子图画进一张 jpg（行 = 评价指标 MASE/wQL/MAE 分开
    画，列 = 格 × 算法），文件 = picture/marker_ablation/<数据集>.jpg；
  - **y 轴 = 原始指标值**（非 Δ 比例）——无标记基线臂作为第一根参照柱
    入图（"none"），越低越好；
  - **y 轴高度：matplotlib 原始自动标定，唯一干预 = 确定高度时屏蔽
    tail_fmax1**（用户指令 2026-12-03：中位数 cap / symlog / 裁剪标注
    等全部回撤，从零修改）——ylim 上界取该面板非 fmax 柱的最大值 ×
    1.05（镜像 matplotlib 默认 5% 边距），下界 0（原始指标非负）；
    fmax 柱照画、超出窗口部分自然截断；
  - 机制门（tail_nan1 vs 基线 ΔMASE ≈ 0）由原始值内部换算，打印控制台
    并标注数据集图 suptitle；
  - 臂识别 = marker 四字段**归一化反查**（字符串模式串 + 旧版数值化
    表示双兼容，2026-12-04 真机"只有 nan 臂出柱"修复）；控制台输出
    臂覆盖诊断（缺臂清单 + 未匹配字段组合计数）——若仍大面积缺臂，
    说明结果树本身缺记录（实验未跑全/失败未落盘），需重跑实验。
【判读约定】机制门 FAIL → 其余臂解读前先查机制；ETTh 小格（~4 切片）
  仅方向参考，weather 大格为主判据。
【运行】python scripts/analysis/visualize_marker_ablation.py
        [--results-root results] [--out-dir picture/marker_ablation]
"""

import argparse
import json
import math
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for _p in (str(REPO_ROOT),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# 数值模式反查（兼容旧版数值化记录的 marker_*_value 字段；锚点 =
# src/rag_tsfm/retrieval/assemble.MARKER_SCALAR_MODES，改动须人工同步）
_NUMERIC_MODE_REVERSE = [
    (0.0, "zero"), (1.0, "p1"), (2.0, "p2"), (3.0, "p3"), (-3.0, "m3"),
    (10.0, "p10"), (15.0, "p15"),
    (float(np.finfo(np.float32).max), "float_max"),
    (float(np.finfo(np.float32).min), "float_min"),
]

METRICS = ["MASE", "wQL", "MAE"]
METRIC_COLOR = {"MASE": "#49B3FC", "wQL": "#AF78D3", "MAE": "#F58323"}
ALGO_PANELS = ["naive_raf", "random_retrieval"]
GATE_TOL_PCT = 0.5              # 机制门容差（|ΔMASE%| 均值）
SCALE_EXCLUDE_ARM = "tail_fmax1"  # y 轴高度确定时唯一屏蔽臂（用户指令 2026-12-03）
YLIM_MARGIN = 1.05              # 上界边距（镜像 matplotlib 默认 5%）

# ARMS 内联副本（锚点 = scripts/experiment_scripts/run_marker_ablation.ARMS
# ——§6.9 人工同步纪律；仅消费 (arm_id, head, tail)，语义说明不复制）。
# 顺序即各子图 x 轴臂序（基线在最前，语义分组：对照 → tail 族 → head 族
# → 组合）。
ARMS = [
    ("none",         None,              None),
    ("tail_nan1",    None,              (1, "nan")),
    ("tail_zero1",   None,              (1, "zero")),
    ("tail_zero4",   None,              (4, "zero")),
    ("tail_fmax1",   None,              (1, "float_max")),
    ("tail_p1",      None,              (1, "p1")),
    ("tail_p2",      None,              (1, "p2")),
    ("tail_p3",      None,              (1, "p3")),
    ("tail_m3",      None,              (1, "m3")),
    ("tail_p10",     None,              (1, "p10")),
    ("tail_p15",     None,              (1, "p15")),
    ("tail_maxabs2", None,              (1, "maxabs2")),
    ("tail_maxabs5", None,              (1, "maxabs5")),
    ("tail_carry1",  None,              (1, "carry")),
    ("tail_ramp4",   None,              (4, "ramp")),
    ("tail_sparse5", None,              (5, "sparse")),
    ("tail_alt4",    None,              (4, "altsigma")),
    ("tail_sine8",   None,              (8, "sine")),
    ("head_zero1",   (1, "zero"),       None),
    ("head_zero4",   (4, "zero"),       None),
    ("head_sand4",   (4, "sandwich"),   None),
    ("both_zero1",   (1, "zero"),       (1, "zero")),
]
_ARM_ORDER = [a[0] for a in ARMS]                    # x 轴臂序（none 打头）


def load_json_records(source: str) -> list:
    """读取记录（镜像 visualize_comparison 读取口径）：目录 → 聚合
    <root>/*/*/*/units.json（跳过 _layout_header 文件头）；单文件直读。"""
    path = Path(source)
    files = (sorted(path.glob("*/*/*/units.json")) if path.is_dir()
             else [path])
    if not files:
        raise FileNotFoundError(f"目录下无叶子文件（*/<模型>/<算法>/units.json）: {path}")
    recs = []
    for fp in files:
        payload = json.loads(fp.read_text(encoding="utf-8"))
        recs += [r for r in payload
                 if isinstance(r, dict) and not r.get("_layout_header")]
    return recs


def _norm_len(v):
    """长度归一化：int(v)（1.0→1）；None/不可解析 → None。"""
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _norm_mode(v):
    """模式值归一化（用户真机故障修复 2026-12-04：只认字符串导致除 nan
    外全部落 custom 空白）——字符串 strip 原样；float nan → "nan"；
    ±inf → float_max/float_min；有限数值反查 _NUMERIC_MODE_REVERSE
    （兼容旧版数值化记录）；空串/不可解析 → None。"""
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip()
        return s if s else None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f):
        return "nan"
    if math.isinf(f):
        return "float_max" if f > 0 else "float_min"
    for num, name in _NUMERIC_MODE_REVERSE:
        if f == num or abs(f - num) <= 1e-6 * max(1.0, abs(num)):
            return name
    return None


def _spec_key(head, tail):
    """ARMS 规格对 → 归一化 (hl, hv, tl, tv) 四元组。"""
    return (_norm_len(head[0]) if head else None,
            _norm_mode(head[1]) if head else None,
            _norm_len(tail[0]) if tail else None,
            _norm_mode(tail[1]) if tail else None)


_ARM_LOOKUP = {_spec_key(a[1], a[2]): a[0] for a in ARMS}


def _arm_of(rec):
    """记录 → (arm_id 或 custom 诊断键)：marker 四字段归一化后反查
    ARMS 表（双表示兼容）；未命中 → custom[...] 键（携带原始字段供
    控制台诊断，不入图）。"""
    r = (rec.get("config") or {}).get("retrieval") or {}
    hl, hv = r.get("marker_head_len"), r.get("marker_head_value")
    tl, tv = r.get("marker_tail_len"), r.get("marker_tail_value")
    arm = _ARM_LOOKUP.get((_norm_len(hl), _norm_mode(hv),
                           _norm_len(tl), _norm_mode(tv)))
    if arm:
        return arm
    if all(v is None for v in (hl, hv, tl, tv)):
        return "unknown-no-marker-fields"
    return (f"custom head={hl!r} x {hv!r} / tail={tl!r} x {tv!r}")


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def collect(records):
    """记录 → (tables, stats)：tables = {(ds, C, H, algo): {arm_id:
    {metric: **原始指标值**}}}——按"臂以外实验参数组"（格 × 算法）聚合；
    stats = 剔除/未匹配计数诊断（用户真机"只有 nan 臂"排查）。"""
    from collections import Counter
    tables, stats = {}, {"n_total": len(records), "n_mase_nan": 0,
                         "n_no_config": 0, "custom": Counter()}
    for rec in records:
        cfg = rec.get("config") or {}
        data = cfg.get("data") or {}
        if not ("dataset_name" in data and "context_length" in data
                and "prediction_length" in data):
            stats["n_no_config"] += 1
            continue
        if not _finite(rec.get("metrics", {}).get("MASE")):
            stats["n_mase_nan"] += 1
            continue
        arm = _arm_of(rec)
        if arm.startswith("custom") or arm.startswith("unknown"):
            stats["custom"][arm] += 1
            continue
        g = (data["dataset_name"], data["context_length"],
             data["prediction_length"], rec.get("retrieval_method"))
        tables.setdefault(g, {})[arm] = rec.get("metrics", {})
    return tables, stats


def plot_dataset(ds, groups, out_dir) -> bool:
    """一张 jpg = 一个数据集：行 = 指标（分开画），列 = 格 × 算法，
    x = 臂（none 基线打头），y = 原始指标值，matplotlib 原始自动标定
    （唯一干预：高度确定时屏蔽 tail_fmax1）。"""
    ds_groups = sorted([g for g in groups if g[0] == ds], key=str)
    if not ds_groups:
        return False
    cols = len(ds_groups)
    fig, axes = plt.subplots(len(METRICS), cols,
                             figsize=(3.8 * cols, 2.7 * len(METRICS)),
                             sharex="col", squeeze=False)

    # 机制门：tail_nan1 vs 基线（原始值内部换算 Δ%）
    gate_txt = ""
    gate_vals = []
    for g in ds_groups:
        d_nan, d_base = groups[g].get("tail_nan1"), groups[g].get("none")
        if d_nan and d_base and _finite(d_nan.get("MASE")) and \
                _finite(d_base.get("MASE")) and d_base["MASE"] != 0:
            gate_vals.append((d_nan["MASE"] - d_base["MASE"])
                             / abs(d_base["MASE"]) * 100)
    if gate_vals:
        mean_d = sum(gate_vals) / len(gate_vals)
        ok = abs(mean_d) <= GATE_TOL_PCT
        gate_txt = (f"mechanism gate: {'PASS' if ok else 'FAIL'} "
                    f"(nan vs base mean dMASE {mean_d:+.2f}%)")
        if not ok:
            print(f"机制门 {ds}: {len(gate_vals)} 格 MASE 平均 Δ = "
                  f"{mean_d:+.3f}% → FAIL")

    for ci, g in enumerate(ds_groups):
        _, c, h, algo = g
        table = groups[g]
        for ri, m in enumerate(METRICS):
            ax = axes[ri][ci]
            xs, ys = [], []
            for ai, arm in enumerate(_ARM_ORDER):
                d = table.get(arm)
                if d and _finite(d.get(m)):
                    xs.append(ai)
                    ys.append(d[m])
            if ys:
                ax.bar(xs, ys, width=0.75, color=METRIC_COLOR[m])
                ax.axhline(0, color="#1A2029", linewidth=0.8)
                # y 轴高度：原始自动标定的唯一干预 = 屏蔽 tail_fmax1——
                # 上界 = 非 fmax 柱最大值 × 1.05（镜像 matplotlib 默认 5%
                # 边距），下界 0（原始指标非负）；fmax 柱照画、超窗截断
                scale_vals = [table[a][m] for a in table
                              if a != SCALE_EXCLUDE_ARM
                              and _finite(table[a].get(m))]
                if scale_vals:
                    ax.set_ylim(0, max(max(scale_vals), 0.0) * YLIM_MARGIN)
            ax.set_xticks(range(len(_ARM_ORDER)))
            ax.set_xticklabels(_ARM_ORDER, rotation=45, ha="right", fontsize=6.5)
            if ri == 0:
                ax.set_title(f"C{c}H{h} · {algo}", fontsize=10)
            if ci == 0:
                ax.set_ylabel(f"{m} (raw, lower better)", fontsize=9)
            ax.tick_params(axis="y", labelsize=7)
    fig.suptitle(f"{ds} — raw metric by marker arm\n{gate_txt}  "
                 f"(fmax1 excluded from y-axis scaling)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / f"{ds}.jpg", dpi=150)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(
        description="段间标记消融可视化（x=臂；y=原始指标值，自动标定仅屏蔽 fmax1；"
                    "每组臂外参数一份子图；同数据集一张 jpg；指标分行）")
    ap.add_argument("--results-root", default="results",
                    help="分级 result 根目录（只读）")
    ap.add_argument("--out-dir", default="picture/marker_ablation",
                    help="输出目录（默认 picture/marker_ablation——分治：不进 results/）")
    args = ap.parse_args()

    records = load_json_records(args.results_root)
    print(f"读取记录 {len(records)} 条（{args.results_root}）")
    tables, stats = collect(records)
    if stats["n_mase_nan"]:
        print(f"提示：{stats['n_mase_nan']} 条记录 MASE 非有限，已剔除")
    if stats["n_no_config"]:
        print(f"提示：{stats['n_no_config']} 条记录缺 config.data 身份字段，已剔除")
    if stats["custom"]:
        print("提示：以下标记字段组合未匹配到 ARMS 表（不入图）——"
              "多为旧版数值化/异版记录：")
        for k, n in sorted(stats["custom"].items(), key=str)[:10]:
            print(f"  ×{n}  {k}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = sorted({g[0] for g in tables})
    made = 0
    for ds in datasets:
        ds_groups = {g: t for g, t in tables.items() if g[0] == ds}
        for g, t in sorted(ds_groups.items(), key=str):
            missing = [a for a in _ARM_ORDER if a not in t]
            if missing:
                print(f"诊断 {ds} C{g[1]}H{g[2]}·{g[3]}: "
                      f"{len(t)} 臂有记录，缺 {len(missing)}: "
                      f"{missing[:8]}{'…' if len(missing) > 8 else ''}")
        if plot_dataset(ds, tables, out_dir):
            made += 1
            print(f"出图 {ds} → {out_dir / f'{ds}.jpg'}")
        else:
            print(f"{ds}: 无可用数据")
    print(f"输出 {made} 张 jpg → {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
