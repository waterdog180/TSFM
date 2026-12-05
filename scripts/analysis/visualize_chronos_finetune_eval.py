# scripts/analysis/visualize_chronos_finetune_eval.py
"""
visualize_chronos_finetune_eval.py —— 微调评估轮可视化（run_chronos_finetune_
eval 配图）
============================================================================

【定位】analysis 自足（NOTE §6.9：只读结果树，不 import rag_tsfm；
  scripts 之间严禁互调——SCHEMES/SCOPES 为内联副本，锚点 =
  run_chronos_finetune.SCHEMES / chronos_adapt.config.TUNABLE_SCOPES，
  改动须人工同步）。结构约定镜像 visualize_marker_ablation.py。

【分治决断】输出默认 **picture/finetune_eval/**——results/ 只保存
  run_unit 的运行结果，一切分析产物（图）一律出 results/。

【图语义（镜像 marker 可视化的 x=臂语义，维度替换如下）】
  - **x 轴 = marker 训练方案**（SCHEMES 序，none 打头）：微调评估的
    "臂"维度 = 产物训练方案——评估单元 marker 与权重配对，方案间
    比较即 marker 机制影响；
  - 每一组"方案以外的实验参数"（数据集 × 格 × 评估臂）单独一份子图；
  - 同一数据集的所有子图画进一张 jpg（行 = 指标 MASE/wQL/MAE 分开画，
    列 = 格 × 臂），文件 = picture/finetune_eval/<数据集>.jpg；
  - **y 轴 = 原始指标值**（非 Δ 比例），越低越好；
  - **每个方案位 = 分组柱（scope 参数量档位着色）**——bias_layernorm /
    decoder_only / full 三档可训练参数量对照为主判读面（组内比 scope
    = 参数量影响；方案间比 = marker 机制影响）；
  - **y 轴高度：matplotlib 原始自动标定，唯一干预 = 确定高度时屏蔽
    tail_fmax1**（对抗臂，镜像 marker 可视化 2026-12-03 决断）——ylim
    上界取该面板非 fmax 柱的最大值 × 1.05，下界 0；fmax 柱照画、超出
    窗口部分自然截断；
  - **基底参照线**：同格同臂的 amazon/chronos-t5-tiny（未微调基底）
    记录以水平虚线入图（--no-base 关闭；缺记录则静默不画）；
  - 方案识别 = registry 引用串 leaf 解析（scheme 按 SCHEMES 键最长前缀
    匹配——scheme 名含下划线；scope 按 SCOPES 键最长后缀匹配——scope
    名同样含下划线）；未解析 leaf / 未知 scope 进控制台诊断（不入图）；
    覆盖诊断打印缺方案清单。
【运行】python scripts/analysis/visualize_chronos_finetune_eval.py
        [--results-root results] [--out-dir picture/finetune_eval]
        [--no-base]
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

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METRICS = ["MASE", "wQL", "MAE"]
METRIC_COLOR = {"MASE": "#49B3FC", "wQL": "#AF78D3", "MAE": "#F58323"}

# SCHEMES 内联副本（锚点 = scripts/experiment_scripts/run_chronos_finetune.
# SCHEMES——§6.9 人工同步纪律；仅消费方案 id 顺序，四字段规格不复制）。
# 顺序即各子图 x 轴方案序（none 基线打头，语义分组：none → tail 族 →
# head 族）。只取首轮 7 档。
SCHEMES = [
    "none",
    "tail_nan1", "tail_zero1", "tail_zero4", "tail_fmax1",
    "head_zero1", "head_zero4",
]
_SCHEME_ORDER = {s: i for i, s in enumerate(SCHEMES)}

# SCOPES 内联副本（锚点 = src/rag_tsfm/training/chronos_adapt/config.
# TUNABLE_SCOPES 的三档对照口径——人工同步纪律）。顺序即分组柱序
#（轻量 → 中量 → 全参），颜色 = 三档档位色（越重越暖）。
SCOPES = ["bias_layernorm", "decoder_only", "full"]
SCOPE_COLOR = {"bias_layernorm": "#59A14F", "decoder_only": "#4E79A7",
               "full": "#F28E2B"}
GROUP_WIDTH = 0.75               # 每方案位总宽（三根 scope 柱分摊）
BASE_MODEL_ID = "amazon/chronos-t5-tiny"   # 基底参照（锚点 = run_chronos_
                                           # finetune.BASE_MODEL_ID）
SCALE_EXCLUDE_SCHEME = "tail_fmax1"        # y 轴高度确定时唯一屏蔽方案
YLIM_MARGIN = 1.05                         # 上界边距（镜像 matplotlib 默认 5%）
BASE_LINE_KW = dict(color="#1A2029", linestyle="--", linewidth=1.0, alpha=0.7)


def load_json_records(source: str) -> list:
    """读取记录（镜像 visualize_marker_ablation 读取口径）：目录 → 聚合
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


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


def _metric_mean(rec, m):
    """run_unit 记录指标取值：论文口径 metrics[m] = {"mean": ...}（字典）
    → mean；标量旧格式兼容直取。缺/非有限 → None（调用方剔除）。"""
    v = (rec.get("metrics") or {}).get(m)
    if isinstance(v, dict):
        v = v.get("mean")
    return v if _finite(v) else None


def parse_leaf(leaf: str):
    """registry 引用 leaf → (scheme, policy, scope, seed, variant)。

    leaf 格式 = <scheme>_<policy>_<scope>_s<seed>[_<variant>]；scheme 与
    scope 名均含下划线且 scope 居 leaf 中部——scheme 按 SCHEMES 键最长
    前缀匹配；scope 逐候选以 "_<scope>_s" 分隔点切分（种子段恒接其后），
    首个命中即定；种子段 = 数字种子[_变体]。未解析 → None（调用方诊断）。
    """
    scheme = next((s for s in sorted(SCHEMES, key=len, reverse=True)
                   if leaf.startswith(s + "_")), None)
    if scheme is None:
        return None
    rest = leaf[len(scheme) + 1:]              # <policy>_<scope>_s<seed>[...]
    for scope in sorted(SCOPES, key=len, reverse=True):
        parts = rest.split(f"_{scope}_s", 1)
        if len(parts) != 2:
            continue
        policy, seed_part = parts
        seed_tok = seed_part.split("_", 1)[0]
        if not seed_tok.isdigit():
            continue
        variant = seed_part.split("_", 1)[1] if "_" in seed_part else ""
        return scheme, policy, scope, int(seed_tok), variant
    return None


def collect(records, include_base: bool = True):
    """记录 → (tables, base_refs, stats)：tables = {(ds, C, H, arm):
    {scheme: {scope: {metric: v}}}}；base_refs = {(ds, C, H, arm):
    {metric: v}}（未微调基底同格同臂参照）；stats = 剔除/未解析计数
    诊断（镜像 marker 可视化排查面）。"""
    from collections import Counter
    tables, base_refs = {}, {}
    stats = {"n_total": len(records), "n_mase_nan": 0, "n_no_config": 0,
             "n_non_ft_model": 0, "n_unparsed_leaf": 0,
             "unknown_scope": Counter()}
    for rec in records:
        cfg = rec.get("config") or {}
        data = cfg.get("data") or {}
        chrono = cfg.get("chronos") or {}
        if not ("dataset_name" in data and "context_length" in data
                and "prediction_length" in data and "model_id" in chrono):
            stats["n_no_config"] += 1
            continue
        if _metric_mean(rec, "MASE") is None:
            stats["n_mase_nan"] += 1
            continue
        mid = chrono["model_id"]
        if mid.startswith("registry:"):
            rel = mid.split("|", 1)[-1] if "|" in mid else ""
            parsed = parse_leaf(Path(rel).name)
            if parsed is None:
                stats["n_unparsed_leaf"] += 1
                continue
            scheme, _, scope, _, _ = parsed
            if scope not in SCOPES:
                stats["unknown_scope"][scope] += 1
                continue
        elif include_base and mid == BASE_MODEL_ID:
            g = (data["dataset_name"], data["context_length"],
                 data["prediction_length"], rec.get("retrieval_method"))
            base_refs.setdefault(g, {m: _metric_mean(rec, m) for m in METRICS})
            continue
        else:
            stats["n_non_ft_model"] += 1
            continue
        g = (data["dataset_name"], data["context_length"],
             data["prediction_length"], rec.get("retrieval_method"))
        tables.setdefault(g, {}).setdefault(scheme, {})[scope] = \
            {m: _metric_mean(rec, m) for m in METRICS}
    return tables, base_refs, stats


def plot_dataset(ds, groups, base_refs, out_dir, show_base: bool) -> bool:
    """一张 jpg = 一个数据集：行 = 指标（分开画），列 = 格 × 臂，
    x = 方案（none 打头），每方案位 = scope 分组柱，y = 原始指标值，
    ylim 唯一干预 = 屏蔽 tail_fmax1；基底参照 = 水平虚线。"""
    ds_groups = sorted([g for g in groups if g[0] == ds], key=str)
    if not ds_groups:
        return False
    cols = len(ds_groups)
    fig, axes = plt.subplots(len(METRICS), cols,
                             figsize=(4.6 * cols, 2.9 * len(METRICS)),
                             sharex="col", squeeze=False)

    for ci, g in enumerate(ds_groups):
        _, c, h, algo = g
        table = groups[g]
        for ri, m in enumerate(METRICS):
            ax = axes[ri][ci]
            present = [s for s in SCHEMES if s in table]
            for ai, scheme in enumerate(present):
                scopes = table[scheme]
                w = GROUP_WIDTH / max(len(SCOPES), 1)
                for si, scope in enumerate(SCOPES):
                    v = scopes.get(scope, {}).get(m)
                    if not _finite(v):
                        continue
                    off = (si - (len(SCOPES) - 1) / 2) * w
                    ax.bar(ai + off, v, width=w * 0.92,
                           color=SCOPE_COLOR[scope],
                           label=scope if (ci == 0 and ri == 0
                                           and scheme == present[0]) else None)
                # fmax 柱照画；y 轴高度确定时屏蔽（镜像 marker 决断）
            xs = list(range(len(present)))
            if xs:
                ax.set_xticks(xs)
                ax.set_xticklabels(present, rotation=45, ha="right",
                                   fontsize=7)
            # y 轴高度：非 fmax 柱 + 基底参照线的最大值 × 1.05
            scale_vals = []
            for s in present:
                if s == SCALE_EXCLUDE_SCHEME:
                    continue
                for scope in table[s]:
                    v = table[s][scope].get(m)
                    if _finite(v):
                        scale_vals.append(v)
            base = (base_refs.get(g, {}).get(m)
                    if (show_base and g in base_refs) else None)
            if scale_vals:
                top = max(scale_vals)
                if base is not None and _finite(base):
                    top = max(top, base)
                ax.set_ylim(0, max(top, 0.0) * YLIM_MARGIN)
            if base is not None and _finite(base):
                ax.axhline(base, **BASE_LINE_KW)
                if ri == 0 and ci == 0:
                    ax.plot([], [], **BASE_LINE_KW, label="base (no ft)")
            ax.axhline(0, color="#1A2029", linewidth=0.8)
            if ri == 0:
                ax.set_title(f"C{c}H{h} · {algo}", fontsize=10)
            if ci == 0:
                ax.set_ylabel(f"{m} (raw, lower better)", fontsize=9)
            ax.tick_params(axis="y", labelsize=7)
    handles, labels_ = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels_, loc="upper right", fontsize=8, ncol=4)
    fig.suptitle(f"{ds} — finetune eval: raw metric by marker scheme\n"
                 f"(grouped bars = tunable scope; dashed = base {BASE_MODEL_ID}; "
                 f"fmax1 excluded from y-axis scaling)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_dir / f"{ds}.jpg", dpi=150)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(
        description="微调评估轮可视化（x=训练方案，scope 分组柱，y=原始指标值，"
                    "自动标定仅屏蔽 fmax1；每组格×臂一份子图；同数据集一张 jpg）")
    ap.add_argument("--results-root", default="results",
                    help="分级 result 根目录（只读）")
    ap.add_argument("--out-dir", default="picture/finetune_eval",
                    help="输出目录（默认 picture/finetune_eval——分治：不进 results/）")
    ap.add_argument("--no-base", action="store_true",
                    help="不画基底参照虚线")
    args = ap.parse_args()

    records = load_json_records(args.results_root)
    print(f"读取记录 {len(records)} 条（{args.results_root}）")
    tables, base_refs, stats = collect(records, include_base=not args.no_base)
    if stats["n_mase_nan"]:
        print(f"提示：{stats['n_mase_nan']} 条记录 MASE 非有限，已剔除")
    if stats["n_no_config"]:
        print(f"提示：{stats['n_no_config']} 条记录缺 config 身份字段，已剔除")
    if stats["n_non_ft_model"]:
        print(f"提示：{stats['n_non_ft_model']} 条记录为其它模型"
              f"（非 registry 微调产物 / 非基底），已剔除")
    if stats["n_unparsed_leaf"]:
        print(f"提示：{stats['n_unparsed_leaf']} 条记录 registry leaf 未解析，"
              f"已剔除（方案/范围表漂移？核对锚点）")
    if stats["unknown_scope"]:
        print("提示：以下 scope 未匹配三档表（不入图）——")
        for k, n in stats["unknown_scope"].most_common(10):
            print(f"  ×{n}  {k}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = sorted({g[0] for g in tables})
    made = 0
    for ds in datasets:
        ds_groups = {g: t for g, t in tables.items() if g[0] == ds}
        for g, t in sorted(ds_groups.items(), key=str):
            missing = [s for s in SCHEMES if s not in t]
            n_units = sum(len(sc) for sc in t.values())
            if missing:
                print(f"诊断 {ds} C{g[1]}H{g[2]}·{g[3]}: "
                      f"{len(t)} 方案有记录（{n_units} 个 scope 单元），"
                      f"缺 {len(missing)}: "
                      f"{missing[:8]}{'…' if len(missing) > 8 else ''}")
        if plot_dataset(ds, ds_groups, base_refs, out_dir,
                        show_base=not args.no_base):
            made += 1
            print(f"出图 {ds} → {out_dir / f'{ds}.jpg'}")
        else:
            print(f"{ds}: 无可用数据")
    print(f"输出 {made} 张 jpg → {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
