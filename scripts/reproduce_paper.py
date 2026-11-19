
#!/usr/bin/env python3
"""reproduce_paper.py — RAF 论文（Tire et al., 2026, arXiv:2411.08249v2）Chronos 部分
一比一复现入口。作为项目边缘程序调用现有代码工具，不侵入 src/ 与既有 config。

复现范围与口径（全部经源码 / 原仓库 YAML / 论文逐项核对）：
  零样本（论文 Table 1/2，分 H 明细 = 附录 F Table 18-23/24-29）：
    Benchmark I  : 6 数据集 × {chronos-t5-mini, chronos-t5-base} ×
                   {naive_raf, no_retrieval} × C ∈ {50,75,100,150} × H ∈ {10,15,20} = 288 单元
    Benchmark II : 5 数据集 × 2 模型 × 2 方法 × C ∈ {10,15,18,21} × H ∈ {3,4,5} = 240 单元
    data_config  = 原仓库 configs/benchmark-{1,2}/*.yaml 逐条照抄
                  （hf_repo/offset=-H/prediction_length=H/num_rolls=1/distance=20）；
    split        = 0.7/0.1/0.2 @ seed 42（原代码 train_test_split 口径）；
    sampling     = 原代码 predict 全默认（num_samples=20, temperature=1.0, top_k=50, top_p=1.0,
                   bfloat16）；论文未固定采样种子，sampling_seed=42 仅保证本次运行内部
                   确定性 → 结果为统计复现口径，与论文数值允许抽样噪声级偏差；
    检索         = naive_raf top_n=1（论文单条检索；top_n>1 当前实现为逐点平均，
                   与论文 D.3 口径不符，复现必须保持 1）；
    指标         = gluonts MASE + MeanWeightedSumQuantileLoss @ quantiles 0.1..0.9（与原代码一致）。
  微调（论文 Table 17 / 附录 E）：C=75, H=10，Benchmark I 6 数据集，
    {Baseline FT: no_retrieval, Advanced RAF: naive_raf} × {mini: 400 steps, base: 1000 steps}，
    lr 1e-5 linear 衰减至 0（论文 App.E + 原 README CLI 口径），batch 32，grad_accum 1；
    窗口：raf 派生 2C+H=160 / baseline 派生 C=75；min_past 复刻旧 YAML（60/30）。
    训练 Spec 见 configs/train/raf_paper_reproduction_finetune.yaml（24 个 run，
    与评估侧 finetune 块 namespace 完全对齐 → V8 参数检索直接命中）。

用法（仓库根目录）：
    # 1) 零样本评估（断点续跑：skip_existing 自动跳过已完成单元）
    python scripts/reproduce_paper.py --stage eval \
        --config configs/new_configs/raf_paper_reproduction.yaml \
        [--benchmark b1|b2] [--dataset monash_weather] [--model mini|base] \
        [--method naive_raf|no_retrieval] [--limit 20] [--fail-fast]
    #    --dry-run：只做前置校验并列出将执行的单元，不加载模型不训练
    # 2) Table 17 微调训练（先训练后评估）
    python scripts/reproduce_paper.py --stage train \
        --config configs/train/raf_paper_reproduction_finetune.yaml \
        [--dataset ETTh] [--model base] [--kind raf|baseline] [--smoke] [--force]
    # 3) 结果对照（零样本聚合相对分 + Table 17 数值比对）
    python scripts/reproduce_paper.py --stage report

产出结果文件（config 内 result_path 指定，复现专用不污染既有 results）：
    results/paper_reproduction/zeroshot.json
    results/paper_reproduction/table17_finetune.json
"""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

B1_DATASETS = {"ETTh", "monash_weather", "monash_traffic", "monash_fred_md",
               "monash_covid_deaths", "nn5"}
ZS_RESULT = "results/paper_reproduction/zeroshot.json"
FT_RESULT = "results/paper_reproduction/table17_finetune.json"

# 论文 Table 17（附录 E）参考数值：C=75, H=10，WQL / MASE
# regime: baseline(零样本) / naive_raf(零样本) / baseline_ft / advanced_raf
TABLE17 = {
    "mini": {
        "ETTh":               {"baseline": (0.089, 0.893), "naive_raf": (0.079, 1.020),
                               "baseline_ft": (0.081, 0.800), "advanced_raf": (0.073, 0.736)},
        "monash_weather":     {"baseline": (0.170, 1.308), "naive_raf": (0.166, 1.265),
                               "baseline_ft": (0.163, 1.200), "advanced_raf": (0.159, 1.176)},
        "monash_traffic":     {"baseline": (0.234, 1.561), "naive_raf": (0.225, 1.524),
                               "baseline_ft": (0.157, 1.013), "advanced_raf": (0.154, 0.930)},
        "monash_fred_md":     {"baseline": (0.085, 0.592), "naive_raf": (0.055, 0.582),
                               "baseline_ft": (0.028, 0.689), "advanced_raf": (0.019, 0.566)},
        "monash_covid_deaths": {"baseline": (0.007, 8.765), "naive_raf": (0.009, 9.229),
                                "baseline_ft": (0.005, 8.620), "advanced_raf": (0.008, 8.910)},
        "nn5":                {"baseline": (0.217, 0.680), "naive_raf": (0.175, 0.563),
                               "baseline_ft": (0.152, 0.460), "advanced_raf": (0.125, 0.401)},
    },
    "base": {
        "ETTh":               {"baseline": (0.074, 0.800), "naive_raf": (0.040, 0.625),
                               "baseline_ft": (0.072, 0.759), "advanced_raf": (0.036, 0.580)},
        "monash_weather":     {"baseline": (0.154, 1.226), "naive_raf": (0.151, 1.200),
                               "baseline_ft": (0.149, 1.151), "advanced_raf": (0.150, 1.131)},
        "monash_traffic":     {"baseline": (0.171, 1.443), "naive_raf": (0.184, 1.608),
                               "baseline_ft": (0.151, 1.237), "advanced_raf": (0.160, 1.331)},
        "monash_fred_md":     {"baseline": (0.112, 0.577), "naive_raf": (0.019, 0.500),
                               "baseline_ft": (0.077, 0.552), "advanced_raf": (0.017, 0.475)},
        "monash_covid_deaths": {"baseline": (0.006, 5.492), "naive_raf": (0.006, 5.124),
                                "baseline_ft": (0.003, 8.793), "advanced_raf": (0.002, 8.275)},
        "nn5":                {"baseline": (0.156, 0.524), "naive_raf": (0.135, 0.481),
                               "baseline_ft": (0.129, 0.386), "advanced_raf": (0.115, 0.378)},
    },
}


def _model_tag(model_id: str) -> str:
    return model_id.split("-")[-1]


def _retrieval_name(cfg) -> str:
    """兼容哨兵 dict 与已挂载 dataclass 两种形态。"""
    rc = cfg.retrieval_config
    return rc["name"] if isinstance(rc, dict) else rc.name


# ---------------------------------------------------------------------------
# stage: eval
# ---------------------------------------------------------------------------
def stage_eval(args) -> int:
    from RAG_TSFM.config_util import load_experiment_configs
    from RAG_TSFM.pipeline.experiment_manager import ExperimentManager, ManagerConfig

    configs = load_experiment_configs(args.config)
    picked, dropped = [], 0
    for cfg in configs:
        if args.benchmark == "b1" and cfg.data_config.name not in B1_DATASETS:
            dropped += 1; continue
        if args.benchmark == "b2" and cfg.data_config.name in B1_DATASETS:
            dropped += 1; continue
        if args.benchmark == "t17" and "table17" not in cfg.result_path:
            dropped += 1; continue
        if args.dataset and cfg.data_config.name != args.dataset:
            dropped += 1; continue
        if args.model and _model_tag(cfg.chronos_config.model_id) != args.model:
            dropped += 1; continue
        if args.method and _retrieval_name(cfg) != args.method:
            dropped += 1; continue
        picked.append(cfg)
    if args.limit:
        picked = picked[: args.limit]
    if not picked:
        print("过滤后无单元可执行——检查 --benchmark/--dataset/--model/--method 组合。")
        return 1

    print(f"选中 {len(picked)} / {len(configs)} 个单元"
          f"（benchmark={args.benchmark or 'all'}, dataset={args.dataset or 'all'}, "
          f"model={args.model or 'all'}, method={args.method or 'all'}, limit={args.limit or '-'}）")

    mc = ManagerConfig(skip_existing=not args.force_rerun, fail_fast=args.fail_fast)
    manager = ExperimentManager(picked, manager_config=mc)

    if args.dry_run:
        issues = manager.validate()
        print("── dry-run：前置校验结果 ──")
        if not issues:
            print("  校验通过：无 ERROR / WARN")
        for it in issues:
            print(f"  [{it.level}] unit={it.config_index}: {it.message}")
        print("── 将执行的单元清单（前 20）──")
        for cfg in picked[:20]:
            ft = getattr(cfg.chronos_config, "finetune", None)
            print(f"  {cfg.data_config.name} C={cfg.data_config.max_history} "
                  f"H={cfg.data_config.prediction_length} "
                  f"{_model_tag(cfg.chronos_config.model_id)} {_retrieval_name(cfg)}"
                  + (f" ft={ft['namespace']}" if ft else ""))
        if len(picked) > 20:
            print(f"  … 共 {len(picked)} 个")
        return 0

    report = manager.run()
    print(f"完成: success={report.success} skipped={report.skipped} failed={report.failed}")
    for r in report.results:
        if r.status == "failed":
            print(f"  FAILED unit {r.config_index} "
                  f"({r.dataset_name}/{r.retrieval_method}): {r.error}")
    return 0 if report.failed == 0 else 1


# ---------------------------------------------------------------------------
# stage: train（Table 17 微调：多文档 Spec YAML → 逐个 run_finetune）
# ---------------------------------------------------------------------------
def stage_train(args) -> int:
    import yaml
    from RAG_TSFM.training.chronos import load_finetune_spec, run_finetune

    docs = [d for d in yaml.safe_load_all(Path(args.config).read_text(encoding="utf-8")) if d]
    print(f"读取 {len(docs)} 个微调 Spec（多文档）")
    ran = 0
    with tempfile.TemporaryDirectory(prefix="repro_spec_") as td:
        for i, doc in enumerate(docs):
            ns = doc["chronos_finetune"]["namespace"]
            if args.dataset and doc["data_config"]["name"] != args.dataset:
                continue
            if args.model and f"_{args.model}_" not in ns:
                continue
            if args.kind and not ns.endswith(f"_{args.kind}"):
                continue
            spec_file = Path(td) / f"spec_{i}.yaml"
            spec_file.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False),
                                 encoding="utf-8")
            spec = load_finetune_spec(spec_file)
            print(f"[{i + 1}/{len(docs)}] 训练 {spec.namespace} "
                  f"(init={spec.init_model_id}, steps={spec.training.get('max_steps')})")
            summary = run_finetune(spec, smoke=args.smoke, force=args.force,
                                   batch_size=args.batch_size, torch_dtype=args.torch_dtype)
            print(f"    → {summary}")
            ran += 1
    print(f"完成 {ran} 个微调 run。")
    if ran == 0:
        print("没有匹配的 Spec——检查 --dataset/--model/--kind 过滤条件。")
        return 1
    print("下一步: python scripts/reproduce_paper.py --stage eval --benchmark t17")
    return 0


# ---------------------------------------------------------------------------
# stage: report
# ---------------------------------------------------------------------------
def _load(path: str) -> list[dict]:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def _avg_over_h(recs, ds, model, method):
    """论文口径：对同一 (dataset, model, method, C) 先跨 H 平均（等权），再跨 C 汇总。"""
    from collections import defaultdict
    per_c = defaultdict(list)  # C -> [(wql, mase)]
    for r in recs:
        c = r["config"]
        if c["data_config"]["name"] != ds:
            continue
        if _model_tag(c["chronos_config"]["model_id"]) != model:
            continue
        rc = c["retrieval_config"]
        name = rc["name"]
        if name != method:
            continue
        m = r.get("metrics") or {}
        wql, mase = m.get("mean_weighted_sum_quantile_loss"), m.get("MASE[0.5]", m.get("MASE"))
        if wql is None or mase is None:
            return None
        per_c[c["data_config"]["max_history"]].append((wql, mase))
    if not per_c:
        return None
    out = {}
    for C, vals in per_c.items():
        out[C] = (sum(v[0] for v in vals) / len(vals), sum(v[1] for v in vals) / len(vals))
    return out


def stage_report(args) -> int:
    zs = _load(ZS_RESULT)
    ft = _load(FT_RESULT)
    if not zs and not ft:
        print(f"尚无结果文件（{ZS_RESULT} / {FT_RESULT}）。先运行 --stage eval / --stage train。")
        return 1

    # ── 零样本：聚合相对分（论文 F.5：r_{d,C} = RAF/baseline，几何平均 across C）──
    print("═══ 零样本聚合相对分（<1 = RAF 优于 baseline；论文 F.5 参考值见括号）═══")
    for model in ("mini", "base"):
        for ds in sorted(B1_DATASETS):
            raf = _avg_over_h(zs, ds, model, "naive_raf")
            base = _avg_over_h(zs, ds, model, "no_retrieval")
            if not raf or not base:
                continue
            common = sorted(set(raf) & set(base))
            if not common:
                continue
            r_wql = math.prod(raf[C][0] / base[C][0] for C in common) ** (1 / len(common))
            r_mase = math.prod(raf[C][1] / base[C][1] for C in common) ** (1 / len(common))
            print(f"  ({model}) {ds:22s} r_WQL={r_wql:.3f}  r_MASE={r_mase:.3f}  (C={common})")

    # ── Table 17 对照（C=75, H=10）──
    if ft:
        print("\n═══ Table 17 对照（C=75, H=10；括号内为论文参考值）═══")
        for model in ("mini", "base"):
            for ds in sorted(B1_DATASETS):
                ref = TABLE17[model][ds]
                for regime, method in (("baseline", "no_retrieval"), ("naive_raf", "naive_raf"),
                                       ("baseline_ft", "no_retrieval"), ("advanced_raf", "naive_raf")):
                    recs = [r for r in (zs if regime in ("baseline", "naive_raf") else ft)
                            if r["config"]["data_config"]["name"] == ds
                            and _model_tag(r["config"]["chronos_config"]["model_id"]) == model
                            and (r["config"]["retrieval_config"]["name"]) == method
                            and r["config"]["data_config"]["max_history"] == 75
                            and r["config"]["data_config"]["prediction_length"] == 10]
                    if not recs:
                        continue
                    r = recs[-1]
                    m = r.get("metrics") or {}
                    wql, mase = m.get("mean_weighted_sum_quantile_loss"), m.get("MASE[0.5]", m.get("MASE"))
                    if wql is None:
                        continue
                    rw, rm = ref[regime]
                    print(f"  ({model}) {ds:22s} {regime:12s} "
                          f"WQL {wql:.3f} ({rw:.3f})  MASE {mase:.3f} ({rm:.3f})")
    print("\n说明：论文未固定采样种子 → 数值为统计复现口径；偏差应在抽样噪声量级，")
    print("系统性的数值漂移需排查 data_config/sampling 口径（见 config 头部注释）。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="RAF 论文复现入口（调用现有 RAG_TSFM 代码）")
    sub = ap.add_subparsers(dest="stage", required=True)

    ev = sub.add_parser("eval", help="零样本 / Table 17 评估（ExperimentManager）")
    ev.add_argument("--config", default="configs/new_configs/raf_paper_reproduction.yaml")
    ev.add_argument("--benchmark", choices=["b1", "b2", "t17"], help="按 benchmark 过滤")
    ev.add_argument("--dataset", help="按数据集名过滤（如 monash_weather）")
    ev.add_argument("--model", choices=["mini", "base"], help="按 Chronos 型号过滤")
    ev.add_argument("--method", choices=["naive_raf", "no_retrieval"], help="按检索方法过滤")
    ev.add_argument("--limit", type=int, help="只跑前 N 个选中单元（验证意义运行）")
    ev.add_argument("--force-rerun", action="store_true", help="禁用 skip_existing 强制重算")
    ev.add_argument("--fail-fast", action="store_true")
    ev.add_argument("--dry-run", action="store_true", help="只校验并列出单元，不执行")
    ev.set_defaults(fn=stage_eval)

    tr = sub.add_parser("train", help="Table 17 微调训练（run_finetune × 24 Spec）")
    tr.add_argument("--config", default="configs/train/raf_paper_reproduction_finetune.yaml")
    tr.add_argument("--dataset", help="按数据集过滤")
    tr.add_argument("--model", choices=["mini", "base"], help="按型号过滤")
    tr.add_argument("--kind", choices=["raf", "baseline"], help="按微调口径过滤")
    tr.add_argument("--smoke", action="store_true", help="烟测：max_steps=1, status=smoke")
    tr.add_argument("--force", action="store_true", help="同身份已存在时仍重训")
    tr.add_argument("--batch-size", type=int, default=64, help="数据制备查询批大小")
    tr.add_argument("--torch-dtype", default="bfloat16")
    tr.set_defaults(fn=stage_train)

    rp = sub.add_parser("report", help="结果汇总与论文数值对照")
    rp.set_defaults(fn=stage_report)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
