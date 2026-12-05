# scripts/experiment_scripts/run_chronos_finetune_infer_check.py
"""
run_chronos_finetune_infer_check.py —— 微调产物预测推理核验（正式口径）
========================================================================

【定位】训练轮与评估轮之间的独立验收闸：对 <checkpoints_root>/finetune/
  下**全部已落盘产物**逐个做真实预测推理核验。产物发现走磁盘
  meta.json（发现制——天然支持部分训练/中断续跑后的子集核验；不 import
  runner 的矩阵构建，runner 改矩阵不影响历史产物核验，scripts 独立纪律）。

【四道检查】
  ① 形状：predict 输出 == (1, num_samples, H)（逐 H 档）；
  ② 有限性：输出全 finite（NaN/Inf 即失败——数值炸裂不留活口）；
  ③ 权重激活：同一上下文下微调管线输出 ≠ 基底管线输出（registry 覆盖
     加载真实生效——"误加载基底"类回归在此拦截）；
  ④ 引用一致：rel / meta 内嵌 base / registry 串三者一致（评估侧照抄
     引用串即可用）。
  【边界】只验"权重活着、管线能用、格式正确"；marker 配对的预测质量
  评估属评估轮（五臂对照），不在此混入。

【复用纪律】加载走评估侧同一路径：load_pipeline(ChronosConfig(
  model_id="registry:...") , device, weights_root=...)——核验通过 = 评估
  侧照抄引用串必然可用。

【运行】
  python scripts/experiment_scripts/run_chronos_finetune_infer_check.py \
      [--checkpoints-root checkpoints] [--device cuda:0] \
      [--horizons 10,15,20] [--num-samples 20] [--context-len 120] \
      [--filter decoder_only] [--limit 3]
  或经训练运行器串联：run_chronos_finetune.py ... --infer-check
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for _p in (str(REPO_ROOT),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

logger = logging.getLogger("run_chronos_finetune_infer_check")

DEFAULT_HORIZONS = "10,15,20"
CHRONOS_MAX_PREDICTION_LENGTH = 512   # vendored 生成上限（仅做超限预警参考）


def _discover_products(checkpoints_root: str, filter_sub: str = "",
                       limit: int = 0) -> list:
    """磁盘发现制：finetune/<基底短名>/<leaf>/meta.json 全量枚举（按
    rel 字典序稳定排序；filter 子串过滤 rel；limit>0 截断——调参用）。

    meta.json 是落盘协议的一部分（checkpoint_store 落盘三件套）——其
    存在即产物完成的判定，无需 registry 层参与。"""
    root = Path(checkpoints_root)
    ft_root = root / "finetune"
    if not ft_root.is_dir():
        raise FileNotFoundError(
            f"未找到产物根目录 {ft_root}（训练轮未运行或 checkpoints-root "
            f"指错——先跑 run_chronos_finetune.py）")
    products = []
    for base_dir in sorted(ft_root.iterdir()):
        if not base_dir.is_dir():
            continue
        for leaf in sorted(base_dir.iterdir()):
            if not (leaf / "meta.json").is_file():
                continue
            rel = f"finetune/{base_dir.name}/{leaf.name}"
            if filter_sub and filter_sub not in rel:
                continue
            products.append(rel)
    if limit and limit > 0:
        products = products[:limit]
    if not products:
        raise FileNotFoundError(
            f"{ft_root} 下未发现任何产物（含 meta.json 的目录为零"
            f"{'——filter 过滤过严？' if filter_sub else ''}）")
    return products


def _make_context(context_len: int) -> np.ndarray:
    """确定性核验上下文（正弦 + 种子噪声——结构化输入，非训练数据；
    rng 固定 = 任何机器重跑逐位一致，differs 判定可复现）。"""
    rng = np.random.default_rng(20261204)
    t = np.linspace(0.0, 8.0 * np.pi, context_len)
    ctx = 0.5 * np.sin(t) + 0.02 * rng.standard_normal(context_len)
    return ctx.astype(np.float32)


def _to_numpy(out) -> np.ndarray:
    """predict 输出 → ndarray（torch 张量 .cpu().numpy()；其余原样——
    测试桩可注 numpy）。"""
    return out.cpu().numpy() if hasattr(out, "cpu") else np.asarray(out)


def verify_products(checkpoints_root: str, device: str,
                    horizons=(10, 15, 20), num_samples: int = 20,
                    context_len: int = 120, filter_sub: str = "",
                    limit: int = 0, report_path=None) -> list:
    """全产物推理核验主流程。返回逐产物结果列表（runner --infer-check
    串联复用同一入口）；任一产物四道检查任一失败 → 该产物 ok=False
    （fail-isolation：单产物异常不中断核验，汇总后退出码裁决）。"""
    import torch

    from rag_tsfm.config.unit_config import ChronosConfig
    from rag_tsfm.models.loader import load_pipeline
    from rag_tsfm.training.chronos_adapt.store import registry_model_id_from_parts
    from rag_tsfm.training.checkpoint_store import read_meta

    rels = _discover_products(checkpoints_root, filter_sub, limit)
    ctx = torch.as_tensor(_make_context(context_len)).unsqueeze(0)   # (1, T)
    base_cache: dict = {}
    outcomes = []

    logger.info(f"推理核验: {len(rels)} 个产物 | device={device} | "
                f"horizons={list(horizons)} | num_samples={num_samples} | "
                f"context_len={context_len}"
                + (f" | filter='{filter_sub}'" if filter_sub else ""))

    for i, rel in enumerate(rels):
        rec = {"rel": rel, "ok": False, "checks": {}}
        pipeline_ft = None                            # finally 释放安全性
        try:
            meta = read_meta(checkpoints_root, rel)
            cfg = meta["identity"]["config"]          # asdict 快照（只读字段）
            base_id = cfg["base_model_id"]
            reg_id = registry_model_id_from_parts(base_id, rel)
            rec.update({
                "scheme": cfg["marker_scheme_id"], "scope": cfg["tunable_scope"],
                "policy": cfg["reference_policy"], "seed": cfg["train_seed"],
                "registry_id": reg_id,
                "best_epoch": meta.get("selection", {}).get("best_epoch", "?"),
                "best_val_ce": meta.get("selection", {}).get("best_val_ce", "?"),
                "created_utc": meta.get("created_utc", "?"),
            })
            # ④ 引用一致：meta 内嵌 base 与磁盘路径解算串互证
            inner_base = meta["identity"]["config"]["base_model_id"]
            rec["checks"]["ref_consistent"] = bool(
                reg_id == f"registry:{inner_base}|{rel}")

            if base_id not in base_cache:             # 基底管线缓存（同基底只载一次）
                base_cache[base_id] = load_pipeline(
                    ChronosConfig(model_id=base_id), device)
            pipeline_ft = load_pipeline(
                ChronosConfig(model_id=reg_id), device,
                weights_root=str(checkpoints_root))

            differs_any = False
            for h in horizons:
                out_ft = _to_numpy(pipeline_ft.predict(
                    ctx, prediction_length=h, num_samples=num_samples))
                out_base = _to_numpy(base_cache[base_id].predict(
                    ctx, prediction_length=h, num_samples=num_samples))
                shape_ok = out_ft.shape == (1, num_samples, h)
                finite_ok = bool(np.isfinite(out_ft).all())
                # ③ 权重激活：中位数轨迹不一致即判定覆盖加载生效
                med_ft = np.median(out_ft, axis=1)
                med_base = np.median(out_base, axis=1)
                differs = not np.allclose(med_ft, med_base)
                differs_any = differs_any or differs
                rec["checks"][f"H{h}"] = {
                    "shape_ok": shape_ok, "finite_ok": finite_ok,
                    "differs": bool(differs),
                    "mae_vs_base": float(np.abs(med_ft - med_base).mean()),
                }
            rec["checks"]["weights_active"] = bool(differs_any)
            rec["ok"] = bool(rec["checks"]["ref_consistent"]
                             and all(v["shape_ok"] and v["finite_ok"] and v["differs"]
                                     for v in rec["checks"].values()
                                     if isinstance(v, dict) and "shape_ok" in v)
                             and differs_any)
            status = "✓" if rec["ok"] else "✗"
            logger.info(
                f"  [{i + 1}/{len(rels)}] {status} {rel} "
                f"(scheme={rec['scheme']}, scope={rec['scope']}, "
                f"best_epoch={rec['best_epoch']}, val_ce={rec['best_val_ce']})")
        except Exception as e:                        # fail-isolation：记录后继续
            rec["error"] = f"{type(e).__name__}: {e}"
            logger.error(f"  [{i + 1}/{len(rels)}] ✗ {rel} 核验异常: {rec['error']}")
        finally:
            outcomes.append(rec)
            # 逐产物释放微调管线引用（tiny 也架不住 21 份累积显存）
            pipeline_ft = None

    failed = [r for r in outcomes if not r["ok"]]
    logger.info(f"推理核验汇总: 通过 {len(outcomes) - len(failed)} / "
                f"{len(outcomes)} | 失败 {len(failed)}")
    if report_path is None:
        report_path = Path(checkpoints_root) / "finetune" / "_infer_check_report.json"
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": device, "horizons": list(horizons),
        "num_samples": num_samples, "context_len": context_len,
        "summary": {"total": len(outcomes), "passed": len(outcomes) - len(failed),
                    "failed": len(failed)},
        "products": outcomes,
    }
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"核验报告已写入: {report_path}")
    return outcomes


def main() -> None:
    ap = argparse.ArgumentParser(description="微调产物预测推理核验（正式口径）")
    ap.add_argument("--checkpoints-root", default="checkpoints")
    ap.add_argument("--device", default="cuda:0",
                    help="核验设备（单设备串行；核验量小，无需并行）")
    ap.add_argument("--horizons", default=DEFAULT_HORIZONS,
                    help="逗号分隔预测步长（对齐训练矩阵三格 H：10,15,20）")
    ap.add_argument("--num-samples", type=int, default=20)
    ap.add_argument("--context-len", type=int, default=120)
    ap.add_argument("--filter", default="",
                    help="rel 子串过滤（如 decoder_only / tail_zero1）")
    ap.add_argument("--limit", type=int, default=0,
                    help="只核验前 N 个产物（调参/抽查）")
    ap.add_argument("--report", default="",
                    help="报告 JSON 路径（缺省 <root>/finetune/_infer_check_report.json）")
    args = ap.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    horizons = tuple(int(h) for h in args.horizons.split(",") if h.strip())
    for h in horizons:
        if h < 1 or h > CHRONOS_MAX_PREDICTION_LENGTH:
            raise ValueError(f"非法预测步长 H={h}（应 1..{CHRONOS_MAX_PREDICTION_LENGTH}）")
    t0 = time.time()
    outcomes = verify_products(
        checkpoints_root=args.checkpoints_root, device=args.device,
        horizons=horizons, num_samples=args.num_samples,
        context_len=args.context_len, filter_sub=args.filter,
        limit=args.limit, report_path=args.report or None)
    failed = [r for r in outcomes if not r["ok"]]
    for r in failed:
        detail = r.get("error") or {k: v for k, v in r["checks"].items()
                                    if isinstance(v, dict) and ("shape_ok" in v)}
        logger.error(f"失败明细 {r['rel']}: {detail}")
    print(f"\n{'=' * 72}\n推理核验: {len(outcomes) - len(failed)}/{len(outcomes)} 通过"
          f"（耗时 {time.time() - t0:.0f}s）——通过者其 registry 引用串可直接"
          f"填入 UnitConfig.chronos.model_id 进入评估轮。")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
