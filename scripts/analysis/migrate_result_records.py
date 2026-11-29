# scripts/analysis/migrate_result_records.py
"""
migrate_result_records.py —— 结果文件一次性迁移（临时代码，TODO A.4）
====================================================================

【背景】V4 口径变更（2026-11-28）使既有结果文件出现两类代际差异：
  1. **身份牌变化**：RetrievalConfig 新增 time_filter 字段（TODO-F 质疑性
     实验预留开关）→ asdict 快照多键 → 旧记录 config 缺键。判重为 config
     全字典相等比较（result/store.filter_duplicates）→ 不迁移则全部旧
     记录判重失配，等价于全矩阵报废重跑；
  2. **指标代际**：V3 masked 评估语义（gluonts ev 真实行为镜像）下，旧
     记录分两类——(a) 聚合层偏差可由存储充分统计量**精确复算**（den=0
     常数历史切片导致的 inf，标量全有限，位置级信息无缺失）；(b) 切片
     标量本身含 NaN/±inf（NaN 毒化口径时代写入，位置级信息已丢失，
     不可救）→ 列入需重跑清单。

【迁移内容】（逐记录，只增不改——镜像项目 fail-loud 惯例）
  a. config.retrieval 缺 "time_filter" 键 → 补 null（如实补记：旧运行
     确实等价于不过滤）；已有值一律不动；
  b. 指标就地修复（仅当 切片标量全部有限 且 存储指标非有限）：
     MASE = mean(num/den ｜ den>0 且双侧有限)（den=0 常数历史切片剔除，
     np.ma 除零自动 mask 的等价）；WQL = mean_q[Σnum_q / Σabs_y_sum]
     （池化分母全零 → nan）。复算同步更新 summary["MASE"]（mean/std/n）；
  c. 需重跑清单：任一切片标量（mase_num/mase_den/wql_num[]/abs_y_sum）
     非有限 → 该记录 V3 不可救 → 写 <result>.rerun_list.csv 并分组打印
     （对应 --force-rerun 范围；tiny 行不在旧文件中，另行全跑——TODO A）。
     注：存储指标有限但切片标量含 NaN 在旧 WQL 的 nansum 语义下理论
     可达（NaN 切片被静默丢弃）——同样列入重跑清单（WQL 已陈旧）。

【安全】
  - 默认 --dry-run 只分析打印；--apply 才落盘；
  - 落盘前备份原文件 → <result>.bak-<UTC 时间戳>（shutil.copy2 原样）；
  - 伴生锁文件 <result>.lock 取 LOCK_EX（与 append_result /
    filter_duplicates 互斥，复用 store._lock_path 约定）；
  - 原子写：同目录临时文件 + os.replace；
  - JSON 损坏/格式异常 → 该文件**直接中止**（迁移不是判重，不做保守
    降级——宁可人工排查，不可带病写回）；
  - 幂等：重复执行第二遍 backfilled=0 / recomputed=0，重跑清单不变。

【用法】
  # 分析（不写任何文件）
  python scripts/analysis/migrate_result_records.py \
      --files results/paper_reproduction/zeroshot.json
  # 落盘（备份 + 迁移 + 清单/报告）
  python scripts/analysis/migrate_result_records.py \
      --files results/paper_reproduction/zeroshot.json --apply
"""

import argparse
import csv
import fcntl
import json
import math
import os
import shutil
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))   # rag_tsfm 包根（src 布局）；store 链纯标准库

from rag_tsfm.result.store import _lock_path  # noqa: E402  <result>.lock 约定单一来源

SCALAR_KEYS = ("mase_num", "mase_den", "abs_y_sum")


def _is_finite(x) -> bool:
    """标量有限性：int/float 且非 NaN/±inf（bool 显式排除在外——JSON 无 bool 标量字段）。"""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def slices_scalars_finite(slice_results) -> bool:
    """切片充分统计量是否全部有限（mase_num/mase_den/abs_y_sum + wql_num 逐分位）。"""
    for s in slice_results:
        if not isinstance(s, dict):
            return False
        for k in SCALAR_KEYS:
            if not _is_finite(s.get(k)):
                return False
        w = s.get("wql_num")
        if not isinstance(w, list) or not all(_is_finite(v) for v in w):
            return False
    return True


def recompute_metrics(slice_results):
    """V3 masked 语义复算（前提：切片标量全部有限——调用方保证）。

    MASE = mean(num/den ｜ den>0)（np.ma 除零自动 mask 的等价；
           无有效切片 → nan）；summary.MASE = {mean, std(总体), n}。
    WQL  = mean_q[ Σ切片 num_q / Σ切片 abs_y_sum ]（池化分母全零 → nan，
           与 aggregate_unit_metrics 的 masked 分母语义一致）。
    """
    ratios = [s["mase_num"] / s["mase_den"] for s in slice_results if s["mase_den"] > 0]
    mase = statistics.fmean(ratios) if ratios else float("nan")
    summary_mase = {
        "mean": mase,
        "std": statistics.pstdev(ratios) if len(ratios) > 1 else 0.0,
        "n": len(ratios),
    }
    n_q = len(slice_results[0]["wql_num"])
    num_sum = [0.0] * n_q
    den_sum = 0.0
    for s in slice_results:
        den_sum += s["abs_y_sum"]
        for i, v in enumerate(s["wql_num"]):
            num_sum[i] += v
    if den_sum > 0:
        wql = statistics.fmean(v / den_sum for v in num_sum)
    else:
        wql = float("nan")
    return {"MASE": mase, "wQL": wql}, summary_mase


def rerun_row(rec, reason: str) -> dict:
    """需重跑清单行（dataset/model/algo/C/H + 原因）。"""
    cfg = rec.get("config") or {}
    data = cfg.get("data") or {}
    chronos = cfg.get("chronos") or {}
    ev = cfg.get("evaluation") or {}
    return {
        "dataset": rec.get("dataset") or data.get("dataset_name"),
        "model_id": chronos.get("model_id"),
        "algo": rec.get("retrieval_method"),
        "C": data.get("context_length"),
        "H": data.get("prediction_length"),
        "reason": reason,
    }


def migrate_record(rec, counters):
    """逐记录迁移。返回 rerun 行或 None；计数器就地累加。只增不改。"""
    # --- a) 身份牌补键 ---
    cfg = rec.get("config")
    if not isinstance(cfg, dict):
        counters["skipped_no_config"] += 1
        return None
    retrieval = cfg.get("retrieval")
    if not isinstance(retrieval, dict):
        counters["skipped_no_retrieval"] += 1
        return None
    if "time_filter" in retrieval:
        counters["already_ok"] += 1
    else:
        retrieval["time_filter"] = None
        counters["backfilled"] += 1

    # --- b/c) 指标代际 ---
    metrics = rec.get("metrics")
    if not isinstance(metrics, dict):
        counters["metrics_ok"] += 1
        return None
    slices = rec.get("slice_results") or []
    mase_bad = not _is_finite(metrics.get("MASE"))
    wql_bad = not _is_finite(metrics.get("wQL"))
    if not (mase_bad or wql_bad):
        counters["metrics_ok"] += 1
        return None
    if not slices_scalars_finite(slices):
        # 位置级信息已丢失：V3 不可救（含"存储指标有限但标量含 NaN"的
        # nansum 陈旧形态——WQL 已被静默丢切片，同为陈旧口径）
        counters["rerun_needed"] += 1
        return rerun_row(rec, "切片充分统计量含非有限值（NaN 毒化口径，V3 不可救）")
    new_metrics, new_summary_mase = recompute_metrics(slices)
    metrics["MASE"] = new_metrics["MASE"]
    metrics["wQL"] = new_metrics["wQL"]
    summary = rec.get("summary")
    if isinstance(summary, dict) and isinstance(summary.get("MASE"), dict):
        summary["MASE"] = new_summary_mase
    counters["recomputed"] += 1
    return None


def _print_report(path, counters, rerun_rows):
    """打印迁移报告 + 重跑清单分组摘要。"""
    print(f"\n===== 迁移报告: {path} =====")
    for k in ("total", "backfilled", "already_ok", "skipped_no_config",
              "skipped_no_retrieval", "metrics_ok", "recomputed",
              "rerun_needed"):
        print(f"  {k:<22} {counters.get(k, 0)}")
    if rerun_rows:
        print(f"  —— 需重跑清单（{len(rerun_rows)} 条，V3 不可救）——")
        groups = {}
        for r in rerun_rows:
            groups.setdefault((r["dataset"], r["model_id"], r["algo"]), 0)
            groups[(r["dataset"], r["model_id"], r["algo"])] += 1
        for (ds, model, algo), n in sorted(groups.items(), key=lambda kv: str(kv[0])):
            print(f"    {ds} | {model} | {algo}: {n} 单元")
        print("  （tiny 行不在旧文件中，另行全跑；重跑经 --force-rerun，见 TODO A）")
    else:
        print("  —— 需重跑清单为空（无不可救记录）——")


def migrate_file(path: Path, apply: bool) -> bool:
    """迁移单文件。返回是否有变更（apply 时实际写回）。fail-loud 中止语义。"""
    print(f"\n===== 处理文件: {path} =====")
    if not path.exists():
        print(f"  [中止] 文件不存在")
        return False
    # 读取（LOCK_SH，与 append_result 互斥；迁移分析期不阻塞读侧判重）
    with open(_lock_path(path), "w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_SH)
        try:
            with open(path, "r", encoding="utf-8") as f:
                records = json.load(f)
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)
    if not isinstance(records, list):
        raise SystemExit(f"[中止] {path} 顶层非列表——人工排查后再迁移")

    counters = {"total": len(records), "backfilled": 0, "already_ok": 0,
                "skipped_no_config": 0, "skipped_no_retrieval": 0,
                "metrics_ok": 0, "recomputed": 0, "rerun_needed": 0}
    rerun_rows = []
    for rec in records:
        row = migrate_record(rec, counters)
        if row is not None:
            rerun_rows.append(row)
    _print_report(path, counters, rerun_rows)

    changed = counters["backfilled"] > 0 or counters["recomputed"] > 0
    if not apply:
        if changed:
            print("  [dry-run] 存在待写变更——加 --apply 落盘")
        else:
            print("  [dry-run] 无变更")
        return changed

    if not changed:
        print("  [apply] 无变更，不写盘（重跑清单仍照常产出）")
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = path.with_suffix(path.suffix + f".bak-{ts}")
        shutil.copy2(path, backup)
        print(f"  [apply] 已备份原文件 → {backup}")
        tmp = path.with_suffix(path.suffix + ".tmp-migrate")
        with open(_lock_path(path), "w") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX)
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(records, f, indent=2, ensure_ascii=False)
                os.replace(tmp, path)          # 原子替换（同目录同盘）
            finally:
                fcntl.flock(lock_f, fcntl.LOCK_UN)
        print(f"  [apply] 迁移写回完成（原子替换）: {path}")

    # 重跑清单 + 迁移报告（无论是否写盘均产出，供 TODO A 决策）
    if rerun_rows:
        csv_path = path.with_suffix(path.suffix + ".rerun_list.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rerun_rows[0].keys()))
            w.writeheader()
            w.writerows(rerun_rows)
        print(f"  [清单] 需重跑清单 → {csv_path}")
    report = {"file": str(path), "applied": apply,
              "timestamp": datetime.now(timezone.utc).isoformat(),
              "counters": counters, "rerun_rows": rerun_rows}
    report_path = path.with_suffix(path.suffix + ".migration_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"  [报告] 迁移审计报告 → {report_path}")
    return changed


def main():
    parser = argparse.ArgumentParser(
        description="结果文件一次性迁移（time_filter 补键 + V3 可救指标复算 + 需重跑清单；临时代码，TODO A.4）")
    parser.add_argument("--files", nargs="+", required=True,
                        help="结果 JSON 文件列表（默认含 results/paper_reproduction/zeroshot.json）")
    parser.add_argument("--apply", action="store_true",
                        help="实际落盘（缺省 = dry-run 只分析）")
    args = parser.parse_args()

    for f in args.files:
        migrate_file(Path(f), args.apply)
    print("\n===== 迁移流程结束（幂等：可重复执行核对 backfilled=0）=====")


if __name__ == "__main__":
    main()
