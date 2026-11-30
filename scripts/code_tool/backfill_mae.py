# scripts/code_tool/backfill_mae.py
"""
backfill_mae.py —— 旧记录 MAE 充分统计量的后计算补齐（不重跑）
======================================================================

【背景】2026-11-30 MAE 评估扩展（决断 2026-11-29，用户采纳）：充分统计量
追加 mae_num_sum / mae_n_valid 两字段，聚合层池化出 MAE。扩展之前落盘的
历史记录（主线 baseline/paper 矩阵等）没有这两字段——汇总层按"空缺容忍"
设计显示 nan（缺字段切片不参与分子分母，不作 0 贡献以免偏置）。本工具把
旧记录缺失的 MAE **从既有充分统计量精确后计算**出来并写回记录，不重跑。

【精确性条件（补算何时精确）】
  MAE = Σ切片 mae_num_sum / Σ切片 mae_n_valid。旧记录的逐切片充分统计量
  只有 mase_num = 有效位置的 mean|y − q̂₀.₅|。单元内每个测试切片的标签
  位置数恒为 H = prediction_length（num_rolls / distance 只改变切片的
  抽样密度，不改变单切片位置数），因此按切片分三种情况：
    1. 标签全有效（无 NaN/±inf）→ mae_n_valid = H
       → mae_num_sum = mase_num × H → **精确**；
    2. 标签全无效（mase_num = nan）→ 真实 MAE 中该切片 0/0 同时剔除
       → 补算按 0 贡献进出分子分母 → **仍精确**；
    3. 标签**部分**无效 → 真实 n_valid ∈ (0, H) 且不可由充分统计量恢复
       （预测与真值均未落盘，只有逐切片标量组）→ 补算值权重失真，**近似**。
  结论：数据集标签全有效时补算精确。已知存在标签缺失记录的数据集
  （2026-11-28 B1 masked 审计口径：nn5 / monash_covid_deaths /
  monash_weather）默认跳过（--include-approx 显式纳入，标记 exact=false）；
  本实验涉及数据集（ETTh / monash_tourism_monthly 等）标签全有效 → 精确。

【补算内容】（逐记录）
  1. record["metrics"]["MAE"] = Σ mae_num_sum / Σ mae_n_valid
     （对 nan mase_num 切片按 0 贡献进出两侧——与聚合层 masked 口径一致）；
  2. 逐切片补 mae_num_sum = mase_num × H、mae_n_valid = H（全无效切片
     补 0 / 0，保持切片级字段形状统一，供后续任何聚合变体复算）；
  3. record["mae_backfill"] = 补算溯源标记（方法/假设/精确性/时间戳），
     幂等依据：已有该标记或切片已含 mae 字段的记录跳过。

【适用面（2026-11-30 修复：结果树存在三代记录混存）】
  - 新代（2026-11-30 MAE 扩展后）：切片含 mae 字段 → 幂等跳过；
  - masked 代（2026-11-28 起）：切片含 mase_num/mase_den/wql_num/
    abs_y_sum → 本工具的补算对象（精确性条件见上）；
  - 旧代（2026-11-21 充分统计量波次前）：切片只存标量 MASE/wQL，
    **无充分统计量 → MAE 不可后计算** → 自动跳过并列名（需对该单元
    --force-rerun 重跑后由新口径自然产出 MAE）；
  - 记录缺评估块（metrics）→ 跳过（无完整性校验基准）。

【完整性校验（fail-loud，写回前逐记录）】
  用当前评估实现从 slice_results 复算 MASE/wQL，与记录级 metrics 逐项
  比对（nan 对 nan 视为相等；有限值按相对/绝对容差）——不一致说明记录
  与当前口径脱节（手工改动/口径漂移），整个文件中止补写并列名报告，
  绝不带病改写历史记录。

【安全纪律（镜像 migrate_result_layout.py 惯例）】
  - 默认 dry-run：只打印将发生的改动；--apply 才写；
  - 写回前整文件备份为 <文件名>.pre-mae-backfill（已存在则不覆盖——
    首次备份即原始态）；
  - 原子写：临时文件 + os.replace；写期持伴生锁 LOCK_EX（与
    append_result 同惯例，多进程并发安全）；
  - 单记录幂等：重复执行零改动。

【运行】
  python scripts/code_tool/backfill_mae.py [--results-root results]
      [--apply] [--include-approx] [--datasets ETTh,...]
依赖：numpy + pandas（完整性校验经 rag_tsfm.evaluation 单一口径复算，
不重复实现聚合——避免口径漂移）。
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))   # rag_tsfm 导入前注入仓库根（可编辑安装后为兜底）

from rag_tsfm.result import layout   # 纯 pathlib/json——叶子枚举与文件头判定的单一来源

# 已知存在标签缺失记录的数据集（B1 masked 审计口径）——部分无效位置不可由
# 充分统计量恢复，其补算值为近似；默认跳过，--include-approx 显式纳入。
PARTIAL_NAN_RISK_DATASETS = {"nn5", "monash_covid_deaths", "monash_weather"}
BACKUP_SUFFIX = ".pre-mae-backfill"
BACKFILL_MARKER = "mae_backfill"


def _is_finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _same_metric(a, b) -> bool:
    """指标相等判定：nan 对 nan 视为相等；有限值按相对+绝对容差。"""
    a_nan = (a is None) or (isinstance(a, float) and math.isnan(a))
    b_nan = (b is None) or (isinstance(b, float) and math.isnan(b))
    if a_nan or b_nan:
        return a_nan and b_nan
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)


def _integrity_check(record: dict) -> list:
    """写回前完整性校验：当前评估实现复算 MASE/wQL 与记录级值逐项比对。

    返回不一致项描述列表（空 = 通过）。复算统一走 rag_tsfm.evaluation
    聚合实现（单一口径来源，不本地重写聚合公式）。"""
    from rag_tsfm.evaluation import aggregate_unit_metrics

    slices = record.get("slice_results") or []
    if not slices:
        return ["slice_results 为空，无法复算校验"]
    recomputed, _ = aggregate_unit_metrics(slices)
    recorded = record.get("metrics") or {}
    problems = []
    for key in ("MASE", "wQL"):
        if not _same_metric(recomputed.get(key), recorded.get(key)):
            problems.append(
                f"{key}: 记录值={recorded.get(key)!r} vs 复算值={recomputed.get(key)!r}")
    return problems


def _backfill_record(record: dict, exact: bool) -> dict | None:
    """单记录补算：返回补算摘要；记录已含 MAE 字段/标记 → None（幂等跳过）。

    前提：调用方已通过完整性校验。逐切片 mae 字段按精确性条件的三个
    情形补齐（全有效 = mase_num×H / H；全无效 = 0 / 0；部分无效仅在
    --include-approx 下出现且标记 exact=False）。"""
    slices = record.get("slice_results") or []
    if not slices:
        return None
    if any("mae_num_sum" in t or "mae_n_valid" in t for t in slices):
        return None                                  # 已有字段（新口径记录）→ 幂等
    if BACKFILL_MARKER in record:
        return None                                  # 已补算过 → 幂等

    cfg = record.get("config", {}).get("data", {})
    h = int(cfg.get("prediction_length", -1))
    if h <= 0:
        return None                                  # 身份牌缺 H → 无法确定位置数

    num_sum, den_sum, n_all_invalid = 0.0, 0.0, 0
    for t in slices:
        mase_num = t.get("mase_num")
        if _is_finite(mase_num):
            t["mae_num_sum"] = float(mase_num) * h   # 全有效切片：Σ|y−q̂₀.₅|
            t["mae_n_valid"] = h
            num_sum += t["mae_num_sum"]
            den_sum += float(h)
        else:
            t["mae_num_sum"] = 0.0                   # 全无效切片：0/0 剔除
            t["mae_n_valid"] = 0
            n_all_invalid += 1
    mae = (num_sum / den_sum) if den_sum > 0 else float("nan")

    record.setdefault("metrics", {})["MAE"] = mae
    record[BACKFILL_MARKER] = {
        "method": "pooled_mase_num_reconstruction",
        "n_valid_assumption": "per-slice H (labels all-valid or all-invalid)",
        "exact": bool(exact),
        "H": h,
        "n_slices": len(slices),
        "n_all_invalid_slices": n_all_invalid,
        "applied_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return {"MAE": mae, "exact": exact, "n_slices": len(slices),
            "n_all_invalid": n_all_invalid}


def _atomic_write(path: Path, data: list) -> None:
    """原子写 + 伴生锁（镜像 store.append_result / migrate 惯例）。"""
    lock_path = path.with_suffix(path.suffix + ".lock")
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(lock_path, "w") as lock_f:
        import fcntl
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, path)
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)


def process_file(path: Path, apply: bool, include_approx: bool, ds_filter) -> dict:
    """单叶子文件处理：返回统计摘要（dry-run 与 apply 共用同一判定路径）。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        return {"file": path, "status": "skip", "reason": "非列表文件"}

    records = [r for r in data if isinstance(r, dict) and not layout.is_header(r)]
    pending, skipped_risk, aborted, skipped_legacy = [], [], [], []
    for i, rec in enumerate(records):
        ds = str(rec.get("dataset", ""))
        if ds_filter and not any(s in ds for s in ds_filter):
            continue
        exact = ds not in PARTIAL_NAN_RISK_DATASETS
        if not exact and not include_approx:
            skipped_risk.append((i, ds))
            continue
        # --- 记录分代（三代混存，见模块头"适用面"）--------------------------
        slices = rec.get("slice_results") or []
        already = any(("mae_num_sum" in t or "mae_n_valid" in t)
                      for t in slices if isinstance(t, dict))
        if already or BACKFILL_MARKER in rec:
            continue                          # 新代/已补算 → 幂等零改动
        if not slices:
            skipped_legacy.append((i, ds, "slice_results 为空（无充分统计量）"))
            continue
        if not all(isinstance(t, dict) and "mase_num" in t for t in slices):
            # 2026-11-21 充分统计量波次前的旧代记录：切片只存标量 MASE/wQL，
            # 无 mase_num——MAE 不可后计算，需重跑该单元由新口径产出
            skipped_legacy.append((i, ds, "充分统计量波次前旧代记录（切片缺 "
                                   "mase_num）——不可补算，需 --force-rerun 重跑该单元"))
            continue
        metrics = rec.get("metrics")
        if not isinstance(metrics, dict) or not ("MASE" in metrics or "wQL" in metrics):
            skipped_legacy.append((i, ds, "记录缺评估块（metrics），无完整性校验基准"))
            continue
        problems = _integrity_check(rec)
        if problems:
            aborted.append((i, ds, problems))
            continue
        summary = _backfill_record(rec, exact)
        if summary is not None:
            pending.append((i, ds, summary))

    stat = {"file": path, "status": "ok", "pending": pending,
            "skipped_risk": skipped_risk, "aborted": aborted,
            "skipped_legacy": skipped_legacy}
    if aborted:
        stat["status"] = "aborted"
        return stat                                  # 校验不过 → 整文件不写
    if not pending:
        stat["status"] = "noop"
        return stat                                  # 幂等：零改动

    if not apply:
        return stat                                  # dry-run：到此为止

    backup = path.with_suffix(path.suffix + BACKUP_SUFFIX)
    if not backup.exists():
        backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    _atomic_write(path, data)
    stat["backup"] = str(backup)
    return stat


def main() -> None:
    default_root = REPO_ROOT / "results"
    ap = argparse.ArgumentParser(
        description="旧记录 MAE 充分统计量精确后计算补齐（默认 dry-run，--apply 写回）")
    ap.add_argument("--results-root", default=str(default_root),
                    help="分级 result 根目录（相对路径锚定仓库根）")
    ap.add_argument("--apply", action="store_true",
                    help="执行写回（缺省 dry-run 只打印计划）")
    ap.add_argument("--include-approx", action="store_true",
                    help="纳入已知标签缺失风险数据集（nn5/covid/weather）——"
                         "补算值标记 exact=false（近似），默认跳过")
    ap.add_argument("--datasets", default="",
                    help="逗号分隔的数据集名子串过滤（空串 = 全部）")
    args = ap.parse_args()

    root = Path(args.results_root)
    if not root.is_absolute():
        root = REPO_ROOT / root
    ds_filter = [s.strip() for s in args.datasets.split(",") if s.strip()]
    files = sorted(root.glob("*/*/*/units.json"))
    if not files:
        print(f"无叶子文件: {root}")
        return
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"[{mode}] 扫描 {len(files)} 个叶子文件 (root={root}, "
          f"include_approx={args.include_approx}, datasets={ds_filter or '全部'})")

    totals = {"backfilled": 0, "noop": 0, "aborted_files": 0, "risk_skipped": 0,
              "legacy_skipped": 0}
    for fp in files:
        try:
            stat = process_file(fp, args.apply, args.include_approx, ds_filter)
        except (json.JSONDecodeError, OSError) as e:
            print(f"  × 读取失败跳过: {fp.name} ({e})")
            continue
        rel = fp.relative_to(root)
        for i, ds in stat["skipped_risk"]:        # 风险数据集跳过行（任何状态都报告）
            totals["risk_skipped"] += 1
            print(f"  - 跳过风险数据集记录#{i} ({ds}——部分标签缺失不可精确恢复，"
                  "需 --include-approx)")
        for i, ds, reason in stat.get("skipped_legacy", []):
            totals["legacy_skipped"] += 1
            print(f"  - 跳过旧代记录#{i} ({ds}): {reason}")
        if stat["status"] == "noop":
            totals["noop"] += 1
            continue
        if stat["status"] == "aborted":
            totals["aborted_files"] += 1
            print(f"  × 完整性校验不过，整文件中止: {rel}（若为 2026-11-28 masked "
                  f"口径切换前的记录——重跑该单元后可补算）")
            for i, ds, problems in stat["aborted"]:
                for p in problems:
                    print(f"      记录#{i} ({ds}): {p}")
            continue
        tag = "写回" if args.apply else "计划"
        for i, ds, s in stat["pending"]:
            totals["backfilled"] += 1
            exact_tag = "精确" if s["exact"] else "近似"
            mae = s["MAE"]
            mae_txt = f"{mae:.6f}" if _is_finite(mae) else "NaN"
            print(f"  {tag} 记录#{i} ({ds}): MAE={mae_txt} ({exact_tag}, "
                  f"{s['n_slices']} 切片, 全无效 {s['n_all_invalid']})")
        if args.apply and stat.get("backup"):
            print(f"  ✓ 已写回 {rel}（备份: {stat['backup']}）")

    print(f"\n汇总: 待补/已补 {totals['backfilled']} 条 | 无改动文件 {totals['noop']} | "
          f"中止文件 {totals['aborted_files']} | 风险数据集跳过 {totals['risk_skipped']} 条 | "
          f"旧代不可补算跳过 {totals['legacy_skipped']} 条")
    if not args.apply and totals["backfilled"]:
        print("（dry-run 预览——确认无误后加 --apply 执行写回）")


if __name__ == "__main__":
    main()
