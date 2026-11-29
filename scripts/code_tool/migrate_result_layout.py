# scripts/code_tool/migrate_result_layout.py
"""
migrate_result_layout.py —— 平面结果文件 → 分级布局一次性迁移工具
======================================================================

【背景】2026-11-29 result 存储布局决断（用户拍板）：三级目录 + 全同
文件名 <root>/<数据集>/<模型>/<算法>/units.json，文件首元素为自描述
头；UnitConfig.result_path 语义变更 = 分级 result 根目录地址（不再
指向具体文件）。路径解算单一来源 = src/rag_tsfm/result/layout.py
（本工具与运行时共用，保证迁移后身份牌与运行时逐字段一致）。

【迁移内容】（逐记录，就地改写一个字段 + 重新落位）
  1. config.result_path 改写为根目录地址（--root，仓库根锚定绝对路径，
     与入口脚本的 _resolve 行为一致——身份牌值必须与运行时逐字相等，
     否则判重失配）；
  2. 按 layout 解算的三级路径重新落位：每叶子文件 = [文件头, *记录]
     （原子写 + 伴生锁 LOCK_EX，与 append_result 同惯例）；
  3. 源文件整体归档改名（zeroshot.json.pre-layout-v1-<UTC>）——避免
     残留在根目录被 glob 误读；审计报告落 <source>.layout-migration-
     report.json（逐叶子计数 + 改写计数）。

【前置条件】（硬性）迁移执行期间**不得有任何入口脚本在跑**：在跑进程
持有旧代码路径，迁移归档后其追加会另起新文件造成分裂；先跑完/杀掉
当前批次再执行本工具。

【幂等】叶子文件按源内容确定性重写（重复执行结果一致）；源文件缺失
→ 视为已迁移，空操作退出。

【用法】
  python scripts/code_tool/migrate_result_layout.py                       # dry-run
  python scripts/code_tool/migrate_result_layout.py --apply               # 落盘
  python scripts/code_tool/migrate_result_layout.py \
      --source results/paper_reproduction/zeroshot.json --root results --apply
"""

import argparse
import fcntl
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from rag_tsfm.result import layout                     # noqa: E402  路径解算单一来源
from rag_tsfm.result.store import _lock_path           # noqa: E402  伴生锁约定单一来源


def _resolve(path: str) -> Path:
    """相对路径锚定仓库根（与入口脚本 _resolve 行为一致）。"""
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def migrate(source: Path, root_str: str, apply: bool) -> None:
    print(f"===== 分级布局迁移: {source} → root={root_str} =====")
    print("  [前置] 确认无任何入口脚本在跑（在跑进程会向归档后的旧路径追加，造成分裂）")
    if not source.exists():
        print("  [跳过] 源文件不存在——视为已迁移，空操作")
        return

    with open(_lock_path(source), "w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_SH)
        try:
            with open(source, "r", encoding="utf-8") as f:
                records = json.load(f)
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)
    if not isinstance(records, list):
        raise SystemExit(f"[中止] {source} 顶层非列表——人工排查")

    # --- 逐记录：改写 result_path + 解算落位（fail-loud） ---
    by_leaf: dict = {}
    rewritten = already_ok = anomalies = 0
    for rec in records:
        cfg = rec.get("config")
        if not isinstance(cfg, dict):
            anomalies += 1
            continue
        data, chronos, retrieval = cfg.get("data") or {}, cfg.get("chronos") or {}, cfg.get("retrieval") or {}
        if not (data.get("dataset_name") and chronos.get("model_id") and retrieval.get("name")):
            anomalies += 1
            continue
        if cfg.get("result_path") == root_str:
            already_ok += 1
        else:
            cfg["result_path"] = root_str
            rewritten += 1
        rel = layout.rel_path(data["dataset_name"], chronos["model_id"],
                              retrieval["name"])
        by_leaf.setdefault(rel, []).append(rec)
    if anomalies:
        raise SystemExit(
            f"[中止] {anomalies} 条记录缺 config.data/chronos/retrieval——"
            "分级落位无依据，人工排查后再迁移")

    print(f"  记录 {len(records)} 条 → 叶子文件 {len(by_leaf)} 个"
          f"（result_path 改写 {rewritten}，已就位 {already_ok}）")
    for rel in sorted(by_leaf):
        print(f"    {rel}: {len(by_leaf[rel])} 条")

    if not apply:
        print("  [dry-run] 未写盘——加 --apply 执行迁移")
        return

    # --- 叶子文件写入（确定性重写：崩溃后重跑结果一致） ---
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for rel, recs in sorted(by_leaf.items()):
        leaf = Path(root_str) / rel
        leaf.parent.mkdir(parents=True, exist_ok=True)
        ds, model_d, algo = leaf.parts[-4], leaf.parts[-3], leaf.parts[-2]
        payload = [layout.header_for_dirs(ds, model_d, algo)] + recs
        tmp = leaf.with_suffix(".json.tmp-migrate")
        with open(_lock_path(leaf), "w") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX)
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2, ensure_ascii=False)
                os.replace(tmp, leaf)
            finally:
                fcntl.flock(lock_f, fcntl.LOCK_UN)
    print(f"  [apply] 叶子文件写入完成: {len(by_leaf)} 个（含自描述文件头）")

    # --- 源文件归档（改名留审计链；不再匹配任何读取 glob） ---
    archived = Path(str(source) + f".pre-layout-v1-{ts}")
    source.rename(archived)
    print(f"  [apply] 源文件已归档 → {archived}")

    report = {
        "tool": "migrate_result_layout",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": str(source), "archived_as": str(archived),
        "root": root_str, "layout": layout.LAYOUT_VERSION,
        "total_records": len(records),
        "result_path_rewritten": rewritten, "result_path_already_ok": already_ok,
        "leaves": {rel: len(recs) for rel, recs in sorted(by_leaf.items())},
    }
    report_path = Path(str(source) + ".layout-migration-report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"  [报告] 迁移审计报告 → {report_path}")


def main():
    ap = argparse.ArgumentParser(
        description="平面结果文件 → 分级布局一次性迁移（result_path 改写 + 三级落位 + 文件头；一次性工具）")
    ap.add_argument("--source", default="results/paper_reproduction/zeroshot.json",
                    help="旧平面结果文件（相对路径锚定仓库根）")
    ap.add_argument("--root", default="results",
                    help="分级 result 根目录（与入口脚本 --results-root 传同一值；"
                         "仓库根锚定绝对路径——身份牌值必须与运行时逐字一致）")
    ap.add_argument("--apply", action="store_true", help="实际落盘（缺省 = dry-run）")
    args = ap.parse_args()

    migrate(_resolve(args.source), str(_resolve(args.root)), args.apply)
    print("===== 迁移流程结束 =====")


if __name__ == "__main__":
    main()
