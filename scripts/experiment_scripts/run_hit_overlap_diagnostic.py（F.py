# scripts/experiment_scripts/run_hit_overlap_diagnostic.py
"""
run_hit_overlap_diagnostic.py —— F.1 命中重合诊断（TODO F；检索-only 重放）
============================================================================

【定位（TODO F "F.1 命中重合诊断"）】泄漏存在的**机制证据**——不跑 Chronos
预测与评估，零评估成本：
  --mode library（缺省，纯 CPU / numpy 精确）：**库侧污染率**——每个库窗口
    [s, s+Cr+Hr) 的 future 段 [s+Cr, s+Cr+Hr) 与"测试查询窗 future 段并集"
    （绝对时间戳成员，与划分实现同源 covered_stamps）有重合即"污染"；
    按 mode 统计污染窗口占比。series 下 >0 = 库里存在携带测试期平行真值
    的候选（存在性证据）；series_excl* 必须恒 0（构造自检，非 0 fail-loud）。
  --mode hits（需 --devices）：**实际命中重合率**——naive_raf 检索重放
    （factory 管线 + Chronos 编码器嵌入；口径与 P3 入口逐字一致：Cr/Hr=C/H、
    top_k=1、step_size=1、num_rolls=1）→ 每个测试查询 top-1 命中的 future
    段与该查询 future 段的时间戳重合率：均值 / >0 占比 / 分位数。
    excl 系恒 0 自检。traffic 库 ~10M 窗口，hits 模式建议 --cells 选格子集。

【口径对齐】划分复放 = time_index.series_split_indices / split_by_series_excl
（provenance 把碎片映射回原始时间戳）——与 load_data 同一纯函数，非镜像。

【产物】picture/split_mode/hit_overlap_report.json + 控制台表。
【运行】
  python scripts/experiment_scripts/run_hit_overlap_diagnostic.py                 # library
  python scripts/experiment_scripts/run_hit_overlap_diagnostic.py --mode hits \
      --cells 50x10 --devices cuda:0
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_hit_overlap_diagnostic")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from rag_tsfm.config import (  # noqa: E402
    DataConfig, ChronosConfig, RetrievalConfig,
)
from rag_tsfm.data.data_loader import load_sequences_with_time  # noqa: E402
from rag_tsfm.data.time_index import (  # noqa: E402
    covered_stamps, series_split_indices, split_by_series_excl,
)
from rag_tsfm.models.loader import load_pipeline  # noqa: E402
from rag_tsfm.retrieval.factory import build_retrieval_pipeline  # noqa: E402
from rag_tsfm.retrieval.algorithm.naive_raf import NaiveRafConfig  # noqa: E402
from rag_tsfm.retrieval.windows import iter_test_windows  # noqa: E402

# 矩阵常量（内联复制 P3 入口——scripts 独立纪律）
EXPERIMENT_DATASETS = {
    "ETTh": {"hf_repo": "autogluon/chronos_datasets_extra", "freq": "H",
             "c_grid": [50, 75, 100, 150], "h_grid": [10, 15, 20]},
    "monash_traffic": {"hf_repo": "autogluon/chronos_datasets", "freq": "H",
                       "c_grid": [50, 75, 100, 150], "h_grid": [10, 15, 20]},
}
SPLIT_METHODS = ("series", "series_excl", "series_excl_strict")
SPLIT_RATIOS = [0.7, 0.1, 0.2]
SPLIT_SEED = 42
MODEL = "amazon/chronos-t5-tiny"
RETRIEVAL_TOP_K = 1
RETRIEVAL_STEP_SIZE = 1
LIB_BUILD_BATCH_SIZE = 256
REPORT_PATH = REPO_ROOT / "picture" / "split_mode" / "hit_overlap_report.json"


def _parse_cells(text: str):
    text = (text or "").strip()
    if not text or text.lower() == "all":
        return None
    return {(int(c), int(h)) for c, h in
            (tok.strip().lower().split("x") for tok in text.split(","))}


def _items_for_mode(seqs, asi8s, mode, c, h):
    """按 mode 复放划分 → (train_items, test_seqs, test_asi8)。
    train_items = [(frag_asi8, frag_seq)]——碎片携带自身时间戳（命中引用
    → 绝对时间的映射依据）。"""
    if mode == "series":
        tr, _, te = series_split_indices(len(seqs), SPLIT_RATIOS, SPLIT_SEED)
        return ([(asi8s[i], seqs[i]) for i in tr],
                [seqs[i] for i in te], [asi8s[i] for i in te])
    anchor = "strict" if mode == "series_excl_strict" else "loose"
    frags, _, test_seqs, st = split_by_series_excl(
        seqs, asi8s, SPLIT_RATIOS, SPLIT_SEED, anchor, c, h, 1, None)
    items = [(asi8s[i][a:b], frag)
             for (i, a, b), frag in zip(st["train_provenance"], frags)]
    return items, test_seqs, [asi8s[i] for i in st["test_idx"]]


def library_contamination(items, test_asi8, c, h):
    """库侧污染：窗口 s 的 future 段 [s+c, s+c+h) 含任一测试覆盖时间戳。
    向量化：成员掩码前缀和 → 区间命中数 O(序列长)。返回 (污染窗口数, 总窗口数)。"""
    parts = [covered_stamps(a, c, h, 1, "loose") for a in test_asi8 if len(a) >= c + h]
    covered = np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int64)
    total = contaminated = 0
    for frag_asi8, _ in items:
        L = len(frag_asi8)
        nwin = L - c - h + 1
        if nwin <= 0:
            continue
        m = np.isin(frag_asi8, covered).astype(np.int64)
        cs = np.concatenate([[0], np.cumsum(m)])
        hits = cs[c + h: c + h + nwin] - cs[c: c + nwin]
        contaminated += int((hits > 0).sum())
        total += nwin
    return contaminated, total


def hit_overlap(items, test_seqs, test_asi8, c, h, device):
    """实际命中重合：naive_raf 检索重放 → 每查询 top-1 命中 future 段与
    查询 future 段的时间戳重合率列表。"""
    pipeline = load_pipeline(ChronosConfig(model_id=MODEL), device)
    rp = build_retrieval_pipeline(
        RetrievalConfig(name="naive_raf", top_k=RETRIEVAL_TOP_K,
                        context_length=c, prediction_length=h),
        NaiveRafConfig(step_size=RETRIEVAL_STEP_SIZE), pipeline, c, h,
        LIB_BUILD_BATCH_SIZE)
    rp.prepare([seq for _, seq in items])
    hits = rp.resolve_hits(test_seqs, 0, 1, None)
    overlaps = []
    for (sidx, roll, _q, _gt, _ins), hit_list in zip(
            iter_test_windows(test_seqs, c, h, 1, None), hits):
        n = len(test_seqs[sidx])
        end = n - roll * h
        q_future = test_asi8[sidx][end - h: end]
        if not hit_list:
            overlaps.append(0.0)
            continue
        si, start = hit_list[0]
        hit_future = items[si][0][start + c: start + c + h]
        overlaps.append(float(len(np.intersect1d(hit_future, q_future))) / h)
    return overlaps


def main() -> None:
    ap = argparse.ArgumentParser(description="F.1 命中重合诊断（TODO F）")
    ap.add_argument("--mode", choices=["library", "hits"], default="library")
    ap.add_argument("--datasets", default="ETTh,monash_traffic")
    ap.add_argument("--cells", default="all",
                    help="'50x10,75x15' 或 all（hits 模式建议子集）")
    ap.add_argument("--devices", default="cuda:0")
    args = ap.parse_args()
    datasets = [s.strip() for s in args.datasets.split(",") if s.strip()]
    cells = _parse_cells(args.cells)

    report = {"mode": args.mode, "datasets": {}}
    for ds in datasets:
        spec = EXPERIMENT_DATASETS[ds]
        data_config = DataConfig(
            dataset_name=ds, hf_repo=spec["hf_repo"], context_length=0,
            prediction_length=0, freq=spec["freq"], split_method="series",
            split_ratios=SPLIT_RATIOS, split_seed=SPLIT_SEED)
        seqs, asi8s = load_sequences_with_time(data_config)
        logger.info(f"{ds}: {len(seqs)} 条序列加载完成（含时间层）")
        ds_rep = report["datasets"].setdefault(ds, {})
        for c in spec["c_grid"]:
            for h in spec["h_grid"]:
                if cells and (c, h) not in cells:
                    continue
                for mode in SPLIT_METHODS:
                    items, test_seqs, test_asi8 = _items_for_mode(seqs, asi8s, mode, c, h)
                    if args.mode == "library":
                        cont, total = library_contamination(items, test_asi8, c, h)
                        rate = cont / total if total else float("nan")
                        rec = {"contaminated_windows": cont, "total_windows": total,
                               "contamination_rate": rate}
                        print(f"{ds:<14} C={c:<4}H={h:<3}{mode:<20}"
                              f"污染窗口 {cont:>9} / {total:>9} = {rate:8.4%}")
                        if mode != "series" and cont != 0:
                            raise SystemExit(f"构造自检失败：{mode} 下库仍有 {cont} "
                                             f"个污染窗口（应为 0）")
                    else:
                        ov = hit_overlap(items, test_seqs, test_asi8, c, h, args.devices)
                        arr = np.asarray(ov)
                        rec = {"n_queries": int(arr.size),
                               "mean_overlap": float(arr.mean()) if arr.size else None,
                               "frac_queries_overlap_gt0": float((arr > 0).mean()) if arr.size else None,
                               "quantiles_50_90_max": ([float(np.quantile(arr, .5)),
                                                        float(np.quantile(arr, .9)),
                                                        float(arr.max())] if arr.size else None)}
                        print(f"{ds:<14} C={c:<4}H={h:<3}{mode:<20}"
                              f"均值重合 {rec['mean_overlap']:.4f} | >0 占比 "
                              f"{rec['frac_queries_overlap_gt0']:.2%} | "
                              f"p50/p90/max {rec['quantiles_50_90_max']}")
                        if mode != "series" and np.any(arr > 0):
                            raise SystemExit(f"构造自检失败：{mode} 下仍有命中重合 "
                                             f"（应为 0）")
                    ds_rep[f"C{c}H{h}_{mode}"] = rec
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n报告已写入: {REPORT_PATH}")


if __name__ == "__main__":
    main()
