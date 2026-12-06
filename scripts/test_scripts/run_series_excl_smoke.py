# scripts/test_scripts/run_series_excl_smoke.py
"""
run_series_excl_smoke.py —— series_excl 划分真机冒烟（TODO F P2 闸门；CPU）
============================================================================

【定位】在真实数据集上验证 P2 落地（data_loader 分派 + time_index 纯函数 +
HF 时间戳单位归一全链）：series / series_excl / series_excl_strict 三模式
同 seed 加载 → 断言：
  ① **test 池逐位相同**（三模式——泄漏判定可比性前提：series 臂 vs excl 臂
     必须共享同一测试集，TODO F 决断 1/8）；
  ② excl 系 train 总点数 < series（确有剔除），strict 剔除量 > loose；
  ③ 对齐库（全部序列等长）每列恰一个碎片，长度 = n−H（loose）/ n−C−H
     （strict）——切除几何与 iter_test_windows 同源的直接验证；
  ④ 残留重合自检由 load_data 内部 fail-loud 承担（保留区间命中覆盖集即
     raise），此处只报告 stats。
→ 打印切除量级报告（= P2 闸门"dry-run 量级"产物）。

【数据集】缺省 ETTh + monash_traffic（用户决断 2026-12-05：良好数据集 =
时间戳均匀 + 序列覆盖时段相同——两者为对齐长库；weather 变长不在其列）。
【运行】
  python scripts/test_scripts/run_series_excl_smoke.py
  python scripts/test_scripts/run_series_excl_smoke.py --datasets nn5 --c 50 --h 10
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")        # 离线直用本地缓存（先例：
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")   # run_chronos_finetune.py）

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from rag_tsfm.config import UnitConfig, DataConfig, ChronosConfig, RetrievalConfig, EvaluationConfig  # noqa: E402
from rag_tsfm.data.data_loader import (  # noqa: E402
    load_data, SPLIT_METHOD_SERIES, SPLIT_METHOD_SERIES_EXCL,
    SPLIT_METHOD_SERIES_EXCL_STRICT,
)

# 镜像 run_baseline_comparison.B1_DATASETS（scripts 独立纪律：内联复制）
DATASET_SPECS = {
    "ETTh":           {"hf_repo": "autogluon/chronos_datasets_extra", "freq": "H"},
    "monash_traffic": {"hf_repo": "autogluon/chronos_datasets", "freq": "H"},
    "nn5":            {"hf_repo": "autogluon/chronos_datasets", "freq": "D"},
    "monash_fred_md": {"hf_repo": "autogluon/chronos_datasets", "freq": "M"},
}


def _unit(ds_name, spec, method, c, h):
    return UnitConfig(
        data=DataConfig(
            dataset_name=ds_name, hf_repo=spec["hf_repo"],
            context_length=c, prediction_length=h, freq=spec["freq"],
            split_method=method, split_ratios=[0.7, 0.1, 0.2], split_seed=42),
        chronos=ChronosConfig(model_id="amazon/chronos-t5-tiny"),
        retrieval=RetrievalConfig(name="no_retrieval"),
        result_path="results_smoke",
        evaluation=EvaluationConfig(num_rolls=1, distance=None),
    )


def _same_pool(a, b):
    if len(a) != len(b):
        return False
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def main():
    parser = argparse.ArgumentParser(description="series_excl 划分真机冒烟")
    parser.add_argument("--datasets", default="ETTh,monash_traffic")
    parser.add_argument("--c", type=int, default=50)
    parser.add_argument("--h", type=int, default=10)
    args = parser.parse_args()

    failures = []
    print("\n==== series_excl 划分真机冒烟（TODO F P2 闸门）====")
    print(f"{'数据集':<16}{'模式':<20}{'train列/碎片':>14}{'train点':>10}"
          f"{'valid碎片':>10}{'test列':>7}{'单碎片长':>10}")
    for ds in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        spec = DATASET_SPECS.get(ds)
        if spec is None:
            failures.append(f"{ds}: 未内置规格（可选：{list(DATASET_SPECS)}）")
            continue
        pools = {}
        for method in (SPLIT_METHOD_SERIES, SPLIT_METHOD_SERIES_EXCL,
                       SPLIT_METHOD_SERIES_EXCL_STRICT):
            train, valid, test = load_data(_unit(ds, spec, method, args.c, args.h))
            pools[method] = (train, valid, test)
            frag_lens = sorted({len(f) for f in train})
            print(f"{ds:<16}{method:<20}"
                  f"{str(len(train)) + ('碎片' if method != SPLIT_METHOD_SERIES else '列'):>14}"
                  f"{sum(len(f) for f in train):>10}"
                  f"{len(valid):>10}{len(test):>7}"
                  f"{str(frag_lens[:3]) + ('…' if len(frag_lens) > 3 else ''):>10}")
        tr_s, va_s, te_s = pools[SPLIT_METHOD_SERIES]
        tr_l, va_l, te_l = pools[SPLIT_METHOD_SERIES_EXCL]
        tr_st, va_st, te_st = pools[SPLIT_METHOD_SERIES_EXCL_STRICT]
        # ① test 池逐位相同
        for name, te in (("loose", te_l), ("strict", te_st)):
            if not _same_pool(te_s, te):
                failures.append(f"{ds}: test 池与 series 不一致（{name}）")
        # ② 剔除量：loose < strict，且均 < series
        pts_s, pts_l, pts_st = (sum(len(f) for f in tr_s),
                                sum(len(f) for f in tr_l),
                                sum(len(f) for f in tr_st))
        if not (pts_l < pts_s and pts_st < pts_l):
            failures.append(f"{ds}: 剔除量级异常 series={pts_s} loose={pts_l} strict={pts_st}")
        # ③ 对齐库：等长 → 单碎片/列，长度 = n−H / n−C−H
        n = len(tr_s[0])
        if all(len(x) == n for x in tr_s):
            exp_l, exp_st = n - args.h, n - args.h - args.c
            if not (len(tr_l) == len(tr_s) and all(len(f) == exp_l for f in tr_l)):
                failures.append(f"{ds}: loose 碎片几何异常（期望每列 1 碎片长 {exp_l}）")
            if not (len(tr_st) == len(tr_s) and all(len(f) == exp_st for f in tr_st)):
                failures.append(f"{ds}: strict 碎片几何异常（期望每列 1 碎片长 {exp_st}）")
        else:
            print(f"    （{ds}: 变长库——跳过单碎片几何断言，仅报告）")

    if failures:
        print("\n❌ 冒烟失败：")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("\n✅ 冒烟通过：test 池三模式逐位同一 / 剔除量 loose<strict / "
          "碎片几何符合预期 / 残留重合自检通过（load_data 内部）")


if __name__ == "__main__":
    main()
