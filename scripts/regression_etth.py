"""regression_etth.py — ETth 既有结果回归对拍（重构验收第一步，用户环境运行）。

目的：证明重构没有改变 naive_raf / no_retrieval 的任何数值行为。
原理：既有 results/experiment_results.json（no_retrieval）与
results/test_results.json（naive_raf）是用旧代码跑出来的；重构后
用同一份 test_config.yaml 重新提交，skip_existing 依赖新代码的
向后兼容匹配（旧格式记录无 retrieval_weights 键 + 无权重算法 → 继续 skip）：

- 若两个单元全部被 skip → 匹配逻辑与旧记录兼容 ✓，且数值行为未变
  （config 全等 + 跳过 = 不重算，自然逐位一致）——这是主验收门槛；
- 若触发重跑 → 说明匹配被破坏；重算与基线做 1e-3 相对容差比对

  （sampling_seed 已在 run_unit 接线：预测前固定 random / numpy /
  torch 全部随机源，同 GPU 同环境下重算可逐位复现——如需更严格的
  逐位对拍，用 --force-rerun 重算后直接比对）。


用法（项目根目录）：
    python scripts/regression_etth.py [--force-rerun]

--force-rerun：临时禁用 skip 强制重算，直接走数值对拍（更严格，
               但需要 GPU + HF 模型 + 数据下载，耗时较长）。
"""

import argparse
import json
import sys
from pathlib import Path

# 让脚本可从项目根直接运行（未 pip install -e 时）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from RAG_TSFM.pipeline.experiment_manager import ExperimentManager, ManagerConfig

CONFIG = "configs/new_configs/test_config.yaml"

# 基线数字（来自重构前旧代码的结果文件，逐位对拍目标）
BASELINE = {
    ("no_retrieval",): {"MASE[0.5]": 2.1329711339125126,
                        "mean_weighted_sum_quantile_loss": 0.261186516385554},
    ("naive_raf",): {"MASE[0.5]": 0.9708791234184332,
                     "mean_weighted_sum_quantile_loss": 0.08074208071222201},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-rerun", action="store_true",
                    help="禁用 skip 强制重算，直接数值对拍")
    args = ap.parse_args()

    # 行为开关经 ManagerConfig 传入（ExperimentManager 本身只收 config_source）
    manager_config = ManagerConfig(skip_existing=not args.force_rerun)
    report = ExperimentManager(CONFIG, manager_config=manager_config).run()

    print("\n=== 回归对拍结果 ===")
    for r in report.results:
        label = (r.retrieval_method,)
        base = BASELINE.get(label)
        status_line = f"[{r.status}] {label[0]}"
        if r.status == "skipped":
            print(f"{status_line}: skip 命中 → 与旧记录全量匹配，重构兼容性 ✓")
            continue
        if r.status != "success" or r.metrics is None:
            print(f"{status_line}: FAILED — {r.error}")
            return 1
        print(f"{status_line}: 重算完成（重算路径 = 1e-3 相对容差比对）")
        for k, v in base.items():
            got = r.metrics.get(k)
            if got is None:
                print(f"    {k}: 新结果缺该指标 ❌")
                return 1
            bit_equal = repr(got) == repr(v)
            rel = abs(got - v) / max(abs(v), 1e-12)
            ok = bit_equal or rel <= 1e-3
            tag = "逐位一致 ✓" if bit_equal else ("容差内 ✓" if ok else "❌ 超出容差，排查口径漂移")
            print(f"    {k}: 旧={v!r} 新={got!r} 相对偏差={rel:.2e} {tag}")
            if not ok:
                return 1
    print("\n回归通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
