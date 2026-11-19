"""run_retrieval_metrics_eval.py — ETTh 检索质量指标评估驱动脚本（T1+T5）。

标准用法（README 约定的 ExperimentManager 三行驱动，项目根目录运行）：

    HF_DATASETS_OFFLINE=1 python scripts/run_retrieval_metrics_eval.py

三个单元（configs/new_configs/etth_retrieval_metrics.yaml）：
    单元 0 = random_retrieval  → ./results/random_etth.json       （T1 随机基线）
    单元 1 = naive_raf         → ./results/naive_etth.json        （Fixed Retrieval）
    单元 2 = window_encoder(run-1) → ./results/we_run1_metrics.json（Learned, SimCSE）
每个单元输出预测指标（ase / wql）+ 检索质量指标（retrieval_recall@1/@5、
retrieval_future_mse_top1 / oracle、recall_floor）。

解读要点（研究思路 §6）：
    - 两层指标分开读：检索准（recall 高 / mse_top1 低）≠ 预测好（MASE 低），
      背离本身即分析素材（研究问题 1 vs 2）；
    - random 的 recall@k 应 ≈ recall_floor@k = k/N_cand——
      偏离明显 = 指标实现有问题（免费 sanity check）；
    - run-2（future_mse 目标）训练后再把 checkpoint 指到 run-2 复跑单元 2，
      即得 SimCSE vs future-label 的对照（研究问题 3）。

重跑安全：skip_existing=True，同 config 完全一致且结果已存在则跳过；
改了 YAML 任何字段（含 retrieval_metrics 开关）都会自动失效重跑。
"""

import json
import sys
from pathlib import Path

# 让脚本可从项目根直接运行（未 pip install -e 时）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from RAG_TSFM.pipeline.experiment_manager import ExperimentManager, ManagerConfig

CONFIG_PATH = "configs/new_configs/etth_retrieval_metrics.yaml"

report = ExperimentManager(
    CONFIG_PATH, manager_config=ManagerConfig(skip_existing=True)
).run()

for r in report.results:
    print(r.config_index, r.dataset_name, r.retrieval_method, r.status, r.metrics)

# 结果同时落一份汇总，便于直接贴回对话
summary = [
    {
        "config_index": r.config_index,
        "dataset": r.dataset_name,
        "retrieval": r.retrieval_method,
        "status": r.status,
        "metrics": r.metrics,
    }
    for r in report.results
]
out = Path("results/etth_retrieval_metrics_summary.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print(f"汇总已写入 {out}")
