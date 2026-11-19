"""run_window_encoder_eval.py — window_encoder 检索增强首次端到端评估驱动脚本。

标准用法（README 约定的 ExperimentManager 三行驱动，项目根目录运行）：

    HF_DATASETS_OFFLINE=1 python scripts/run_window_encoder_eval.py

对比对象：
    单元 0 = no_retrieval   → ./results/we_baseline.json
    单元 1 = window_encoder(run-1) → ./results/we_run1.json
两份 JSON 逐单元输出 ase / wql；wql 或 ase 更小者更优。
重跑安全：skip_existing=True，同 config 完全一致且结果已存在则跳过；
改了 YAML 任何字段（含权重维度）都会自动失效重跑。
"""

import json
import sys
from pathlib import Path

# 让脚本可从项目根直接运行（未 pip install -e 时）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from RAG_TSFM.pipeline.experiment_manager import ExperimentManager, ManagerConfig

CONFIG_PATH = "configs/new_configs/window_encoder_eval.yaml"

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
out = Path("results/window_encoder_eval_summary.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print(f"汇总已写入 {out}")
