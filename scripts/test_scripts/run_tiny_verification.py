# scripts/test_scripts/run_tiny_verification.py
"""
run_tiny_verification.py —— m 行模型身份决定性验证（chronos-t5-tiny）
====================================================================

【背景】2026-11-28 B1 审计：论文 Table 1 的 m 行在 ETTh1/FRED-MD 系统性
  偏优于复现（复现更好 -9%~-78%），b 行匹配 ±5%。原仓库 README 微调节
  明示 "Chronos Mini" → --model-id amazon/chronos-t5-tiny（8M），而复现
  m 行用的是 amazon/chronos-t5-mini（20M）。若论文 m 行实为 tiny，模型
  身份即可完整解释该模式（容量敏感数据集大偏、饱和数据集小偏）。

【判定设计】默认两格（均为 m-Base——无检索，隔离模型身份单一变量）：
  1. FRED-MD m-Base C=150（主判据）：论文 0.070 / 我们 mini 0.0512；
     FRED-MD 无 NaN、22 切片，最干净；
  2. ETTh m-Base C=75（旁证）：论文 0.142 / 我们 mini 0.1286（4 切片，
     噪声大，仅作方向参照）。
  判据：|tiny − paper| < |mini − paper| 的指标格占比——全部支持 → m=tiny
  实锤（届时全部 m 行换 tiny 重跑）；全部不支持 → 排除该假设（转查其它
  系统差）；部分支持 → 证据混合，加跑旁证格再定。

【实现】复用 build_paper_units 矩阵机制（口径零漂移：70/10/20 划分
  seed=42、num_rolls=1、distance=20、bf16、采样参数全同），仅改写
  chronos.model_id=amazon/chronos-t5-tiny；结果写独立文件
  results/paper_reproduction/tiny_verification.json——不混入主线核验
  （collect_units 的 _model_key 对 "tiny" 返回 None，即便混入也会被
  论文口径过滤，双保险）。

【注意】chronos-t5-tiny 首次加载需在线下载；HF_HUB_OFFLINE=1 环境先
  `huggingface-cli download amazon/chronos-t5-tiny` 或临时放开 offline。
  本脚本不含检索单元（Base 只有预测），FRED-MD 库不构建，分钟级完成。

【用法】
  python scripts/test_scripts/run_tiny_verification.py --device cuda:5
  python scripts/test_scripts/run_tiny_verification.py --devices cuda:1,cuda:3
  python scripts/test_scripts/run_tiny_verification.py --verify-only
  # 自定义格：--cells "monash_fred_md:150,ETTh:75"
"""

import argparse
import json
import logging
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_baseline_comparison import (  # noqa: E402
    build_paper_units, _resolve, B1_H_GRID,
    NO_RETRIEVAL_NAME, ExperimentManager, SystemConfig,
)
from run_paper_repro import (  # noqa: E402
    PAPER_TABLE1, PAPER_COLUMN, METRICS, collect_units, aggregate_cell,
)

logger = logging.getLogger("run_tiny_verification")

TINY_MODEL_ID = "amazon/chronos-t5-tiny"
MAIN_RESULT_FILE = "results/paper_reproduction/zeroshot.json"
TINY_RESULT_FILE = "results/paper_reproduction/tiny_verification.json"
DEFAULT_CELLS = [("monash_fred_md", 150), ("ETTh", 75)]   # (数据集, C)；m-Base


def build_tiny_units(result_path: str, cells):
    """m-Base 矩阵单元 → 改写 model_id=tiny（其余口径零漂移）。

    仅取 no_retrieval（Base）单元：验证目标是模型身份，检索变量必须
    排除；结果文件指向独立 tiny 验证文件（不污染主线核验）。
    """
    datasets = sorted({ds for ds, _ in cells})
    cell_set = set(cells)
    units = build_paper_units(result_path, "b1", datasets, ["mini"], 0,
                              num_rolls=1, distance=20)
    selected = []
    for u in units:
        if u.retrieval.name != NO_RETRIEVAL_NAME:
            continue                     # 只验 Base：无检索，隔离模型身份单变量
        if (u.data.dataset_name, u.data.context_length) not in cell_set:
            continue
        u.chronos.model_id = TINY_MODEL_ID
        u.result_path = str(_resolve(u.result_path))
        selected.append(u)
    if not selected:
        raise ValueError(f"格 {cells} 未产出任何 m-Base 单元（检查数据集名/C 值）")
    return selected


def aggregate_tiny(records, cells):
    """tiny 记录 → {(ds, C): {metric: H均值}}（tiny 不入论文行键，自聚合）。"""
    by_cell_h = {}
    for rec in records:
        cfg = rec.get("config", {})
        if not cfg.get("chronos", {}).get("model_id", "").endswith("t5-tiny"):
            continue
        if rec.get("retrieval_method") != NO_RETRIEVAL_NAME:
            continue
        data = cfg.get("data", {})
        key = (data.get("dataset_name"), data.get("context_length"),
               data.get("prediction_length"))
        by_cell_h[key] = rec.get("metrics", {})
    out = {}
    for ds, c in cells:
        vals = [by_cell_h.get((ds, c, h)) for h in B1_H_GRID]
        if any(v is None for v in vals):
            out[(ds, c)] = None
        else:
            out[(ds, c)] = {m: sum(v[m] for v in vals) / len(vals)
                            for m in METRICS}
    return out


def report(cells, tiny_path: Path, main_path: Path) -> None:
    """三方并排（paper / ours-mini / ours-tiny）+ 逐格判定。"""
    with open(tiny_path, "r", encoding="utf-8") as f:
        tiny_records = json.load(f)
    tiny = aggregate_tiny(tiny_records, cells)
    with open(main_path, "r", encoding="utf-8") as f:
        main_records = json.load(f)
    main_units, _ = collect_units(main_records)

    votes = []
    for ds, c in cells:
        paper = PAPER_TABLE1.get(("m-Base", c), {}).get(ds)
        if paper is None:
            print(f"\n[{PAPER_COLUMN.get(ds, ds)}] m-Base C={c}: 论文无此格，跳过")
            continue
        mini_cell, _ = aggregate_cell(main_units, ds, "m", "Base", c, B1_H_GRID)
        tiny_cell = tiny.get((ds, c))
        print(f"\n[{PAPER_COLUMN.get(ds, ds)}] m-Base C={c}  (H{B1_H_GRID} 均值)")
        print(f"  {'指标':>6} | {'paper':>8} | {'ours-mini':>10} | {'dev%':>8} | "
              f"{'ours-tiny':>10} | {'dev%':>8}")
        for m in METRICS:
            p = paper[0] if m == "wQL" else paper[1]
            row = f"  {m:>6} | {p:8.4f} |"
            dev_mini = None
            if mini_cell is not None:
                dev_mini = (mini_cell[m] - p) / p * 100
                row += f" {mini_cell[m]:10.4f} | {dev_mini:+8.1f} |"
            else:
                row += f" {'缺失':>10} | {'—':>8} |"
            if tiny_cell is not None:
                dev_tiny = (tiny_cell[m] - p) / p * 100
                row += f" {tiny_cell[m]:10.4f} | {dev_tiny:+8.1f} |"
                if dev_mini is not None:
                    votes.append((abs(dev_tiny) < abs(dev_mini), ds, c, m))
            else:
                row += f" {'缺失':>10} | {'—':>8} |"
            print(row)

    print("\n===== 判定（|tiny−paper| < |mini−paper| 的指标格计一票） =====")
    if not votes:
        print("无可用票（tiny 结果缺失或主线 mini 记录缺失）——先跑实验再 --verify-only")
        return
    for ok, ds, c, m in votes:
        print(f"  [{'支持' if ok else '不支持'}] {PAPER_COLUMN.get(ds, ds)} "
              f"m-Base C={c} {m}")
    hit = sum(ok for ok, *_ in votes)
    if hit == len(votes):
        print(f"→ 全部支持（{hit}/{len(votes)}）：论文 m 行实为 chronos-t5-tiny（8M）。"
              f"全部 m 行换 tiny 重跑（144 单元）。")
    elif hit == 0:
        print(f"→ 全部不支持（0/{len(votes)}）：排除 tiny 假设，转查其它系统差。")
    else:
        print(f"→ 部分支持（{hit}/{len(votes)}）：证据混合——ETTh 仅 4 切片噪声大，"
              f"建议以 FRED-MD（无 NaN、22 切片）为准，必要时加跑旁证格。")


def main():
    parser = argparse.ArgumentParser(
        description="m 行模型身份决定性验证（chronos-t5-tiny vs mini）")
    parser.add_argument("--cells",
                        default=",".join(f"{ds}:{c}" for ds, c in DEFAULT_CELLS),
                        help="验证格列表，格式 数据集:C（逗号分隔；默认 "
                             "FRED-MD:150 + ETTh:75，均为 m-Base）")
    parser.add_argument("--main-result", default=MAIN_RESULT_FILE,
                        help="主线结果文件（取 ours-mini 对照值）")
    parser.add_argument("--tiny-result", default=TINY_RESULT_FILE,
                        help="tiny 验证结果文件（独立于主线）")
    parser.add_argument("--device", default="cuda",
                        help="单设备兼容参数（--devices 留空时生效）")
    parser.add_argument("--devices", default="",
                        help="多设备列表（逗号分隔；每设备一个 worker）")
    parser.add_argument("--lib-build-batch-size", type=int, default=256)
    parser.add_argument("--force-rerun", action="store_true",
                        help="关闭判重强制重跑")
    parser.add_argument("--verify-only", action="store_true",
                        help="跳过实验执行，仅聚合判定")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    cells = []
    for item in args.cells.split(","):
        ds, c = item.split(":")
        cells.append((ds.strip(), int(c.strip())))

    tiny_path = _resolve(args.tiny_result)
    main_path = _resolve(args.main_result)

    if not args.verify_only:
        units = build_tiny_units(str(tiny_path), cells)
        logger.info(f"tiny 验证单元: {len(units)} 个 "
                    f"(模型={TINY_MODEL_ID}, 格={cells}, 全部 no_retrieval)")
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
        if devices:
            system_config = SystemConfig(
                devices=devices, chronos_device=devices[0],
                lib_build_batch_size=args.lib_build_batch_size,
            )
        else:
            system_config = SystemConfig(
                chronos_device=args.device,
                lib_build_batch_size=args.lib_build_batch_size,
            )
        manager = ExperimentManager(units, system_config)
        manager.run(skip=not args.force_rerun)

    report(cells, tiny_path, main_path)


if __name__ == "__main__":
    main()
