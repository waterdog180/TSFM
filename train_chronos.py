"""train_chronos.py — Chronos 微调 CLI（通用微调模块入口，与 train_retriever.py 平级）。

用法（typer + YAML，与 train_retriever.py 习惯一致）：
    python train_chronos.py --config configs/train/chronos_finetune_etth.yaml
    python train_chronos.py --config ... --smoke     # 烟测：max_steps=1 + status=smoke（解析器跳过）
    python train_chronos.py --config ... --force     # 同身份已存在时也强制重训（新 run-N）

YAML schema 见 RAG_TSFM.training.chronos.spec 的模块 docstring：
    chronos_finetune: {namespace, init_model_id, method, …}   # Spec 段
    data_config: {…}          # 与实验 YAML 完全同格式
    retrieval_config: {…}     # 与实验 YAML 完全同格式（no_retrieval = baseline 微调）
    training: {…}             # 训练超参白名单（透传 vendored train.py）

训练结束产物：
    weights/chronos_finetune/<namespace>/run-N/
        ├── data/ 或复用 data_dir（arrow + meta.json）
        ├── train_output/run-N/checkpoint-final/   ← vendored train.py 产物（零改动）
        └── manifest.json                          ← 最后落盘（提交点）

之后实验 YAML 在 chronos_config 写【微调参数】（评估侧主路径，与检索
参数检索同构，V8 ③ 按参数推出身份查注册表）：
    chronos_config:
      model_id: amazon/chronos-t5-base          # = init 基座
      finetune: {namespace: <ns>, method: chronos_sft, training: {…}, …}
（示例见 configs/new_configs/test_config_finetune.yaml；双轨兼容
"registry:chronos_finetune/<namespace>/<run-id|latest>" 字符串引用）

同身份 final run 已存在时默认跳过训练（复用可判定，D3 的直接收益）；
--force 强制重训 → 同身份新版本。
"""

import logging

import typer

from RAG_TSFM.training.chronos import load_finetune_spec, run_finetune

app = typer.Typer(pretty_exceptions_enable=False)
logger = logging.getLogger(__name__)


@app.command()
def main(
    config: str = typer.Option(..., help="微调 Spec YAML（schema 见 training/chronos/spec.py）"),
    smoke: bool = typer.Option(False, help="烟测：max_steps=1，status=smoke，解析器永不选中"),
    force: bool = typer.Option(False, help="同身份 final run 已存在时仍强制重训"),
    batch_size: int = typer.Option(64, help="数据制备查询批大小"),
    torch_dtype: str = typer.Option("bfloat16", help="数据制备 pipeline 精度"),
):
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s")
    spec = load_finetune_spec(config)
    summary = run_finetune(
        spec,
        smoke=smoke,
        force=force,
        batch_size=batch_size,
        torch_dtype=torch_dtype,
    )

    print("=== Chronos 微调完成 ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    if summary.get("reused"):
        print(
            "同身份 final run 已存在，未重训（--force 可强制重训出新版本）。"
            "实验侧引用："
        )
    else:
        print("实验侧引用：")
    print(f'    chronos_config.model_id: "{summary["reference"]}"')
    if not summary.get("reused"):
        print(
            "（latest 引用提交时冻结为具体 run；锁定版本用 "
            f'"registry:{summary["namespace"]}/{summary["run_id"]}"）'
        )


if __name__ == "__main__":
    app()
