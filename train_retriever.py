"""train_retriever.py — 检索器训练 CLI（新训练框架入口）。

用法（与旧 chronos_training/train.py 的 CLI 习惯对齐，typer + YAML）：
    python train_retriever.py --config configs/train/window_encoder_etth.yaml
    python train_retriever.py --config ... --smoke          # 烟测：status=smoke，解析器跳过
    python train_retriever.py --config ... --init-from run-3  # 从既有 run 微调初始化

YAML schema（全量自描述、缺字段报错，与实验 YAML 同哲学）：
    data_config:       {…}   # 与实验 YAML 的 data_config 完全同格式（同源保证）
    retrieval_config:        # 与实验 YAML 的 retrieval_config 完全同格式
      name: window_encoder
      window_encoder: {…}   # 身份字段 + 运行时字段
    training:          {…}   # TrainRunConfig：lr/steps/seed/...（不进身份，全进 manifest）

训练结束产物：
    weights/window_encoder/run-N/encoder.safetensors + manifest.json（最后落盘）
之后实验 YAML 直接写 retrieval_config.name=window_encoder 即可引用；
显式锁定版本时加 checkpoint: "run-N"。
"""

import logging
from pathlib import Path

import typer
import yaml

from RAG_TSFM.config_util import DataConfig
from RAG_TSFM.retrieval import WindowEncoderConfig
from RAG_TSFM.training.retriever import TrainRunConfig, train_retriever

app = typer.Typer(pretty_exceptions_enable=False)
logger = logging.getLogger(__name__)

_SUPPORTED_ALGO = "window_encoder"


def _load_yaml(config_path: str) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"训练配置不存在: {path}")
    with open(path, "r", encoding="utf-8") as fp:
        payload = yaml.safe_load(fp)
    if not isinstance(payload, dict):
        raise TypeError(f"训练配置顶层应为 dict，实际 {type(payload).__name__}")
    return payload


@app.command()
def main(
    config: str = typer.Option(..., help="训练 YAML 路径"),
    smoke: bool = typer.Option(False, help="烟测模式：status=smoke，解析器永不选中"),
    init_from: str = typer.Option(None, help="从注册表既有 run 微调初始化，如 run-3"),
):
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO
    )
    payload = _load_yaml(config)

    for section in ("data_config", "retrieval_config", "training"):
        if section not in payload:
            raise KeyError(f"训练配置缺少 {section} 段")

    data_config = DataConfig(**payload["data_config"])

    raw_rc = payload["retrieval_config"]
    if not isinstance(raw_rc, dict) or raw_rc.get("name") != _SUPPORTED_ALGO:
        raise ValueError(
            f"训练入口当前只支持 retrieval_config.name={_SUPPORTED_ALGO}，"
            f"实际 {raw_rc.get('name') if isinstance(raw_rc, dict) else type(raw_rc)}"
        )
    if _SUPPORTED_ALGO not in raw_rc:
        raise KeyError(f"retrieval_config 缺少算法 Config 子段 '{_SUPPORTED_ALGO}'")
    model_config = WindowEncoderConfig(**raw_rc[_SUPPORTED_ALGO])

    train_config = TrainRunConfig(**payload["training"])

    summary = train_retriever(
        data_config=data_config,
        retrieval_config={
            "name": _SUPPORTED_ALGO,
            _SUPPORTED_ALGO: model_config,
        },
        train_config=train_config,
        status="smoke" if smoke else "final",
        init_from=init_from,
    )
    print("=== 训练完成，run 已注册 ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("实验侧引用：retrieval_config.name=window_encoder"
          + (f"（锁定版本加 checkpoint: '{summary['run_id']}'）" if not smoke else ""))


if __name__ == "__main__":
    app()
