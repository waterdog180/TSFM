"""adoption.py — 旧体系训练产物的零侵入收编。

背景：chronos_training/train.py（上游 Chronos 训练脚本）的产物长这样：

    RAF_models/run-N/checkpoint-final/     ← HF 格式（config.json + model.safetensors ...）
                                         + training_info.json（旧版 proto-manifest）

旧体系没有身份 / 注册表 / 解析概念，测试侧靠人肉把路径粘进 ChronosConfig.model_id。
本模块把这类既有 run "收编"进统一注册表：

- 不移动、不复制几百 MB 的旧权重目录（旧体系引用 RAF_models/... 的路径继续有效）；
- 在注册表里建一个"指针 run"：<root>/<namespace>/run-N/manifest.json，
  其中 artifact = 旧 checkpoint-final 的绝对路径；
- identity 从 training_info.json 的训练配置中抽取影响权重的字段
  （base model_id / random_init / tie_embeddings / tokenizer / context /
  prediction_length），可由用户 JSON 补充或覆盖；
- sha256 校验权重文件完整性（可选，--skip-hash 跳过大文件哈希）。

收编后即可用 model_id: "registry:<namespace>/<run-id|latest>" 引用。
"""

import json
from pathlib import Path

from .manifest import FINAL, WeightManifest, read_manifest, sha256_file, write_manifest
from .paths import list_run_dirs
from .resolver import registry_root

# training_info.json → identity 的抽取规则：这些字段全部"长在权重里"
_IDENTITY_FIELDS = (
    "model_id",          # base 模型（t5-base / t5-tiny…）
    "model_type",
    "random_init",       # 从头训 vs 继续训：权重完全不同
    "tie_embeddings",
    "context_length",
    "prediction_length",
    "tokenizer_class",
    "tokenizer_kwargs",
    "use_eos_token",
    "max_missing_prop",
)


def _load_training_info(run_dir: Path) -> dict:
    """读取旧 run 目录里的 training_info.json（写在哪一级都兼容）。"""
    candidates = [
        run_dir / "checkpoint-final" / "training_info.json",
        run_dir / "training_info.json",
    ]
    for c in candidates:
        if c.exists():
            with open(c, "r", encoding="utf-8") as fp:
                return json.load(fp)
    raise FileNotFoundError(
        f"{run_dir} 下未找到 training_info.json（尝试过 {candidates}）。"
        f"该 run 不是 chronos_training/train.py 的标准产物"
    )


def extract_identity(training_info: dict, overrides: dict | None = None) -> dict:
    """从 training_info 的 training_config 抽取身份字段，允许用户覆盖/补充。"""
    training_config = training_info.get("training_config", {}) if isinstance(training_info, dict) else {}
    identity = {k: training_config[k] for k in _IDENTITY_FIELDS if k in training_config}
    if overrides:
        identity.update(overrides)
    return identity


def find_checkpoint_dir(run_dir: Path) -> Path:
    """定位 run 目录里的 HF 格式产物目录（含 config.json 的目录）。"""
    for candidate in ("checkpoint-final",):
        p = run_dir / candidate
        if (p / "config.json").exists():
            return p
    # 兜底：深度扫一层
    for child in sorted(run_dir.iterdir()):
        if child.is_dir() and (child / "config.json").exists():
            return child
    raise FileNotFoundError(f"{run_dir} 下未找到含 config.json 的 HF checkpoint 目录")


def _model_files(checkpoint_dir: Path) -> list[Path]:
    return sorted(checkpoint_dir.glob("*.safetensors")) or sorted(checkpoint_dir.glob("*.bin"))


def register_external_run(
    source_run_dir: Path | str,
    namespace: str,
    identity_overrides: dict | None = None,
    data_identity: dict | None = None,
    root: Path | str | None = None,
    compute_hash: bool = True,
) -> WeightManifest:
    """收编一个外部 run 目录（旧体系产物）。

    Args:
        source_run_dir: 旧 run 目录（如 RAF_models/run-0）
        namespace: 注册表命名空间（如 chronos_finetune/raf）
        identity_overrides: 用户提供的身份补充/覆盖（如数据集标识、变体标记）
        data_identity: 训练数据身份（建议提供：arrow 文件名+哈希或数据集配置）
        root: 注册表根目录（默认 registry_root()）
        compute_hash: 是否计算权重 sha256（400MB 文件约需数秒）

    Returns:
        写入的 WeightManifest（指针 run，位于注册表内）
    """
    source_run_dir = Path(source_run_dir).resolve()
    if not source_run_dir.is_dir():
        raise FileNotFoundError(f"源 run 目录不存在: {source_run_dir}")

    training_info = _load_training_info(source_run_dir)
    identity = extract_identity(training_info, identity_overrides)
    checkpoint_dir = find_checkpoint_dir(source_run_dir)

    root = Path(root) if root is not None else registry_root()
    namespace_dir = root / namespace
    # 指针 run 的编号接在命名空间现有 run 之后（不与已有收编冲突）
    existing = list_run_dirs(namespace_dir)
    next_n = existing[-1][0] + 1 if existing else 0
    pointer_dir = namespace_dir / f"run-{next_n}"

    digest = None
    if compute_hash:
        files = _model_files(checkpoint_dir)
        if not files:
            raise FileNotFoundError(f"{checkpoint_dir} 下没有权重文件（*.safetensors / *.bin）")
        digest = sha256_file(files[0])

    manifest = WeightManifest(
        algo=namespace,
        run_id=pointer_dir.name,
        identity=identity,
        config_snapshot=training_info.get("training_config", {}),
        data_identity=data_identity or {},
        train_meta={
            "origin": "adopted",  # 标记：收编的外部 run，非本框架训练
            "source_run_dir": str(source_run_dir),
            "job_info": training_info.get("job_info", {}),
        },
        artifact=str(checkpoint_dir.resolve()),  # 绝对路径 = 指针语义
        status=FINAL,
        sha256=digest,
    )
    write_manifest(pointer_dir, manifest)  # 最后一步：manifest 即提交点
    return read_manifest(pointer_dir)
