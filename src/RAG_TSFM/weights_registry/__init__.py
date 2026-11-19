"""
weights_registry — 权重全生命周期注册表（通用骨架）
=====================================================

本包是"权重的 git"：不管权重怎么训练出来的（检索器编码器 / Chronos 微调），
只管产物落盘长什么样。核心概念：

- 身份（identity）：决定"已保存权重还能不能被这份 config 正确使用"的字段子集；
- 版本（run）：同一身份的多次训练实例，run-N 目录、单调编号、永不覆盖；
- manifest：权重旁的 KB 级 JSON"身份证+病历"，落盘必须最后写（提交点）；
- 解析（resolve）：测试期由 config 推出所需身份 → 查注册表 → 得到具体 run；
  默认取编号最大且 status=final 的 run，可显式锁定 checkpoint；
- 冻结（freeze）：解析发生在实验提交时（ExperimentManager.validate），
  整个提交使用注册表的一个时点快照，执行期不再查表。

目录约定：
    <registry_root>/<namespace>/run-N/
        ├── <artifact 文件（如 encoder.safetensors 或 checkpoint-final/）>
        └── manifest.json          ← 最后落盘，原子写；没有它 = run 不存在

registry_root 默认为 CWD 下 ./weights，可用环境变量 RAG_TSFM_WEIGHTS_ROOT 覆盖。
本包只依赖标准库（json / hashlib / pathlib / re / dataclasses），
不 import torch，可独立测试。
"""

from .paths import get_next_run_dir, list_run_dirs, run_number
from .manifest import (
    FINAL,
    SMOKE,
    ABORTED,
    MANIFEST_FILENAME,
    WeightManifest,
    canonical_json,
    fingerprint,
    identity_fingerprint,
    manifest_path,
    read_manifest,
    sha256_file,
    write_manifest,
)
from .resolver import (
    WeightResolution,
    WeightResolutionError,
    WeightResolver,
    registry_root,
    resolve_chronos_model_ref,
    is_registry_ref,
)
from .adoption import register_external_run

__all__ = [
    "get_next_run_dir",
    "list_run_dirs",
    "run_number",
    "FINAL",
    "SMOKE",
    "ABORTED",
    "MANIFEST_FILENAME",
    "WeightManifest",
    "canonical_json",
    "fingerprint",
    "identity_fingerprint",
    "manifest_path",
    "read_manifest",
    "sha256_file",
    "write_manifest",
    "WeightResolution",
    "WeightResolutionError",
    "WeightResolver",
    "registry_root",
    "resolve_chronos_model_ref",
    "register_external_run",
]
