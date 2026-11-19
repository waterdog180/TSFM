"""manifest.py — 权重的"身份证 + 病历"。

原则：
1. 落盘时刻是唯一一次"上下文完整"的时刻——训练结束写盘的瞬间，
   训练配置、数据身份、seed、指标全部在手；此后只能靠这份记录理解权重。
   宁可多记不可少记：记录成本是 KB 级 JSON，缺席成本是灾难级不可复现。
2. manifest 最后写、原子写（tmp + os.replace）。"manifest 存在"是 run 的提交点：
   训练中途崩溃留下的半份权重目录，对解析器不可见（安全方向失败）。
3. identity 字典的指纹（fingerprint）= 对规范 JSON 做 sha256 取前 16 位。
   规范化 = 键排序 + 紧分隔符，保证字段顺序不影响指纹。

本模块纯标准库，无 torch / numpy 依赖。
"""

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

MANIFEST_FILENAME = "manifest.json"
FRAMEWORK_VERSION = "rag_tsfm.weights_registry/1"
FINAL = "final"
SMOKE = "smoke"  # 训练脚本烟测产物：解析器跳过，不参与"最新"选择
ABORTED = "aborted"


def canonical_json(payload: dict) -> str:
    """规范 JSON 字符串：键排序 + 紧凑分隔符，字段顺序不影响指纹。"""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def fingerprint(payload: dict) -> str:
    """任意 JSON 可序列化 dict 的 16 位十六进制指纹。"""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:16]


def identity_fingerprint(identity: dict) -> str:
    """身份字典的指纹——同身份 = 同指纹，是解析匹配的比较键。"""
    return fingerprint(identity)


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """流式计算文件 sha256（大权重文件不整读内存）。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass
class WeightManifest:
    """一个 run 的全部元数据。

    字段语义：
        algo              : 命名空间（检索算法名 / chronos 微调变体名），即注册表内的一级目录
        run_id            : "run-N"，目录名即 run_id
        identity          : 身份字段（决定权重能否被该 config 使用）；
                             解析时与所需身份逐字段严格相等才命中
        config_snapshot   : 构造该权重时的完整算法配置快照（溯源用，不参与匹配）
        data_identity     : 训练数据身份（hf_repo / split_seed / 窗口参数等）
        train_meta        : 训练元信息（lr / steps / seed / 最终指标等）
        artifact          : 权重产物位置。相对路径 → 相对 run_dir；
                             绝对路径 → 外部指针（收编旧体系的 RAF_models 等目录时使用，
                             不复制几百 MB 权重，manifest 即索引）
        status            : final / smoke / aborted；只有 final 参与解析
        created_at        : ISO 时间戳（仅展示用，排序看 run 编号）
        sha256            : 权重文件哈希（完整性 / 防篡改；缺失时为 None）
        init_from         : 微调链上游 "namespace/run-N"（可空）
        framework_version : 本 manifest 的 schema 版本
    """

    algo: str
    run_id: str
    identity: dict
    config_snapshot: dict
    data_identity: dict
    train_meta: dict
    artifact: str
    status: str = FINAL
    created_at: str = ""
    sha256: str | None = None
    init_from: str | None = None
    framework_version: str = FRAMEWORK_VERSION

    # ---- 序列化 ----
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "WeightManifest":
        known = {f for f in cls.__dataclass_fields__}
        missing = known - set(payload)
        if missing:
            raise ValueError(f"manifest 缺字段: {sorted(missing)}")
        return cls(
            algo=payload["algo"],
            run_id=payload["run_id"],
            identity=payload["identity"],
            config_snapshot=payload["config_snapshot"],
            data_identity=payload["data_identity"],
            train_meta=payload["train_meta"],
            artifact=payload["artifact"],
            status=payload["status"],
            created_at=payload["created_at"],
            sha256=payload["sha256"],
            init_from=payload["init_from"],
            framework_version=payload["framework_version"],
        )

    def identity_fp(self) -> str:
        return identity_fingerprint(self.identity)

    def summary(self) -> dict:
        """给人看 / 给错误信息用的一行摘要。"""
        return {
            "algo": self.algo,
            "run_id": self.run_id,
            "status": self.status,
            "fingerprint": self.identity_fp(),
            "identity": self.identity,
            "created_at": self.created_at,
        }


def manifest_path(run_dir: Path | str) -> Path:
    return Path(run_dir) / MANIFEST_FILENAME


def write_manifest(run_dir: Path | str, manifest: WeightManifest) -> Path:
    """把 manifest 原子写入 run 目录。必须是训练落盘的最后一步。

    原子性 = 先写同目录下临时文件，再 os.replace 改名提交；
    任何时刻崩溃都不会留下半个 manifest.json。
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if not manifest.created_at:
        from datetime import datetime, timezone

        manifest.created_at = datetime.now(timezone.utc).isoformat()
    target = manifest_path(run_dir)
    fd, tmp_name = tempfile.mkstemp(
        dir=run_dir, prefix=".manifest.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(manifest.to_dict(), fp, ensure_ascii=False, indent=2)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        # 崩溃/异常时清掉临时文件，不留垃圾（run 对解析器保持不可见）
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


class ManifestError(Exception):
    """manifest 读取失败（不存在 / JSON 损坏 / schema 不符）。"""


def read_manifest(run_dir: Path | str) -> WeightManifest:
    """读取并校验 run 目录的 manifest；不存在或损坏抛 ManifestError。

    注意与"无 manifest 的 run 目录"的语义区分：
    无 manifest = 训练未提交（崩溃残留 / 烟测未注册）→ 解析器忽略，不是错误；
    有 manifest 但损坏 = 数据事故 → 必须响亮报错。
    """
    run_dir = Path(run_dir)
    path = manifest_path(run_dir)
    if not path.exists():
        raise ManifestError(f"run 目录无 manifest（未提交的 run）: {run_dir}")
    try:
        with open(path, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
    except json.JSONDecodeError as e:
        raise ManifestError(f"manifest JSON 损坏: {path} ({e})") from e
    try:
        return WeightManifest.from_dict(payload)
    except (KeyError, ValueError, TypeError) as e:
        raise ManifestError(f"manifest schema 不符: {path} ({e})") from e
