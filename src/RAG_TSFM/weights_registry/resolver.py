"""resolver.py — 测试期的权重解析器。

三条规则，全部 fail-loud（与 config_loader"缺字段即报错"同一哲学）：

1. 同身份多条命中 → 取 run 编号最大且 status=final 的（默认 latest，
   顺序看编号不看 mtime）；日志由调用方记。
2. 命中 0 条 → WeightResolutionError，错误信息列出注册表里该命名空间的
   全部候选身份——这条错误就是"待训清单"（GPU 前干掉廉价错误）。
3. 显式 checkpoint 锁定 → 必须恰好命中该 run 且身份匹配，否则报错。

解析结果 WeightResolution 是"冻结快照"的最小载体：
ExperimentManager 在 validate()（提交时）调用 resolve，把 resolution.summary()
写进实验单元，执行期 run_unit 只用它，不再查表——
一次提交 = 权重世界的一个相干快照，sweep 中途的重训在构造上不可能混进来。

另提供 resolve_chronos_model_ref：ChronosConfig.model_id 的注册表引用
（"registry:<namespace>/<run-N 或 latest>"）双轨解析，供 V2/V8 使用。
"""

import os
from dataclasses import dataclass
from pathlib import Path

from .manifest import FINAL, ManifestError, WeightManifest, read_manifest
from .paths import list_run_dirs

DEFAULT_REGISTRY_ROOT = "weights"
_ENV_VAR = "RAG_TSFM_WEIGHTS_ROOT"


def registry_root() -> Path:
    """注册表根目录：环境变量优先，默认 CWD 下 ./weights。"""
    return Path(os.environ.get(_ENV_VAR) or DEFAULT_REGISTRY_ROOT)


@dataclass(frozen=True)
class WeightResolution:
    """一次成功解析的结果（提交时冻结，执行期只读）。"""

    namespace: str
    run_id: str
    run_dir: Path
    artifact_path: Path
    manifest: WeightManifest

    def summary(self) -> dict:
        """写入实验单元 / 结果 JSON 的 JSON-safe 摘要。

        只含稳定字段（不含绝对路径），保证 skip 匹配在注册表根迁移后仍然成立；
        run_id + fingerprint 是事实上的失效判据（决策②：进 skip 匹配键）。
        """
        return {
            "namespace": self.namespace,
            "run_id": self.run_id,
            "fingerprint": self.manifest.identity_fp(),
            "created_at": self.manifest.created_at,
        }


class WeightResolutionError(Exception):
    """解析失败。message 自带候选清单，是"待训清单"式的可行动错误。"""


class WeightResolver:
    """按命名空间（算法/变体）解析权重。

    root 可显式传入（测试用），默认走 registry_root()。
    """

    def __init__(self, namespace: str, root: Path | str | None = None):
        if not namespace:
            raise ValueError("namespace 不能为空")
        self.namespace = namespace
        self.root = Path(root) if root is not None else registry_root()
        self.namespace_dir = self.root / namespace

    # ---- 扫描 ----
    def scan(self) -> list[tuple[int, Path, WeightManifest]]:
        """列出命名空间下全部已提交 run：[(编号, 目录, manifest)]，按编号升序。

        无 manifest 的目录（崩溃残留）静默跳过；manifest 损坏 → 响亮报错。
        """
        entries: list[tuple[int, Path, WeightManifest]] = []
        for num, run_dir in list_run_dirs(self.namespace_dir):
            if not (run_dir / "manifest.json").exists():
                continue  # 未提交的 run：训练崩溃/中断残留，解析器不可见
            try:
                m = read_manifest(run_dir)
            except ManifestError as e:
                raise WeightResolutionError(
                    f"注册表损坏: {e}\n修复或删除该 run 目录后重试"
                ) from e
            if m.run_id != run_dir.name:
                raise WeightResolutionError(
                    f"manifest.run_id ({m.run_id}) 与目录名 ({run_dir.name}) 不一致: {run_dir}"
                )
            entries.append((num, run_dir, m))
        return entries

    def candidates(self) -> list[dict]:
        """全部 run 的摘要列表（错误信息 / 排查用）。"""
        return [m.summary() for _, _, m in self.scan()]

    # ---- 解析 ----
    def resolve(self, identity: dict, checkpoint: str | None = None) -> WeightResolution:
        """按身份解析到具体 run。

        Args:
            identity: 所需身份字段（严格子集语义：必须与 manifest.identity 完全相等）
            checkpoint: 显式锁定的 run_id（config 的 checkpoint 字段）；None = 取最新
        """
        entries = self.scan()

        if checkpoint is not None:
            wanted_fp = _fp_of(identity)
            for num, run_dir, m in entries:
                if m.run_id == checkpoint:
                    if m.identity_fp() != wanted_fp:
                        raise WeightResolutionError(
                            f"checkpoint '{checkpoint}' 身份不匹配:\n"
                            f"  config 需要的指纹 {wanted_fp}\n"
                            f"  该 run 实际指纹     {m.identity_fp()}\n"
                            f"  该 run 身份: {m.identity}"
                        )
                    if m.status != FINAL:
                        raise WeightResolutionError(
                            f"checkpoint '{checkpoint}' status={m.status}（非 final），不能用于实验"
                        )
                    return self._resolution(num, run_dir, m)
            raise WeightResolutionError(
                f"命名空间 '{self.namespace}' 不存在 checkpoint '{checkpoint}'。"
                f"现有: {[(m.run_id, m.status) for _, _, m in entries]}"
            )

        final_hits = [
            (num, run_dir, m)
            for num, run_dir, m in entries
            if m.status == FINAL and m.identity_fp() == _fp_of(identity)
        ]
        if not final_hits:
            raise WeightResolutionError(
                _no_match_message(self.namespace, identity, entries)
            )
        # 默认取编号最大：顺序的权威来源是编号，不看 mtime
        num, run_dir, m = max(final_hits, key=lambda t: t[0])
        return self._resolution(num, run_dir, m)

    def resolve_by_ref(self, ref: str) -> WeightResolution:
        """按 run_id 或 'latest' 解析（Chronos 微调引用走这条路，不比对身份）。

        ref: "run-2" 或 "latest"。
        latest = 编号最大的 final run；显式 run_id = 锁定（status 非 final 报错）。
        """
        entries = self.scan()
        if not entries:
            raise WeightResolutionError(
                f"命名空间 '{self.namespace}' 下没有任何已提交 run，"
                f"先训练或用 register_chronos_run.py 收编旧产物"
            )
        if ref == "latest":
            finals = [t for t in entries if t[2].status == FINAL]
            if not finals:
                raise WeightResolutionError(
                    f"命名空间 '{self.namespace}' 下没有 status=final 的 run"
                )
            num, run_dir, m = max(finals, key=lambda t: t[0])
            return self._resolution(num, run_dir, m)
        # 显式 run id
        for num, run_dir, m in entries:
            if m.run_id == ref:
                if m.status != FINAL:
                    raise WeightResolutionError(
                        f"引用 '{self.namespace}/{ref}' status={m.status}（非 final），不能用于实验"
                    )
                return self._resolution(num, run_dir, m)
        raise WeightResolutionError(
            f"命名空间 '{self.namespace}' 不存在 run '{ref}'。"
            f"现有: {[(m.run_id, m.status) for _, _, m in entries]}"
        )

    def _resolution(self, num: int, run_dir: Path, m: WeightManifest) -> WeightResolution:
        artifact = Path(m.artifact)
        artifact_path = artifact if artifact.is_absolute() else run_dir / artifact
        return WeightResolution(
            namespace=self.namespace,
            run_id=m.run_id,
            run_dir=run_dir,
            artifact_path=artifact_path,
            manifest=m,
        )


def _fp_of(identity: dict) -> str:
    from .manifest import identity_fingerprint

    return identity_fingerprint(identity)


def _no_match_message(namespace: str, identity: dict, entries) -> str:
    wanted = _fp_of(identity)
    lines = [
        f"权重解析失败：命名空间 '{namespace}' 无身份匹配的 final run。",
        f"需要的身份 (指纹 {wanted}): {identity}",
    ]
    if not entries:
        lines.append("该命名空间下没有任何 run——先运行训练入口产出权重。")
    else:
        lines.append("现有候选（这就是待训/待注册清单）:")
        for _, _, m in entries:
            mark = " ← 身份匹配但非 final" if m.identity_fp() == wanted else ""
            lines.append(f"  {m.run_id} [{m.status}] 指纹 {m.identity_fp()} {m.identity}{mark}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Chronos model_id 双轨解析
# ---------------------------------------------------------------------------
# model_id 三种合法写法：
#   1. HF id / 本地路径（旧习惯，完全兼容）          "amazon/chronos-t5-base"
#   2. 注册表显式引用                                  "registry:chronos_finetune/raf/run-2"
#   3. 注册表 latest 引用（提交时冻结成具体 run）      "registry:chronos_finetune/raf/latest"
# 语法：registry:<namespace>/<run-id-or-latest>，namespace 自身可含斜杠。

REGISTRY_PREFIX = "registry:"


def is_registry_ref(model_id: str) -> bool:
    return isinstance(model_id, str) and model_id.startswith(REGISTRY_PREFIX)


def resolve_chronos_model_ref(model_id: str, root: Path | str | None = None) -> WeightResolution:
    """把 'registry:...' 形式的 model_id 解析为具体 run；非引用形式抛 ValueError。

    返回的 resolution.artifact_path 即 checkpoint-final 的路径，
    可直接交给 ChronosPipeline.from_pretrained。
    """
    if not is_registry_ref(model_id):
        raise ValueError(f"不是注册表引用（缺少 '{REGISTRY_PREFIX}' 前缀）: {model_id}")
    ref = model_id[len(REGISTRY_PREFIX):].strip("/")
    namespace, _, tail = ref.rpartition("/")
    if not namespace or not tail:
        raise ValueError(
            f"注册表引用格式应为 'registry:<namespace>/<run-id 或 latest>'，实际: {model_id}"
        )
    return WeightResolver(namespace, root=root).resolve_by_ref(tail)
