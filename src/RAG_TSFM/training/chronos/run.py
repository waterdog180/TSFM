"""run.py — Chronos 微调通用编排器（微调方法与检索算法解耦的落点）。

流水线（每一步都显式、fail-loud；评估侧永不隐式触发训练——D4）：

    ① Spec 校验（算法注册 + supports_augment / baseline 哨兵）
    ② 检索权重解析（共享唯一入口；0 命中 = 待训清单 ERROR）
    ③ 基座解析（init / augmentation：HF id 或 registry: 引用）
    ④ 几何派生（D2：算法增强窗口 → context_length / min_past，覆写带边界校验）
    ⑤ 身份闭包（D3：基座+算法+权重+数据+几何+超参，完整元组）
    ⑥ 复用检查：同身份 final run 已存在 → 跳过训练，打印引用
       （--force 强制重训 → 新 run-N，同身份多版本）
    ⑦ 数据制备：复用 data_dir（meta 逐项校验，防"数据与 Spec 漂移"）
       或现场制备（与独立制备 CLI data_prep 同一条代码路径，进 run 目录）
    ⑧ 训练：vendored chronos_training/train.py 子进程调用（零改动，
       适配层只负责 Spec → CLI 参数的转换）
    ⑨ 注册：manifest 最后原子落盘（提交点），artifact 为 run 目录内
       相对路径（随注册表整体迁移）

训练方法固定为 vendored SFT（D7：method 字符串占位，不做方法注册表——
路线图上只有检索算法的多样性，没有微调方法的多样性）。检索算法在
本流水线里只是数据制备的一个可替换依赖：新算法经 @register_retrieval
注册 + 声明 supports_augment / 增强几何后，本编排器零改动。

子进程调用而不是 import：vendored train.py 的 import 链（chronos 包在
chronos_training/ 下）以"脚本所在目录进 sys.path"为前提，与原仓库
`python chronos_training/train.py ...` 的运行方式完全一致——适配层
不得触碰 vendored 代码，也不改变它的运行契约。
"""

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from RAG_TSFM.config_util import (
    retrieval_config_snapshot,
    validate_sys_device,
)
from RAG_TSFM.training.chronos.resolve import prepare_finetune_identity
from RAG_TSFM.training.chronos.spec import (
    FinetuneSpec,
    resolve_training_args,
)
from RAG_TSFM.training.lifecycle import (
    chronos_finetune_namespace,
    data_identity_dict,
)
from RAG_TSFM.weights_registry import (
    FINAL,
    SMOKE,
    WeightManifest,
    WeightResolutionError,
    WeightResolver,
    get_next_run_dir,
    registry_root,
    sha256_file,
    write_manifest,
)

logger = logging.getLogger(__name__)


def _locate_project_root(explicit_root=None) -> Path:
    """定位仓库根（含 chronos_training/ 与 src/RAG_TSFM 的目录）。"""
    if explicit_root is not None:
        root = Path(explicit_root)
        if (root / "chronos_training" / "train.py").exists():
            return root
        raise FileNotFoundError(f"指定 project_root 下没有 chronos_training/train.py: {root}")
    # run.py = <root>/src/RAG_TSFM/training/chronos/run.py
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "chronos_training" / "train.py").exists() and (
            candidate / "src" / "RAG_TSFM"
        ).is_dir():
            return candidate
    raise FileNotFoundError(
        "未定位到仓库根（向上查找含 chronos_training/train.py 的目录失败）；"
        "请显式传 project_root"
    )


# ---------------------------------------------------------------------------
# 数据制备：复用（防漂移校验）与现场制备
# ---------------------------------------------------------------------------

def _reuse_prepared_data(spec: FinetuneSpec, weights_summary: dict | None, data_dir: Path):
    """复用已制备的 arrow 目录（data_prep CLI 或编排器制备），meta 逐项校验防漂移。

    校验项 = 身份闭包的数据面（算法配置 / 检索权重指纹 / data 身份 /
    制备用基座）：任何一项不一致 = 这批数据不是"这份 Spec 该用的数据"，
    ERROR 而不是将错就错——静默错配的微调数据是最难事后发现的事故。
    """
    arrow_paths = sorted(Path(data_dir).glob("output_*.arrow"))
    # 排除 .meta.json 副产物（glob "output_*.arrow" 已天然排除，双保险）
    arrow_paths = [p for p in arrow_paths if p.is_file()]
    if not arrow_paths:
        raise FileNotFoundError(f"data_dir 下没有 output_*.arrow: {data_dir}")

    expected_aug_id = spec.augmentation_model_id or spec.init_model_id
    expected = {
        "retrieval.config": retrieval_config_snapshot(spec.retrieval_config),
        "retrieval.weights": stable_weights_summary(weights_summary),
        "data_config": data_identity_dict(spec.data_config),
        "chronos_model_id": expected_aug_id,
    }
    metas = []
    for arrow_path in arrow_paths:
        meta_path = arrow_path.with_name(arrow_path.name + ".meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(f"缺少溯源 meta: {meta_path}")
        with open(meta_path, "r", encoding="utf-8") as fp:
            meta = json.load(fp)
        for key, expected_value in expected.items():
            actual = _get_nested(meta, key)
            if actual != expected_value:
                raise ValueError(
                    f"复用校验失败（{arrow_path.name}）：meta 的 {key} 与 Spec 不一致。\n"
                    f"  meta 实际: {actual}\n  Spec 需要: {expected_value}\n"
                    f"→ 这批数据不是本 Spec 的数据：改用现场制备（data_dir: null）"
                    f"或修正 data_dir 指向"
                )
        metas.append({**meta, "arrow": str(arrow_path)})
    logger.info(f"复用已制备微调数据: {len(arrow_paths)} 个 arrow（{data_dir}）")
    return arrow_paths, metas


def _get_nested(payload: dict, dotted_key: str):
    value = payload
    for part in dotted_key.split("."):
        value = value[part]
    return value


def _prepare_data_inline(
    spec: FinetuneSpec,
    resolved_augmentation: dict,
    weights_summary: dict | None,
    run_dir: Path,
    batch_size: int,
    torch_dtype: str,
    augmentation_model_id: str,
):
    """现场制备微调数据（与 data_prep CLI 同一条代码路径），写进 run 目录。

    augmentation_model_id 由调用方传入（run_finetune 统一计算，与
    manifest 的 config_snapshot 同源，避免两处口径不一致）。
    """
    # 函数级 import：编排器本体保持轻 import 面（spec 校验可不带 torch）
    from RAG_TSFM.training.chronos.data_prep import generate_unit_finetune_data

    data_dir = run_dir / "data"
    arrow_path, meta = generate_unit_finetune_data(
        spec.data_config,
        spec.retrieval_config,
        chronos_model_id=augmentation_model_id,  # 原始 id 进 meta（registry 引用在内部解析）
        output_dir=data_dir,
        batch_size=batch_size,
        torch_dtype=torch_dtype,
        weights_summary=weights_summary,
    )
    return [arrow_path], [{**meta, "arrow": str(arrow_path)}]


# ---------------------------------------------------------------------------
# 训练子进程 + 产物注册
# ---------------------------------------------------------------------------

def _device_pinning_env() -> tuple[dict, dict]:
    """构建训练子进程环境（设备收口）与记录用 pinning 摘要。

    项目自管单卡的收口点：SYS_DEVICE（config_util.system_configs 的
    唯一事实源）解析出物理卡号，在子进程【出生】时注入
    CUDA_VISIBLE_DEVICES——CUDA 设备可见性在进程初始化上下文时一次性
    确定，之后 Trainer/accelerate/DataParallel 的行为都基于"能看到几张
    卡"；在这个唯一的咽喉处注入后，其余卡对子进程不可见（严格不扩散），
    Trainer 走单卡路径，DataParallel 的 8 卡复制不再触发。运维无需在
    shell 里手工 export，换卡只改 system_configs.SYS_DEVICE 一行。

    子进程内该卡重编号为 cuda:0（Trainer 的主设备），物理卡号记录在
    返回的 pinning 摘要里（进 manifest 与日志，保证可追溯）。

    Returns:
        (env, pinning)：env = 传给 subprocess.run 的完整环境副本；
        pinning = 记录进 manifest 的设备收口摘要。
    """
    from RAG_TSFM.config_util.system_configs import SYS_DEVICE, parse_device_index

    index = parse_device_index(SYS_DEVICE)
    env = dict(os.environ)
    if index is None:
        env["CUDA_VISIBLE_DEVICES"] = ""  # cpu：隐藏全部 GPU，训练走 CPU
    else:
        prior = os.environ.get("CUDA_VISIBLE_DEVICES")
        env["CUDA_VISIBLE_DEVICES"] = str(index)
        if prior is not None and prior != str(index):
            # 外部手动 export 过且与 SYS_DEVICE 冲突：项目自管值优先，
            # 行为保持确定性（父进程数据制备已在 SYS_DEVICE 上进行，
            # 训练落到别的卡会破坏"单卡错峰"的显存安排）。
            logger.warning(
                f"外部 CUDA_VISIBLE_DEVICES={prior!r} 与 SYS_DEVICE 指定的物理卡"
                f" {index} 冲突——以项目自管值为准（单卡约定优先）"
            )
    pinning = {
        "sys_device": SYS_DEVICE,
        "physical_gpu_index": index,
        "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
        "note": (
            "子进程内该卡重编号为 cuda:0；Trainer 单卡路径，DataParallel"
            " 不触发；有效训练 batch = per_device_train_batch_size × 1"
        ),
    }
    return env, pinning


def _run_vendored_training(
    training_args: dict, project_root: Path, env: dict | None = None
) -> Path:
    """调用 vendored chronos_training/train.py（零改动），返回 checkpoint 目录。

    vendored main() 中 training_data_paths 无默认值 → typer 将其视为
    必需【位置参数】TRAINING_DATA_PATHS（Usage 行可证：train.py
    [OPTIONS] TRAINING_DATA_PATHS），须以位置形式传递；其余超参均为
    kebab-case 选项（max_steps → --max-steps）。其值保持 list-repr
    字符串，vendored 侧用 ast.literal_eval 还原。
    输出目录 = run 目录下 train_output/（vendored get_next_path 在其中
    建 run-N；nested run 目录不会被注册表扫描到——list_run_dirs 只扫
    命名空间的直接子目录）。

    设备收口（项目自管单卡）：
    - 子进程出生时注入 CUDA_VISIBLE_DEVICES=<SYS_DEVICE 物理卡号>，
      全部其它卡对 Trainer 不可见 → 单卡路径，DataParallel 复制消失；
    - 训练前 validate_sys_device 做 fail-loud 显存余量检查（fp32 训练
      + torch.compile 峰值约 5-6 GiB，下限设 8 GiB）；
    - 训练后读 vendored 落盘的 training_info.json，断言子进程实际
      可见设备数 == 1（收口未被绕过的回归校验）；
    - 有效训练 batch = per_device_train_batch_size × 1。此前"无设备
      管理"时代 8 卡 DataParallel 把它放大成 ×8（256），那是事故口径
      而非论文口径——本次单卡化是有意的语义修正。
    """
    cmd = [sys.executable, str(project_root / "chronos_training" / "train.py")]
    data_paths = training_args["training_data_paths"]
    for key, value in training_args.items():
        if key == "training_data_paths":
            continue
        cmd += [f"--{key.replace('_', '-')}", str(value)]
    cmd += [str(data_paths)]  # 位置参数置于末尾

    if env is None:
        env, _pinning = _device_pinning_env()
    # fail-loud：训练前确认 SYS_DEVICE 存在且剩余显存够 fp32 训练
    validate_sys_device(min_free_mb=8192.0)
    logger.info(
        f"训练子进程设备收口: CUDA_VISIBLE_DEVICES="
        f"{env.get('CUDA_VISIBLE_DEVICES')!r}（SYS_DEVICE 唯一事实源；"
        f"子进程内重编号为 cuda:0；有效 batch = "
        f"{training_args.get('per_device_train_batch_size', '?')} × 1）"
    )
    logger.info(f"启动 vendored 训练子进程: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=str(project_root), env=env)

    output_dir = Path(training_args["output_dir"])
    candidates = sorted(output_dir.glob("run-*/checkpoint-final"))
    if not candidates:
        raise FileNotFoundError(
            f"vendored 训练结束但未找到产物: {output_dir}/run-*/checkpoint-final"
            f"（子进程失败或输出目录约定变化）"
        )
    checkpoint_dir = candidates[-1]

    # 回归校验：vendored 侧记录的子进程实际可见设备数必须为 1
    # （cpu 模式下无 device_count 字段 → 视为通过）。收口失效说明
    # 环境注入链路被绕过（例如外部包装脚本改写了 env），必须当场暴露。
    info_path = checkpoint_dir / "training_info.json"
    if info_path.exists():
        with open(info_path, "r", encoding="utf-8") as fp:
            job_info = json.load(fp).get("job_info", {})
        device_count = job_info.get("device_count")
        if device_count is not None and device_count != 1:
            raise RuntimeError(
                f"设备收口失效：训练子进程实际看到 {device_count} 张卡（应为 1）"
                f"——请检查 _device_pinning_env 的环境注入链路"
            )
    return checkpoint_dir


def _model_files(checkpoint_dir: Path) -> list[Path]:
    files = sorted(checkpoint_dir.glob("*.safetensors")) + sorted(checkpoint_dir.glob("*.bin"))
    return files


def run_finetune(
    spec: FinetuneSpec,
    *,
    smoke: bool = False,
    force: bool = False,
    batch_size: int = 64,
    torch_dtype: str = "bfloat16",
    project_root=None,
    root=None,
) -> dict:
    """按 FinetuneSpec 走完整微调流水线并注册产物。

    Args:
        spec: 已校验的 FinetuneSpec。
        smoke: 烟测模式（max_steps 压到 1 + status=smoke，解析器永不选中）。
        force: 同身份 final run 已存在时仍重训（默认跳过并返回引用）。
        batch_size / torch_dtype: 数据制备的查询批大小与 pipeline 精度。
        project_root: 仓库根（默认从本文件位置向上定位）。
        root: 注册表根（默认 ./weights，测试用）。

    Returns:
        {"reused", "run_id", "run_dir", "namespace", "reference",
         "identity_fingerprint", "status", "n_samples"}。
    """
    # ①-⑤ 共享身份推导（与评估侧 V8 ③ 同一条代码路径：
    #     参数校验 → 算法资格 → 检索权重解析 → 几何派生 → 基座解析 → 身份闭包）
    prep = prepare_finetune_identity(
        finetune_params=spec.params,
        init_model_id=spec.init_model_id,
        data_config=spec.data_config,
        retrieval_config=spec.retrieval_config,
        root=root,
    )
    weights_summary = prep.weights_summary
    geometry = prep.geometry
    resolved_init = prep.resolved_init
    resolved_augmentation = prep.resolved_augmentation
    identity = prep.identity
    logger.info(
        f"微调几何: context_length={geometry.context_length}"
        f"（增强窗口 {geometry.augmented_context_length}"
        f"{'，Spec 覆写' if geometry.context_length_overridden else '，派生'}）, "
        f"min_past={geometry.min_past}"
        f"{'（Spec 覆写）' if geometry.min_past_overridden else '（=H，派生）'}"
    )

    namespace = chronos_finetune_namespace(spec.namespace)

    # ⑥ 复用检查：同身份 final run 已存在 → 跳过训练
    if not force:
        resolver = WeightResolver(namespace, root=root)
        try:
            existing = resolver.resolve(identity)
        except WeightResolutionError:
            existing = None
        if existing is not None:
            reference = f"registry:{namespace}/{existing.run_id}"
            logger.info(
                f"同身份 final run 已存在: {existing.run_dir}——跳过训练"
                f"（身份指纹 {existing.manifest.identity_fp()}；--force 可重训新版本）"
            )
            return {
                "reused": True,
                "run_id": existing.run_id,
                "run_dir": str(existing.run_dir),
                "namespace": namespace,
                "reference": reference,
                "identity_fingerprint": existing.manifest.identity_fp(),
                "status": existing.manifest.status,
                "n_samples": None,
            }

    # ⑦ run 目录（manifest 未写 = 对解析器不可见；中途崩溃自动作废）
    base_root = Path(root) if root is not None else registry_root()
    run_dir = get_next_run_dir(base_root / namespace)
    run_dir.mkdir(parents=True, exist_ok=True)

    # ⑧ 数据制备：复用（防漂移校验）或现场制备（进 run 目录）
    augmentation_model_id = spec.augmentation_model_id or spec.init_model_id
    if spec.data_dir is not None:
        arrow_paths, data_metas = _reuse_prepared_data(
            spec, weights_summary, Path(spec.data_dir)
        )
    else:
        arrow_paths, data_metas = _prepare_data_inline(
            spec, resolved_augmentation, weights_summary, run_dir, batch_size,
            torch_dtype, augmentation_model_id,
        )

    # ⑨ 训练参数 + vendored 子进程
    training_args = resolve_training_args(
        spec.training,
        geometry,
        model_id=resolved_init["train_path"],
        output_dir=run_dir / "train_output",
        training_data_paths=arrow_paths,
        smoke=smoke,
    )
    train_project_root = _locate_project_root(project_root)
    if smoke:
        logger.info("烟测模式：max_steps 压到 1，产物 status=smoke（解析器永不选中）")
    # 设备收口：SYS_DEVICE（唯一事实源）→ 子进程 CUDA_VISIBLE_DEVICES，
    # pinning 摘要随 manifest 落盘（物理卡号可追溯，子进程内重编号为 cuda:0）
    train_env, device_pinning = _device_pinning_env()
    checkpoint_dir = _run_vendored_training(training_args, train_project_root, env=train_env)

    # ⑩ 注册（manifest 最后原子落盘 = 提交点）
    model_files = _model_files(checkpoint_dir)
    if not model_files:
        raise FileNotFoundError(f"checkpoint 下没有权重文件: {checkpoint_dir}")
    digest = sha256_file(model_files[0])

    training_info = {}
    info_path = checkpoint_dir / "training_info.json"
    if info_path.exists():
        with open(info_path, "r", encoding="utf-8") as fp:
            training_info = json.load(fp)

    artifact_rel = checkpoint_dir.relative_to(run_dir)
    manifest = WeightManifest(
        algo=namespace,
        run_id=run_dir.name,
        identity=identity,
        config_snapshot={
            "namespace": spec.namespace,
            "init_model_id": spec.init_model_id,
            "augmentation_model_id": augmentation_model_id,
            "method": spec.method,
            "retrieval_config": retrieval_config_snapshot(spec.retrieval_config),
            "geometry": geometry.as_dict(),
            "training": dict(spec.training),
            "data_dir": spec.data_dir,
        },
        data_identity={
            "arrows": [
                {
                    "path": str(p.relative_to(run_dir)) if spec.data_dir is None else str(p),
                    "n_samples": m.get("n_samples"),
                    "sample_length": m.get("sample_length"),
                }
                for p, m in zip(arrow_paths, data_metas)
            ],
            "meta": data_metas,
        },
        train_meta={
            "origin": "train_chronos",
            "smoke": smoke,
            "device_pinning": device_pinning,
            "vendored_training_info": training_info,
            "subprocess_command": [
                str(train_project_root / "chronos_training" / "train.py")
            ],
        },
        artifact=str(artifact_rel),
        status=SMOKE if smoke else FINAL,
        sha256=digest,
    )
    write_manifest(run_dir, manifest)
    logger.info(
        f"微调 run 已注册: {run_dir} (status={manifest.status}, sha256={digest[:12]}…)"
    )

    reference = f"registry:{namespace}/{run_dir.name}"
    n_samples = sum(m.get("n_samples") or 0 for m in data_metas)
    return {
        "reused": False,
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "namespace": namespace,
        "reference": reference,
        "identity_fingerprint": manifest.identity_fp(),
        "status": manifest.status,
        "n_samples": n_samples,
    }
