# src/rag_tsfm/models/loader.py
"""
loader.py —— Chronos 推理管线的单一消费面（纯函数薄封装）
==========================================================

【功能边界】
  做：实验域取得 ChronosPipeline 的唯一入口——接驳 vendored 冻结代码的导入
      （vendor 路径挂载）、设备显式传参并执行 from_pretrained。
  不做：
      - 任何算法级改动（vendored 数值语义冻结，仅设备管道适配——见
        vendor/chronos/README.md 冻结边界修订节 2026-11-27）；
      - 采样参数的注入（num_samples/temperature/top_k/top_p/种子属 ChronosConfig
        实验变量，经 pipeline.predict 方法参数传入，不进入 vendor 层）；
      - pipeline 的生命周期管理（多卡拓扑下由 manager 的 worker 进程持
        本地缓存，见 manager 文件头"执行拓扑"）。

【核心函数】
  load_pipeline(chronos_config, device)   唯一对外接口：加载推理管线（纯函数）

【接口】
  1. ChronosConfig（src.config）：model_id + torch_dtype（加载精度，影响
     实验结果 → UnitConfig 域身份参数）；
  2. device: str——目标设备显式传参（执行资源，不影响实验结果，不进身份牌）。
     多卡拓扑下每个 worker 进程绑定一个设备（进程内单设备），本参数由
     manager 的 worker 侧下发；
  3. vendored chronos_local.ChronosPipeline（vendor/chronos/）：from_pretrained /
     predict / embed 三方法为全部合法消费面。

【要点提示】（设备参数化决断 2026-11-27，取代原方案 A）
  - **设备是 pipeline 实例的显式属性**：from_pretrained 的 device_map 直取
    device（权重落位）；vendored 方法体的张量搬迁读实例设备
    （ChronosModel.device / tokenizer.device，前者为 device_map 落定后的
    HF 模型设备，后者由 ChronosPipeline.__post_init__ 同步）；
  - **原 SYS_DEVICE 机制全部废除**：进程级模块全局 + 内存垫片模块
    （伪造 RAG_TSFM.config_util import）+ 同进程单设备 fail-loud 守卫——
    设备从"环境隐式全局"变为"实例显式属性"，多设备并存的实现边界上移到
    编排层（每设备一个 worker 进程，见 manager）；
  - **vendored 目录定位三态化（真机教训 2026-11-27）**：固定层数推算在
    子包层级变更后静默指向 src/，spawn worker 内 chronos_local import
    失败——改为 ①已可导入不干预 / ②向上探测 vendor/chronos 挂载 /
    ③fail-loud 的三态逻辑，向后兼容全部历史布局形态；
  - **数值语义冻结不变**：本层与 vendored 的全部改动均为设备管道适配，不改
    任何计算顺序（验收 = 单卡同单元改前改后逐位一致，见 vendor README）；
  - 消费面不变：run_unit / naive_raf / manager 零逻辑改动；训练引擎设备
    中性不受影响；
  - 禁止升级：vendored 代码禁止升级（上游 v2.x 结构断裂，升级即破坏论文
    复现口径），底本与冻结声明见 vendor/chronos/README.md。
"""

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Optional

from rag_tsfm.config import ChronosConfig
from rag_tsfm.models import registry

logger = logging.getLogger(__name__)


def _locate_vendor_dir() -> Optional[Path]:
    """向上探测 vendor/chronos/ 目录（锚 = chronos_local.py 存在）。

    布局演进鲁棒（真机教训 2026-11-27）：旧实现按固定层数 parents[2] 推算
    仓库根——子包层级变更（子包移入 src/rag_tsfm/ 后 loader.py 加深一层）
    使其静默指向 src/ 而非仓库根，chronos_local 的 import 随之失败。向上
    探测以 vendor/chronos/chronos_local.py 的存在为锚，对任意目录深度均
    正确。找不到返回 None（不在此处 raise——chronos_local 可能已由其它
    sys.path 形态覆盖，判定推迟到 _ensure_vendor_on_path 的三态逻辑）。
    """
    probe = Path(__file__).resolve().parent
    for _ in range(8):
        candidate = probe / "vendor" / "chronos"
        if (candidate / "chronos_local.py").exists():
            return candidate
        if probe == probe.parent:  # 文件系统根
            break
        probe = probe.parent
    return None


_VENDOR_DIR = _locate_vendor_dir()


def _ensure_vendor_on_path() -> None:
    """chronos_local 可导入性保障（三态，向后兼容全部历史布局形态）：

    ① chronos_local 已可导入（find_spec 命中——例如历史平铺副本位于任一
       sys.path 目录的形态）→ 不干预；
    ② vendor/chronos/ 在 loader.py 的任一上级目录（探测命中）→ 挂上
       sys.path；
    ③ 都不行 → 不在此处报错，交由 import 语句本身 fail-loud（错误信息
       直接指向 import 点，配合本注释可定位）。
    """
    if importlib.util.find_spec("chronos_local") is not None:
        return
    if _VENDOR_DIR is not None and str(_VENDOR_DIR) not in sys.path:
        sys.path.insert(0, str(_VENDOR_DIR))
        logger.debug(f"vendor/chronos 已挂上 sys.path: {_VENDOR_DIR}")


def load_pipeline(chronos_config: ChronosConfig, device: str,
                  weights_root: str = "checkpoints"):
    """加载 Chronos 推理管线（实验域取得 pipeline 的唯一入口；纯函数）。

    device 显式传参（执行资源，不影响实验结果）：device_map 直传
    from_pretrained（权重落位）；vendored 方法体的张量搬迁经实例设备完成
    （__post_init__ 把 model.device 同步到 tokenizer）。torch_dtype 从
    ChronosConfig 下发（加载精度，影响实验结果，随单元身份走）。采样参数
    不在此层——经 pipeline.predict 方法参数传入。返回 vendored
    ChronosPipeline 实例（predict / embed 为合法消费面）。

    【registry 分支（决断 2026-12-03）】model_id = "registry:<base>|<rel>"
    时：先按 base 加载基底管线，再从 weights_root 读取微调 checkpoint 并
    strict-load 覆盖权重（dtype 对齐 ChronosConfig.torch_dtype；meta 内嵌
    base 与引用串一致性校验 fail-loud——跨基底权重不可加载）。vendor
    冻结不动——钩子在本层。weights_root 为执行存储资源（与检索算法
    checkpoints_root 同约定，相对路径按进程 CWD 解析）。"""
    _ensure_vendor_on_path()

    import chronos_local   # vendored 冻结代码（延迟导入：vendor 路径须先就位）

    if registry.is_registry_model_id(chronos_config.model_id):
        resolved = registry.resolve_finetune_weights(
            chronos_config.model_id, weights_root)
        pipeline = chronos_local.ChronosPipeline.from_pretrained(
            resolved["base_model_id"],
            device_map=device,
            torch_dtype=chronos_config.torch_dtype,
        )
        from rag_tsfm.training.chronos_adapt.store import load_finetune_state
        loaded = load_finetune_state(weights_root, resolved["rel_path"])
        target_dtype = next(pipeline.model.parameters()).dtype
        state = {k: v.to(target_dtype) for k, v in loaded["state_dict"].items()}
        pipeline.model.model.load_state_dict(state, strict=True)
        logger.info(
            f"微调权重已覆盖: '{resolved['rel_path']}' "
            f"(base={resolved['base_model_id']}, dtype={target_dtype}, "
            f"best_epoch={loaded['meta'].get('selection', {}).get('best_epoch')})")
        return pipeline

    logger.info(
        f"Chronos pipeline 加载: model_id={chronos_config.model_id}, "
        f"device={device}, dtype={chronos_config.torch_dtype}"
    )
    return chronos_local.ChronosPipeline.from_pretrained(
        chronos_config.model_id,
        device_map=device,
        torch_dtype=chronos_config.torch_dtype,
    )
