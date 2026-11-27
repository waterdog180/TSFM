# src/models/loader.py
"""
loader.py —— Chronos 推理管线的单一消费面（薄封装）
====================================================

【功能边界】
  做：实验域取得 ChronosPipeline 的唯一入口——接驳 vendored 冻结代码的
      导入（SYS_DEVICE 兼容垫片）、设备单点注入并执行 from_pretrained。
  不做：
      - 任何算法级改动（vendored 代码冻结，文件内部零改动）；
      - 采样参数的注入（num_samples/temperature/top_k/top_p/种子属 ChronosConfig
        实验变量，经 pipeline.predict 方法参数传入，不进入 vendor 层）；
      - pipeline 的生命周期管理（manager 持缓存字典，避免重复加载）。

【核心函数】
  load_pipeline(chronos_config, system_config)   唯一对外接口：加载推理管线

【接口】
  1. ChronosConfig（src.config，已实现）：model_id + torch_dtype（加载精度，
     影响实验结果 → UnitConfig 域身份参数）；
  2. SystemConfig（src.config，已实现基础版）：chronos_device（Chronos_Device
     专属设备字段——设备管理按消费方分设字段，与种子分离同哲学；batch 类
     资源参数不在加载期，建库批经 run_unit → 工厂下发）；
  3. vendored chronos_local.ChronosPipeline（vendor/chronos/，冻结）：
     from_pretrained / predict / embed 三方法为全部合法消费面。

【要点提示】（方案 A：Chronos_Device 单设备注入 + fail-loud 守卫）
  - **加载段传参、运算段全局注入**：from_pretrained 的 device_map 直接取
    chronos_device（加载段纯传参）；vendored 方法体内的张量搬迁读模块全局
    SYS_DEVICE，加载时把 chronos_device 写入该全局（幂等重绑，效果等同传参）；
  - **SYS_DEVICE 兼容垫片**：vendored 文件唯一的项目内依赖是
    `from RAG_TSFM.config_util import SYS_DEVICE`（设备参数化的产物，文件
    内部零改动的前提）。本 loader 以内存垫片模块提供该名字，使原有 import
    原样解析；
  - **fail-loud 守卫**：模块全局进程级共享，同进程第二次加载若用了不同
    chronos_device → 加载期直接报错（多设备并存会互相污染——把隐式坑变成
    显式错误）。取舍：不支持一次运行多设备（现实单 SystemConfig 单设备）；
    未来确需多设备时升级为"每设备独立模块实例"方案，本注入点不白写；
  - **消费面不变**：run_unit / naive_raf / manager 零逻辑改动；训练引擎
    设备中性不受影响；vendored 文件零改动，"predict 与官方逐字一致"的
    冻结声明保持成立；
  - **禁止升级**：vendored 代码禁止升级（上游 v2.x 结构断裂，升级即破坏
    论文复现口径），底本与冻结声明见 vendor/chronos/README.md。
"""

import logging
import sys
import types
from pathlib import Path
from typing import Optional

from rag_tsfm.config import ChronosConfig, SystemConfig

logger = logging.getLogger(__name__)

# vendored 目录定位：仓库根（src/ 的上一级）与 src/ 平级的 vendor/chronos/
_REPO_ROOT = Path(__file__).resolve().parents[3]
_VENDOR_ROOT = _REPO_ROOT / "vendor" / "chronos"

# vendored 模块全局 SYS_DEVICE 当前绑定的设备（进程级状态，fail-loud 守卫依据）
_BOUND_DEVICE: Optional[str] = None


def _ensure_vendor_on_path() -> None:
    """把 vendor/chronos/ 挂上 sys.path（chronos_local 为平铺单文件模块）。"""
    if str(_VENDOR_ROOT) not in sys.path:
        sys.path.insert(0, str(_VENDOR_ROOT))


def _install_device_bridge(device: str) -> None:
    """SYS_DEVICE 兼容垫片 + 单设备 fail-loud 守卫。

    1) 守卫先行：模块全局进程级共享，已绑定设备与本次 chronos_device 不一致
       → 直接报错（把多设备并存的隐式污染变成加载期显式错误）；
    2) 注册内存模块 RAG_TSFM.config_util（含 SYS_DEVICE 属性），使 vendored
       文件的原有 import 原样解析，无需改动 vendored 文件；
    3) 若 chronos_local 已导入，同步重绑其模块级 SYS_DEVICE（from-import 是
       值拷贝，重绑即生效）。
    """
    global _BOUND_DEVICE
    if _BOUND_DEVICE is not None and device != _BOUND_DEVICE:
        raise RuntimeError(
            f"同一进程内检测到不同 chronos_device：已绑定 {_BOUND_DEVICE}，"
            f"本次 {device}。vendored chronos_local 的 SYS_DEVICE 是进程级"
            f"模块全局，不支持一次运行多设备；如确需多设备，升级为"
            f"'每设备独立模块实例'方案（见本文件头要点提示）"
        )

    bridge = sys.modules.get("RAG_TSFM.config_util")
    if bridge is None:
        package = types.ModuleType("RAG_TSFM")
        package.__path__ = []          # 命名空间式空包，阻止路径搜索
        bridge = types.ModuleType("RAG_TSFM.config_util")
        bridge.SYS_DEVICE = device
        sys.modules["RAG_TSFM"] = package
        sys.modules["RAG_TSFM.config_util"] = bridge
        logger.info(f"SYS_DEVICE 兼容垫片已注册: {device}")
    else:
        bridge.SYS_DEVICE = device

    local = sys.modules.get("chronos_local")
    if local is not None:
        local.SYS_DEVICE = device

    _BOUND_DEVICE = device


def load_pipeline(chronos_config: ChronosConfig, system_config: SystemConfig):
    """加载 Chronos 推理管线（实验域取得 pipeline 的唯一入口）。

    加载段纯传参：device_map = system_config.chronos_device（系统资源参数，
    不影响实验结果）；torch_dtype 从 ChronosConfig 下发（加载精度，影响
    实验结果，随单元身份走）。运算段注入：chronos_device 写入 vendored
    模块全局 SYS_DEVICE（vendored 方法体调用时读该全局完成张量搬迁，
    效果等同传参）。采样参数不在此层——经 pipeline.predict 方法参数传入。
    返回 vendored ChronosPipeline 实例（predict / embed 为合法消费面）。
    """
    device = system_config.chronos_device
    _ensure_vendor_on_path()
    _install_device_bridge(device)

    import chronos_local   # vendored 冻结代码（延迟导入：垫片须先就位）

    # 运算段全局注入：重绑 vendored 模块全局（幂等；vendored 方法体调用时读取）
    chronos_local.SYS_DEVICE = device

    logger.info(
        f"Chronos pipeline 加载: model_id={chronos_config.model_id}, "
        f"chronos_device={device}, dtype={chronos_config.torch_dtype}"
    )
    return chronos_local.ChronosPipeline.from_pretrained(
        chronos_config.model_id,
        device_map=device,
        torch_dtype=chronos_config.torch_dtype,
    )
