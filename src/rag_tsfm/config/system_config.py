# src/rag_tsfm/config/system_config.py
"""
system_config.py —— SystemConfig（系统参数）
=============================================

【要点提示】
  - 系统参数不影响实验结果，负责平衡性能与物理设备限制（GPU 空闲状态与
    内存、显存大小等）——与 UnitConfig 的二分红线：本类字段不得包含
    影响实验结果的内容；
  - **与 UnitConfig 不走同一加载管线**：SystemConfig 不进
    yaml，由使用方在代码内构造（如批量实验入口处随 manager 传入）；
    unit 走 yaml（loader.load_experiment_configs），system 走代码——
    两者的变更节奏与审计口径不同。

【设备字段口径（多卡执行拓扑决断 2026-11-27）】
  - devices（多设备列表）是设备声明的首选形态：manager 为列表内每个设备
    启动一个 worker 进程（spawn，每进程绑定单设备，见 manager 文件头
    "执行拓扑"）；
  - chronos_device（单设备字符串）保留为向后兼容字段：devices=None 时取
    [chronos_device]——既有脚本的单设备构造（SystemConfig(chronos_device=...)
    ）零改动继续可用；长度 1 的 devices 与单设备形态走同一 executor 代码
    路径（串行 = workers=1 的特例，不单独维护第二条路径）；
  - **设备是执行资源，不是实验变量**：devices / chronos_device 均不进
    UnitConfig 身份牌，devices 增减不影响判重与历史结果（bf16 跨卡数值
    差异属已知容差，同设备重跑才承诺逐位一致）。
"""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class SystemConfig:
    chronos_device: str = "cuda"       # Chronos_Device：单设备兼容字段（devices=None
                                       #   时的唯一设备；worker 内部视图会被改写为
                                       #   本 worker 绑定设备）。设备管理按消费方
                                       #   分设字段，与种子分离同哲学——当前唯一
                                       #   模型消费者为 Chronos，未来第二个独立
                                       #   模型出现再分设
    devices: Optional[List[str]] = None  # 多设备列表（多卡执行拓扑首选形态；
                                       #   None → [chronos_device] 向后兼容）。
                                       #   每元素一个 worker 进程（spawn）；manager
                                       #   启动期 fail-loud 校验存在性与去重；
                                       #   跨卡过滤建议用 CUDA_VISIBLE_DEVICES
    lib_build_batch_size: int = 256    # 建库嵌入前向微批（run_unit → factory → 算法
                                       #   建库阶段消费）。检索打分块大小不消费本
                                       #   参数——由显存预算推导，见
                                       #   naive_raf.SCORE_BUDGET_BYTES（决断
                                       #   2026-11-21：打分块粒度与建库前向微批
                                       #   是两件事）
    # 滞后：其余资源口径按需增补；不得包含影响实验结果的字段（二分红线）
