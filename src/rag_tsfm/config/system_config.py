# src/config/system_config.py
"""
system_config.py —— SystemConfig（系统参数；滞后开发）
======================================================

【要点提示】
  - 系统参数不影响实验结果，负责平衡性能与物理设备限制（GPU 空闲状态与
    内存、显存大小等）——与 UnitConfig 的二分红线：本类字段不得包含
    影响实验结果的内容；
  - 当前仅定义下游已消费的两个字段，其余资源口径（推理批大小、显存预算、
    并发度等）按需增补（滞后项）；
  - **与 UnitConfig 不走同一加载管线**：SystemConfig 不进
    yaml，由使用方在代码内构造（如批量实验入口处随 manager 传入）；
    unit 走 yaml（loader.load_experiment_configs），system 走代码——
    两者的变更节奏与审计口径不同。
"""

from dataclasses import dataclass


@dataclass
class SystemConfig:
    chronos_device: str = "cuda"       # Chronos_Device：推理/嵌入设备专属字段（manager经 loader 下发 device_map 并注入 vendored SYS_DEVICE）。设备管理按消费方分设字段，
                                       #   与种子分离同哲学——当前唯一模型消费者为Chronos，未来第二个独立模型出现再分设
                                       #   （不支持一次运行多设备，fail-loud 守卫见 loader）
    lib_build_batch_size: int = 256    # 建库嵌入前向微批（run_unit → factory → 算法建库阶段消费）。检索打分块大小不消费本
                                       #   参数——由显存预算推导，见naive_raf.SCORE_BUDGET_BYTES（决断
                                       #   2026-11-21：打分块粒度与建库前向微批是两件事）
    # 滞后：其余资源口径按需增补；不得包含影响实验结果的字段（二分红线）
