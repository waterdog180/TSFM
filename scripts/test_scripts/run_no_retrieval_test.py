# scripts/test_scripts/run_no_retrieval_test.py
"""
run_no_retrieval_test.py —— no_retrieval 单元实验冒烟测试入口（test_scripts）
=============================================================================

【功能边界】
  做：以"最小可行规模"走通 src 的完整实验闭环，验证项目代码可运行：
        ① 配置读取（config.loader.load_experiment_configs 读 yaml →
           list[UnitConfig]）
        ② 结果路径锚定（yaml 内相对路径统一解析为仓库根绝对路径，
           消除调用目录对 result 落盘位置的影响）
        ③ 系统参数构造（SystemConfig 代码内构造——不进 yaml，与 unit
           加载管线分离，见 config/system_config.py）
        ④ 批量执行（ExperimentManager.run：skip 判重 → 数据/pipeline 资源
           缓存（统一资源管理，懒加载）→ run_unit 三阶段测试闭环 →
           append_result 追加写入）
        结果文件为 JSON 列表，每条记录含全量 UnitConfig 身份牌快照、
        聚合指标与逐切片明细（result/store.py 存储形态）。
  不做：
      - src 内任何逻辑（本脚本是纯编排入口，只调用各子包对外接口）；
      - 检索算法的覆盖（只走 no_retrieval 基线；random_retrieval /
        naive_raf 的嵌入与 GPU 检索链路不在本测试范围）；
      - 环境搭建与依赖安装（按 NOTE 协议纯文字开发，运行与验收由
        用户手动执行）；测试依赖 torch / transformers / datasets /
        scikit-learn / pyyaml，由用户环境自备。

【核心函数】
  main()                          入口：argparse 参数 → 四步闭环编排
  _repo_root()                    仓库根定位（scripts/test_scripts/ 向上两级）
  _resolve_local(path)            相对路径 → 锚定仓库根的绝对路径

【接口】
  1. config：load_experiment_configs(path) -> list[UnitConfig]（顺序即
     执行顺序）；SystemConfig(chronos_device, lib_build_batch_size)；
  2. experiment：ExperimentManager(configs, system_config).run(skip=True)；
  3. 其余子包（data / retrieval / models / result）均经 manager 与
     run_unit 间接消费，本脚本不直接触碰（单一入口原则的示范用法）。

【要点提示】
  - sys.path 注入必须在 import src 之前：本目录不是包，脚本以
    "python scripts/test_scripts/run_no_retrieval_test.py" 从仓库根或
    任意目录调用，src 的绝对导入（from rag_tsfm.xxx import ...）依赖
    仓库根在 sys.path 中；
  - 结果路径锚定发生在配置读取之后、manager 执行之前：改写的是
    unit_config.result_path 的解析结果（脚本侧编排，不改 src 语义），
    路径形态随身份牌快照进入 result 记录——重复运行判重（manager
    skip）依赖快照全等，故锚定规则必须确定性（同 config 同根）；
  - 判重默认开启（skip=True）：同配置重复运行直接跳过，不产生重复
    记录；强制重跑用 --force-rerun（run(skip=False)），追加新记录；
  - 日志：run_unit / manager 使用 logging 模块输出过程信息，入口处
    basicConfig 统一初始化（INFO 级，含时间戳），无需额外配置文件。
"""

import argparse
import logging
import sys
from pathlib import Path

# --- 仓库根定位与 sys.path 注入（先于任何 src 导入）------------------------
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rag_tsfm.config import SystemConfig, load_experiment_configs          # noqa: E402
from rag_tsfm.experiment.manager import ExperimentManager                  # noqa: E402

logger = logging.getLogger("test_scripts.run_no_retrieval_test")

DEFAULT_CONFIG = "configs/test_configs/no_retrieval_smoke.yaml"


def _repo_root() -> Path:
    """仓库根（本脚本位于 <root>/scripts/test_scripts/，向上两级）。"""
    return _REPO_ROOT


def _resolve_local(path_str: str) -> Path:
    """相对路径 → 锚定仓库根的绝对路径；绝对路径原样返回。"""
    path = Path(path_str)
    return path if path.is_absolute() else (_REPO_ROOT / path)


def main() -> None:
    """冒烟测试四步闭环（详见模块头【功能边界】）。"""
    parser = argparse.ArgumentParser(
        description="no_retrieval 单元实验冒烟测试：配置读取 → manager 批量执行"
                    " → result 保存",
    )
    parser.add_argument(
        "--config", default=DEFAULT_CONFIG,
        help=f"单元实验 yaml 配置（相对路径锚定仓库根）；默认 {DEFAULT_CONFIG}",
    )
    parser.add_argument(
        "--device", default="cuda",
        help="Chronos 推理设备（SystemConfig.chronos_device）；无 GPU 环境传 cpu",
    )
    parser.add_argument(
        "--lib-build-batch-size", type=int, default=256,
        help="建库嵌入微批（SystemConfig.lib_build_batch_size）；no_retrieval"
             " 不消费，仅随系统参数声明",
    )
    parser.add_argument(
        "--force-rerun", action="store_true",
        help="关闭 manager 判重（run(skip=False)），强制重跑并追加新记录",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # --- ① 配置读取 ------------------------------------------------------------
    config_path = _resolve_local(args.config)
    configs = load_experiment_configs(config_path)
    logger.info(f"① 配置读取完成: {config_path}（{len(configs)} 个单元）")

    # --- ② 结果路径锚定（相对路径 → 仓库根绝对路径）----------------------------
    for unit in configs:
        unit.result_path = str(_resolve_local(unit.result_path))
        logger.info(f"② 结果落盘目标: {unit.result_path}")

    # --- ③ 系统参数构造（代码内构造，不进 yaml）---------------------------------
    system_config = SystemConfig(
        chronos_device=args.device,
        lib_build_batch_size=args.lib_build_batch_size,
    )
    logger.info(
        f"③ 系统参数: chronos_device={system_config.chronos_device}, "
        f"lib_build_batch_size={system_config.lib_build_batch_size}"
    )

    # --- ④ 批量执行（manager：判重 → pipeline 加载缓存 → run_unit → 追加写入）--
    manager = ExperimentManager(configs, system_config)
    manager.run(skip=not args.force_rerun)
    logger.info("④ 冒烟测试结束：结果与逐切片明细见上方落盘目标（JSON 列表）")


if __name__ == "__main__":
    main()
