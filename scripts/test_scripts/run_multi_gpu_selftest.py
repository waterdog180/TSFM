# scripts/test_scripts/run_multi_gpu_selftest.py
"""
run_multi_gpu_selftest.py —— 多卡设备管理重构的分阶段实测自检
==============================================================

【功能边界】
  做：对"多卡执行拓扑与设备管理重构"（决断 2026-11-27）的三个层面做
      实际运行的分阶段验证：
        A 存储层（零第三方依赖）：store 的 flock 并发追加完整性 / 批量
          判重与逐条判重等价性 / 保守语义 / 读写互斥（reader 在 writer
          持续追加下永不读到损坏 JSON）；
        B 设备解析（需 torch）：SystemConfig.devices 的兼容回退 / 去重
          fail-loud / 越界 fail-loud / 合法列表通过；
        C 微型端到端（需 torch + HF 模型缓存 + 数据集缓存）：4 个
          no_retrieval 微型单元经真实 ExperimentManager 拓扑跑
          "单 worker 串行 leg vs 双 worker 并行 leg"的逐位对拍
          （metrics + slice_results 全等）+ 续跑幂等验证。
  不做：
      - 论文口径单元的复现验证（那是 run_paper_repro 的职责）；
      - naive_raf 检索链路验证（no_retrieval 空操作，Stage C 只验证
        编排/落盘/复现语义，不触发建库嵌入）；
      - worker 死亡注入的自动化（kill -9 手动模拟，见文末提示）。

【核心函数】
  stage_a_store()           A：存储层并发与判重实测（stdlib，秒级）
  stage_b_devices()         B：设备解析 fail-loud 实测（需 torch）
  stage_c_end_to_end()      C：串行/并行逐位对拍 + 续跑幂等（需模型/数据）
  _build_mini_units()       Stage C 微型单元构造（no_retrieval，max_test=4）

【接口 —— 消费面】
  1. rag_tsfm.result：append_result / find_duplicate / filter_duplicates
     （Stage A 的被测对象；flock 消费方式与 manager worker 一致）；
  2. rag_tsfm.config：SystemConfig / UnitConfig 四分段（Stage B/C）；
  3. ExperimentManager(configs, system_config).run(skip)（Stage C 的被测
     对象——真实 spawn worker 拓扑，无任何 mock）；
  4. 数据集默认 ETTh（autogluon/chronos_datasets_extra，freq="H"，与
     run_baseline_comparison 的 B1 常量同源——freq 口径必须与数据真实
     频率一致，加载期 fail-loud 校验会拦截错误值）。

【要点提示】
  - Stage A 在无 torch 环境可独立运行（store 链路纯标准库）——沙箱/CI
    友好；Stage B/C 需要 torch（B）与模型/数据缓存（C）；
  - Stage C 的逐位对拍前提：两 leg 使用相同 dtype 与**同型号 GPU**（同机
    双卡）；跨不同型号 GPU 不承诺逐位一致（bf16/fp32 kernel 差异属已知
    容差）——对拍失败时先核对设备型号再怀疑编排层；
  - Stage C 两 leg 使用不同 result_path（结果文件隔离，判重不串扰）；
    record 匹配按 config 快照剔除 result_path 后全等（完成顺序在并行 leg
    中不确定，不能按记录下标配对）；
  - dtype 默认 float32（CPU/GPU 通用、无 bf16 支持问题）；GPU 上改
    bfloat16 与生产口径一致，逐位对拍同样成立（同 dtype 同设备）；
  - 续跑幂等验证：串行 leg 完成后对同一结果文件重跑（skip=True），
    断言记录数不变（判重预筛全命中 → 不启动 worker、零追加）；
  - 退出码：全部请求阶段 PASS → 0；任一 FAIL → 1（CI 友好）。
"""

import argparse
import json
import logging
import multiprocessing
import sys
import time
from pathlib import Path

# --- 仓库根定位与 sys.path 注入（先于任何 src 导入；可编辑安装后仅为兜底）--
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
try:
    import rag_tsfm  # noqa: F401   # 可编辑安装环境：直接解析
except ModuleNotFoundError:
    _SRC = str(_REPO_ROOT / "src")
    if _SRC not in sys.path:
        sys.path.insert(0, _SRC)

from rag_tsfm.result import append_result, filter_duplicates, find_duplicate  # noqa: E402

logger = logging.getLogger("test_scripts.run_multi_gpu_selftest")


# ===========================================================================
# Stage A —— 存储层（零第三方依赖）
# ===========================================================================
def _a_append_worker(result_path: str, proc_id: int, n_records: int) -> None:
    """spawn 子进程目标：模拟多 worker 并发追加（与 manager worker 同一消费
    方式——append_result 的 flock 互斥是被测对象本身）。"""
    for i in range(n_records):
        append_result(
            result_path,
            {
                "config": {"proc": proc_id, "i": i, "tag": f"p{proc_id}-{i}"},
                "metrics": {"m": i + proc_id / 1000.0},
            },
        )


def _a_raw_reader_once(result_path: str) -> int:
    """A4 读侧探针：与 append_result 相同的 flock 协议（LOCK_SH）下对结果
    文件做**裸 json.load**（不经 store 的保守异常兜底）——锁若失效，半写
    状态会被裸解析暴露为 JSONDecodeError。返回记录数。"""
    from rag_tsfm.result.store import _lock_path
    path = Path(result_path)
    if not path.exists():
        return -1  # 尚无文件（writer 未完成首条追加）
    with open(_lock_path(path), "w") as lock_f:
        import fcntl
        fcntl.flock(lock_f, fcntl.LOCK_SH)
        try:
            with open(path, "r", encoding="utf-8") as f:
                records = json.load(f)
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)
    assert isinstance(records, list), "裸解析结果非列表"
    return len(records)


def stage_a_store(workdir: Path) -> bool:
    """A：存储层并发与判重实测。返回 PASS / FAIL。"""
    ok = True
    workdir.mkdir(parents=True, exist_ok=True)

    # --- A1 并发追加完整性：8 进程 × 10 条并发追加同一文件 ------------------
    path_a1 = workdir / "a1_concurrent.json"
    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target=_a_append_worker, args=(str(path_a1), p, 10))
        for p in range(8)
    ]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()
    records = json.loads(path_a1.read_text(encoding="utf-8"))
    a1_ok = len(records) == 80
    if a1_ok:
        snapshots = [r["config"] for r in records]
        flags = filter_duplicates(str(path_a1), snapshots)
        a1_ok = all(flags)  # 80 条身份两两不同 → 全部可判重命中
    logger.info(f"A1 并发追加完整性（8 进程 × 10 条）: {'PASS' if a1_ok else 'FAIL'}"
                f"（记录数={len(records)}/80，逐条判重命中={a1_ok}）")
    ok = ok and a1_ok

    # --- A2 批量判重 = 逐条判重（等价性 + 正确性） ---------------------------
    path_a2 = workdir / "a2_dedup.json"
    snaps = [{"id": k, "pad": "x" * 16} for k in range(6)]
    for k in (1, 3, 4):  # 预写入 #1/#3/#4
        append_result(str(path_a2), {"config": snaps[k], "metrics": {}})
    flags = filter_duplicates(str(path_a2), snaps)
    expected = [k in (1, 3, 4) for k in range(6)]
    equiv = all(
        find_duplicate(str(path_a2), s) == fl
        for s, fl in zip(snaps, flags)
    )
    a2_ok = flags == expected and equiv
    logger.info(f"A2 批量判重=逐条判重: {'PASS' if a2_ok else 'FAIL'}"
                f"（flags={flags}，期望={expected}，逐条等价={equiv}）")
    ok = ok and a2_ok

    # --- A3 保守语义：文件损坏 / 不存在 → 全部 False ------------------------
    path_a3 = workdir / "a3_corrupt.json"
    path_a3.write_text("not-json{{{", encoding="utf-8")
    corrupt = filter_duplicates(str(path_a3), [{"id": 0}])
    missing = filter_duplicates(str(workdir / "a3_missing.json"), [{"id": 0}])
    a3_ok = corrupt == [False] and missing == [False]
    logger.info(f"A3 保守语义（损坏/缺失 → 全 False）: {'PASS' if a3_ok else 'FAIL'}")
    ok = ok and a3_ok

    # --- A4 读写互斥：writer 持续追加，reader 裸解析永不失败 ------------------
    path_a4 = workdir / "a4_readwrite.json"
    t0 = time.monotonic()
    ctx2 = multiprocessing.get_context("spawn")
    writer = ctx2.Process(
        target=_a_append_worker, args=(str(path_a4), 99, 50)
    )
    writer.start()
    reads = 0
    attempts = 0
    a4_ok = True
    while writer.is_alive() or reads < 3:
        attempts += 1
        if attempts > 20000 or time.monotonic() - t0 > 30:
            break  # 防御性上限（writer 提前失败时的出口）
        n = _a_raw_reader_once(str(path_a4))
        if n >= 0:
            reads += 1
        else:
            time.sleep(0.002)
    writer.join()
    final = _a_raw_reader_once(str(path_a4))
    a4_ok = (reads > 0) and (final == 50)
    logger.info(f"A4 读写互斥（writer 50 条期间 reader 裸解析 {reads} 次）: "
                f"{'PASS' if a4_ok else 'FAIL'}（终态记录数={final}/50）")
    ok = ok and a4_ok

    return ok


# ===========================================================================
# Stage B —— 设备解析（需 torch）
# ===========================================================================
def stage_b_devices() -> bool:
    """B：SystemConfig.devices 解析与 fail-loud 实测。返回 PASS / FAIL。"""
    import torch
    from rag_tsfm.config import SystemConfig
    from rag_tsfm.experiment.manager import ExperimentManager

    ok = True
    cuda = torch.cuda.is_available()
    n_gpu = torch.cuda.device_count() if cuda else 0
    base = "cuda:0" if cuda else "cpu"
    logger.info(f"B 环境探测: cuda={cuda}, 可见设备数={n_gpu}, base={base}")

    # --- B1 兼容回退：devices=None → [chronos_device] ------------------------
    m = ExperimentManager([], SystemConfig(chronos_device=base))
    b1_ok = m._devices == [base]
    logger.info(f"B1 devices=None 兼容回退: {'PASS' if b1_ok else 'FAIL'}"
                f"（解析={m._devices}）")
    ok = ok and b1_ok

    # --- B2 重复设备 fail-loud ------------------------------------------------
    try:
        ExperimentManager([], SystemConfig(devices=[base, base]))
        b2_ok = False
        logger.info("B2 重复设备 fail-loud: FAIL（未报错）")
    except ValueError:
        b2_ok = True
        logger.info("B2 重复设备 fail-loud: PASS（ValueError 按设计）")
    ok = ok and b2_ok

    # --- B3 越界编号 / 无 CUDA fail-loud --------------------------------------
    probe = ["cuda:0"] if not cuda else [f"cuda:{n_gpu}"]
    try:
        ExperimentManager([], SystemConfig(devices=probe))
        b3_ok = False
        logger.info(f"B3 无效设备 fail-loud: FAIL（{probe} 未报错）")
    except RuntimeError:
        b3_ok = True
        logger.info(f"B3 无效设备 fail-loud: PASS（RuntimeError 按设计，probe={probe}）")
    ok = ok and b3_ok

    # --- B4 合法设备列表通过 --------------------------------------------------
    valid = ["cuda:0", "cuda:1"] if n_gpu >= 2 else [base]
    m = ExperimentManager([], SystemConfig(devices=valid))
    b4_ok = m._devices == valid
    logger.info(f"B4 合法设备列表: {'PASS' if b4_ok else 'FAIL'}（解析={m._devices}）")
    ok = ok and b4_ok

    return ok


# ===========================================================================
# Stage C —— 微型端到端（需 torch + HF 模型缓存 + 数据集缓存）
# ===========================================================================
def _build_mini_units(result_path: str, model_id: str, dtype: str,
                      hf_repo: str, dataset_name: str, freq: str,
                      grid=None):
    """微型 no_retrieval 单元（Stage C 被测负载）：4 个 (C,H) 组合，max_test=4
    （每单元仅 4 个测试切片、predict_batch_size=2 → 秒级）；no_retrieval 不
    触发建库嵌入，只消费 pipeline.predict——验证编排/落盘/复现语义本身。"""
    from rag_tsfm.config import (
        ChronosConfig, DataConfig, EvaluationConfig, RetrievalConfig, UnitConfig,
    )
    from rag_tsfm.data.data_loader import SPLIT_METHOD_SERIES
    from rag_tsfm.retrieval.algorithm.no_retrieval import NO_RETRIEVAL_NAME

    grid = grid or [(100, 24), (100, 48), (200, 24), (200, 48)]
    units = []
    for c_len, h_len in grid:
        units.append(UnitConfig(
            data=DataConfig(
                dataset_name=dataset_name, hf_repo=hf_repo,
                context_length=c_len, prediction_length=h_len, freq=freq,
                split_method=SPLIT_METHOD_SERIES,
                split_ratios=[0.7, 0.1, 0.2], split_seed=2024,
            ),
            chronos=ChronosConfig(model_id=model_id, torch_dtype=dtype),
            retrieval=RetrievalConfig(name=NO_RETRIEVAL_NAME),
            result_path=result_path,
            evaluation=EvaluationConfig(max_test=4, predict_batch_size=2),
        ))
    return units


def _match_key(record: dict) -> str:
    """record 配对键：config 快照剔除 result_path 后的规范 JSON（并行 leg 完
    成顺序不确定，不能按下标配对；result_path 两 leg 不同，必须剔除）。"""
    cfg = {k: v for k, v in record["config"].items() if k != "result_path"}
    return json.dumps(cfg, sort_keys=True, ensure_ascii=False)


def stage_c_end_to_end(workdir: Path, devices: list, model_id: str, dtype: str,
                       hf_repo: str, dataset_name: str, freq: str) -> bool:
    """C：串行 leg（单 worker）vs 并行 leg（多 worker）逐位对拍 + 续跑幂等。
    返回 PASS / FAIL。"""
    from rag_tsfm.config import SystemConfig
    from rag_tsfm.experiment.manager import ExperimentManager

    ok = True
    dev0 = devices[0]
    path_serial = str(workdir / "selftest_serial.json")
    path_par = str(workdir / "selftest_parallel.json")

    units_serial = _build_mini_units(path_serial, model_id, dtype,
                                     hf_repo, dataset_name, freq)
    units_par = _build_mini_units(path_par, model_id, dtype,
                                  hf_repo, dataset_name, freq)

    # --- C1 串行 leg（devices=None → [dev0]，单 worker） ---------------------
    logger.info(f"C1 串行 leg 开始（devices=[{dev0}]，4 个微型单元）")
    ExperimentManager(units_serial, SystemConfig(chronos_device=dev0)).run(skip=False)
    recs_s = json.loads(Path(path_serial).read_text(encoding="utf-8")) \
        if Path(path_serial).exists() else []
    c1_ok = len(recs_s) == len(units_serial)
    logger.info(f"C1 串行 leg: {'PASS' if c1_ok else 'FAIL'}（记录 {len(recs_s)}/4）")
    ok = ok and c1_ok

    # --- C2 并行 leg（devices 列表，spawn worker 拓扑） ----------------------
    if len(devices) < 2:
        logger.warning(f"C2 并行 leg 跳过: 设备数={len(devices)} < 2（无跨卡意义；"
                       f"如需单卡对拍请自担显存）")
    else:
        logger.info(f"C2 并行 leg 开始（devices={devices}，4 个微型单元）")
        ExperimentManager(units_par, SystemConfig(devices=devices)).run(skip=False)
        recs_p = json.loads(Path(path_par).read_text(encoding="utf-8")) \
            if Path(path_par).exists() else []
        c2_count = len(recs_p) == len(units_par)
        logger.info(f"C2 并行 leg 落盘: {'PASS' if c2_count else 'FAIL'}"
                    f"（记录 {len(recs_p)}/4）")
        ok = ok and c2_count

        # --- C3 逐位对拍：metrics 与 slice_results 全等 -----------------------
        # 空集守卫（真机教训 2026-11-27）：前置 leg 记录不全时两 leg 集合
        # 可能"空对空相等"——必须在比较前显式拦截，否则空集相等会伪装成 PASS。
        by_key_s = {_match_key(r): r for r in recs_s}
        by_key_p = {_match_key(r): r for r in recs_p}
        legs_complete = c1_ok and c2_count
        if not legs_complete:
            c3_ok = False
            logger.error(
                f"C3 逐位对拍: FAIL（前置 leg 记录不全——串行 {len(recs_s)}/4，"
                f"并行 {len(recs_p)}/4；对拍无意义，先排查上方前置失败 traceback）"
            )
        else:
            c3_ok = set(by_key_s) == set(by_key_p)
            details = []
            if c3_ok:
                for key in by_key_s:
                    rs, rp = by_key_s[key], by_key_p[key]
                    same = (rs["metrics"] == rp["metrics"]
                            and rs["slice_results"] == rp["slice_results"])
                    details.append((rs["dataset"], rs["config"]["data"]["context_length"],
                                    rs["config"]["data"]["prediction_length"], same))
                    c3_ok = c3_ok and same
            for ds, c, h, same in details:
                logger.info(f"C3 逐位对拍 dataset={ds} C={c} H={h}: "
                            f"{'PASS' if same else 'FAIL'}")
            if not c3_ok and not details:
                logger.error("C3 逐位对拍: FAIL（两 leg config 集合不一致——"
                             "先核对两 leg 单元构造是否一致）")
            logger.info(f"C3 逐位对拍（metrics+slice_results 全等）: "
                        f"{'PASS' if c3_ok else 'FAIL'}——若 FAIL 且两卡非同型号，"
                        f"属已知跨卡容差（对拍以同卡为准），非编排层缺陷")
        ok = ok and c3_ok

    # --- C4 续跑幂等：同一结果文件重跑（skip=True）→ 零追加 -------------------
    # 空集守卫：串行 leg 未产生记录时判重无从命中，幂等验证无意义（真机
    # 教训 2026-11-27：C1 失败后 C4 仍空转重跑并浪费一次数据集加载）。
    if not c1_ok:
        logger.error("C4 续跑幂等: FAIL（串行 leg 未产生记录，验证无意义——"
                     "先排查 C1 失败原因）")
        ok = False
    else:
        ExperimentManager(units_serial, SystemConfig(chronos_device=dev0)).run(skip=True)
        recs_s2 = json.loads(Path(path_serial).read_text(encoding="utf-8"))
        c4_ok = len(recs_s2) == len(recs_s)
        logger.info(f"C4 续跑幂等（重跑判重全命中，零追加）: "
                    f"{'PASS' if c4_ok else 'FAIL'}（记录 {len(recs_s2)}/{len(recs_s)}）")
        ok = ok and c4_ok

    return ok


# ===========================================================================
# 入口
# ===========================================================================
def main() -> int:
    parser = argparse.ArgumentParser(
        description="多卡设备管理重构分阶段实测自检（A 存储 / B 设备解析 / "
                    "C 微型端到端串并行对拍）"
    )
    parser.add_argument(
        "--stages", type=str, default="A,B,C",
        help="要运行的阶段（逗号分隔，子集如 'A' 或 'A,B'）；"
             "A 零依赖可独立运行，B 需 torch，C 需 torch+模型+数据缓存",
    )
    parser.add_argument(
        "--devices", type=str, default="cuda:0,cuda:1",
        help="Stage C 并行 leg 设备列表（逗号分隔）；单卡环境传单设备仅验证拓扑",
    )
    parser.add_argument(
        "--model-id", type=str, default="amazon/chronos-t5-mini",
        help="Stage C 模型（默认 mini：加载快、显存小）",
    )
    parser.add_argument(
        "--dtype", type=str, default="float32",
        help="Stage C 加载精度（默认 float32：CPU/GPU 通用；GPU 上可改 "
             "bfloat16 对齐生产口径）",
    )
    parser.add_argument(
        "--hf-repo", type=str, default="autogluon/chronos_datasets_extra",
        help="Stage C 数据集 HF 仓库（默认 ETTh 所在 extra 仓库，同 B1 常量）",
    )
    parser.add_argument(
        "--dataset-name", type=str, default="ETTh",
        help="Stage C 数据集名（默认 ETTh；freq 必须与数据真实频率一致）",
    )
    parser.add_argument(
        "--freq", type=str, default="H",
        help="Stage C 数据频率（默认 H；加载期 fail-loud 校验会拦截错误值）",
    )
    parser.add_argument(
        "--workdir", type=str, default="",
        help="自检产物目录（默认 results/multi_gpu_selftest/<时间戳>）",
    )
    parser.add_argument(
        "--keep", action="store_true",
        help="保留自检产物（默认 PASS 时清理临时目录）",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    stages = [s.strip().upper() for s in args.stages.split(",") if s.strip()]
    workdir = (
        Path(args.workdir) if args.workdir
        else _REPO_ROOT / "results" / "multi_gpu_selftest" / time.strftime("%Y%m%d_%H%M%S")
    )

    results = {}
    if "A" in stages:
        results["A"] = stage_a_store(workdir)
    if "B" in stages:
        results["B"] = stage_b_devices()
    if "C" in stages:
        results["C"] = stage_c_end_to_end(
            workdir,
            devices=[d.strip() for d in args.devices.split(",") if d.strip()],
            model_id=args.model_id, dtype=args.dtype,
            hf_repo=args.hf_repo, dataset_name=args.dataset_name, freq=args.freq,
        )

    logger.info("=" * 60)
    for name, passed in results.items():
        logger.info(f"Stage {name}: {'PASS' if passed else 'FAIL'}")
    all_ok = all(results.values()) if results else False
    logger.info(f"自检总结: {'全部 PASS' if all_ok else '存在 FAIL'}（产物目录 {workdir}）")

    if all_ok and not args.keep and workdir.exists():
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)
        logger.info(f"PASS → 产物已清理（--keep 可保留）: {workdir}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
