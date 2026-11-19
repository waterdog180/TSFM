"""system_configs.py — 运行设备的机器级配置（全项目唯一设备事实源）。

设计约定（共用服务器单卡运行）：
- SYS_DEVICE 是本项目所有 GPU 计算的唯一设备事实源：RAG_TSFM 内所有
  张量搬运 / 模型加载 / 检索缓存上传都从这里 import 设备名，禁止各自
  硬编码或使用裸 "cuda" / .cuda()（无索引 = 落 0 号卡，在共用服务器上
  会踩到别人的卡）。
- 训练子进程（vendored chronos_training/train.py，自身不 pin 设备）
  同样由本常量收口：training.chronos.run 在子进程出生时把本常量解析成
  物理卡号，注入 CUDA_VISIBLE_DEVICES（见 run.py::_device_pinning_env）
  ——运维无需在 shell 里手工 export，程序自身完成"钉死单卡、严格不
  扩散到其它卡"。
- 换卡 = 改下面这一行；设备存在性 / 剩余显存在各计算阶段入口由
  validate_sys_device 做 fail-loud 把关（满卡拒绝启动，而不是跑到
  一半 OOM）。
"""


SYS_DEVICE = "cuda:6"


def parse_device_index(device: str = SYS_DEVICE) -> int | None:
    """解析设备串的物理 GPU 索引。

    "cuda:6" → 1；"cuda" / "cuda:6" → 0；"cpu" → None。
    其它取值直接 ValueError（fail-loud：设备串是机器级配置，写错必须
    当场炸，而不是静默落到别的卡上）。
    """
    if device == "cpu":
        return None
    if not device.startswith("cuda"):
        raise ValueError(
            f"SYS_DEVICE 取值无法解析: {device!r}（应为 'cuda:N' 或 'cpu'）"
        )
    suffix = device[len("cuda"):].lstrip(":")
    if suffix == "":
        return 0
    try:
        return int(suffix)
    except ValueError as e:
        raise ValueError(f"SYS_DEVICE 的卡号不是整数: {device!r}") from e


def validate_sys_device(min_free_mb: float = 4096.0, device: str = SYS_DEVICE) -> None:
    """启动前 fail-loud 校验：设备存在 + 剩余显存 ≥ min_free_mb。

    torch 延迟到函数体 import——本模块保持 torch-free（config_loader /
    spec 校验等轻量路径模块级引用本模块，不能被 torch 拖重）。
    共用服务器上该卡被其它进程占满时，与其跑到一半 OOM，不如在入口
    拒绝启动。显存口径 = torch.cuda.mem_get_info 的 free 部分。
    """
    import torch

    if device == "cpu":
        return
    index = parse_device_index(device)
    if not torch.cuda.is_available():
        raise RuntimeError(f"SYS_DEVICE={device!r} 但本机 CUDA 不可用")
    count = torch.cuda.device_count()
    if index >= count:
        raise RuntimeError(
            f"SYS_DEVICE={device!r} 指向不存在的卡（本进程可见 {count} 张）"
        )
    free_bytes, _total_bytes = torch.cuda.mem_get_info(device=index)
    free_mb = free_bytes / (1024**2)
    if free_mb < min_free_mb:
        raise RuntimeError(
            f"SYS_DEVICE={device!r} 剩余显存不足: free={free_mb:.0f} MiB"
            f" < 下限 {min_free_mb:.0f} MiB（共用卡被其它进程占用？）"
            f"——拒绝启动；换卡请修改 system_configs.SYS_DEVICE"
        )
