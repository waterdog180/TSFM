# src/rag_tsfm/training/checkpoint_store.py
"""
checkpoint_store.py —— 训练 checkpoint 的分级存储（训练产物 = 模型工件）
========================================================================

【功能边界】
  做：训练产出的 checkpoint（编码器权重 state_dict + 元数据）在分级目录
      下的落盘、加载与落位一致性校验——目录结构参照 result/layout.py 的
      设计精神："目录承载身份、文件名全同、元数据一致性 fail-loud"
      （D6 决断 2026-11-29：参照 result 分级布局建分级文件夹管理）。
  不做：训练过程本身（learned_retriever/train_loop）；网络结构的语义
      校验（网络定义侧职责，见 retrieval/algorithm/cnn/model.py 的
      hparams 快照与各族构造入口——本层不懂网络语义，只管字节与 JSON
      的存取和身份比对）。

【目录结构】
    <checkpoints_root>/<数据集>/<编码器档位>/C<C>_H<H>_seed<训练种子>/
        checkpoint.pt     编码器权重 state_dict（文件名全同）
        meta.json         元数据：TrainingConfig 全量 asdict（训练身份牌）
                          + 编码器结构超参 + 训练曲线 + 选择信息
  分区纪律与 result 同构：路径轴只选稳定、低基数的身份轴（数据集/网络
  族/窗口几何/种子），其余变异轴（标签方法/τ/lr/epochs/gap 等）一律
  留 meta.json 区分——同目录身份碰撞由 save_checkpoint / TrainingManager
  判重预筛的 identity 比对拦截，绝不静默覆盖。
  推理侧（后续 cnn 算法）持**相对逻辑名**（= 分级目录相对路径）引用
  checkpoint：root 是执行存储资源（同 result_path 语义，随身份牌走、
  更换 root 不搬移已有产物），逻辑名跨根移动不受影响。

【一致性口径（fail-loud；演进规则 2026-11-30）】
  - 比对函数 = identity_compatible（meta_identity 快照的两段式演进容忍）：
      · encoder_hparams **逐键精确相等**（网络结构真相——结构漂移零
        容忍，cnn/transformer 各族结构参数尽在其中）；
      · config asdict：**存档键必须是当前身份键的子集且同值**——新增
        字段容忍（历史产物落盘早于字段引入，如 transformer 结构字段
        引入后 cnn 旧产物判等不碰撞）；删字段/改值 = 身份断裂；
  - 兼容通过 → 允许覆盖重写（幂等重训：确定性种子下同身份重训产物应
    一致；curves/时间戳随最新一次训练更新）；
  - 不兼容 → 异常上抛（同目录不同配置 = 身份碰撞——须更换身份轴
    （variant 标签 / train_seed）或显式删除旧目录，不带病覆盖）；
  - meta 缺失/损坏 → 同样 fail-loud（无法证明身份一致的落盘不带病进行）。

【落盘时机（决断 2026-11-29）】训练全程不落盘，最优权重内存驻留，训练
  结束一次性保存——save_checkpoint 是单配置训练的唯一落盘点。

【核心函数】
  checkpoint_rel_path(config)            训练身份 → 分级相对逻辑名
  meta_identity(config, hparams)         身份快照（落盘/判重预筛共用比较口径）
  save_checkpoint(root, config, ...)     落盘（含一致性校验），返回 (路径, 逻辑名)
  read_meta(root, logical_name)          只读元数据（判重预筛专用，不加载权重）
  load_checkpoint(root, logical_name)    按逻辑名加载 → {state_dict, meta}
"""

import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

CHECKPOINT_FILENAME = "checkpoint.pt"   # 权重文件名（全同，身份由目录承载）
META_FILENAME = "meta.json"


def _validate_dir_component(name: str, role: str) -> str:
    """分级目录名合法性校验（镜像 layout.dataset_dir 的最小守卫：
    非空、不含路径分隔符——目录名即身份，不允许携带路径语义）。"""
    name = str(name)
    if not name or "/" in name or "\\" in name:
        raise ValueError(f"非法{role}目录名: {name!r}")
    return name


def checkpoint_rel_path(config) -> str:
    """TrainingConfig → 分级相对逻辑名（目录承载身份，与 result/layout
    的 rel_path 同构；level-1 数据集 / level-2 网络族 / level-3
    窗口几何+训练种子+变体后缀）。其余训练超参（标签方法/τ/lr/epochs/
    gap/channels…）不进路径——变异轴留 meta.json，同目录身份碰撞由
    identity 比对拦截。variant 非空时 leaf 追加 "_<variant>" 后缀
    （决断 2026-11-30：模型变体轮次隔离——大规模形态与首轮小模型
    checkpoint 目录天然分区，判重互不干扰）。"""
    d = config.data
    dataset = _validate_dir_component(d.dataset_name, "数据集")
    encoder = _validate_dir_component(config.encoder, "网络族")
    leaf = f"C{d.context_length}_H{d.prediction_length}_seed{config.train_seed}"
    variant = str(getattr(config, "variant", "") or "")
    if variant:
        leaf += f"_{_validate_dir_component(variant, '模型变体')}"
    return str(Path(dataset) / encoder / leaf)


def _json_norm(v):
    """身份快照 JSON 往返归一化（2026-12-04 真机"同配置重跑判碰撞"修复）。

    meta 落盘经 json 序列化：tuple → list 等容器类型在往返后与内存现算
    的 asdict 不同构（cells=[(50,10),...] 存盘读回变 [[50,10],...]）——
    判重比较前两侧统一归一化，确保与落盘形态同构；值语义不受影响。"""
    return json.loads(json.dumps(v))


def identity_compatible(stored, expected) -> bool:
    """身份演进兼容比对（2026-11-30 决断；save_checkpoint 落盘校验与
    TrainingManager / FinetuneManager 判重预筛共用）。

    两段式：encoder_hparams 逐键精确相等（结构真相——各族结构参数尽在
    其中，漂移零容忍）；config asdict 存档键 ⊆ 当前键且同值（新增字段
    容忍——TrainingConfig 后续为 transformer 族扩充结构字段时，cnn 历史
    产物判等不受影响；删字段/改值仍视为身份断裂）。两侧先做 JSON 往返
    归一化（_json_norm——tuple 容器经落盘后变 list，不归一化则同配置
    重跑必判碰撞，2026-12-04 真机故障）。"""
    stored = _json_norm(stored) if stored else {}
    expected = _json_norm(expected) if expected else {}
    if stored.get("encoder_hparams") != expected.get("encoder_hparams"):
        return False
    sc = stored.get("config") or {}
    ec = expected.get("config") or {}
    return all(k in ec and sc[k] == ec[k] for k in sc)


def meta_identity(config, encoder_hparams: dict) -> dict:
    """目录身份快照：TrainingConfig 全量 asdict + 编码器结构超参。
    落盘一致性校验与 TrainingManager 判重预筛共用的比较对象——两份
    快照全等才视为同身份（结构变化即身份变化，由编码器 hparams 捕获）。"""
    return {"config": asdict(config), "encoder_hparams": dict(encoder_hparams)}


def save_checkpoint(root, config, encoder_hparams: dict, state_dict: dict,
                    curves: dict, selection: dict,
                    identity=None, rel_path=None) -> tuple:
    """checkpoint 落盘（一致性校验后的"新建/幂等覆盖"）。

    返回 (checkpoint 文件 Path, 相对逻辑名)。身份校验口径见模块头：
    meta 身份兼容 → 覆盖（幂等重训）；兼容性无法证明 → 异常上抛。
    curves / selection 随最新一次训练更新（它们是训练过程的观察记录，
    不参与身份判定——身份只由 TrainingConfig + 编码器结构决定）。
    identity / rel_path 透传参数（2026-12-03 扩展，chronos_adapt 微调
    存储复用本函数的碰撞校验与落盘协议）：identity=None 时按
    meta_identity(config, encoder_hparams) 现算；rel_path=None 时按
    checkpoint_rel_path(config) 解算（检索器口径）——两者显式传入时
    跳过 TrainingConfig 耦合的解算（FinetuneConfig 等任意 asdict 身份
    牌可用）。
    """
    rel = rel_path if rel_path is not None else checkpoint_rel_path(config)
    out_dir = Path(root) / rel
    out_dir.mkdir(parents=True, exist_ok=True)

    identity = identity if identity is not None else meta_identity(config, encoder_hparams)
    meta_path = out_dir / META_FILENAME
    if meta_path.exists():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            raise ValueError(
                f"checkpoint 目录已存在但 meta.json 不可读（带病状态不覆盖，"
                f"请人工检查或显式删除该目录）: {out_dir} ({e})")
        if not identity_compatible(existing.get("identity"), identity):
            raise ValueError(
                f"checkpoint 身份碰撞: {out_dir} 已存在**不同配置**的训练产物"
                f"（identity 不全等）。请更换身份轴（如 --train-seed）或显式"
                f"删除旧目录后重试——本存储绝不静默覆盖不同身份的产物。")

    meta = {
        "identity": identity,
        "curves": curves,
        "selection": selection,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    torch.save(state_dict, out_dir / CHECKPOINT_FILENAME)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    logger.info(f"checkpoint 已落盘: {out_dir} (逻辑名: {rel})")
    return out_dir, rel


def read_meta(root, logical_name: str) -> dict:
    """只读 checkpoint 元数据（TrainingManager 判重预筛专用——不加载
    权重张量，避免预筛阶段的无效反序列化）。逻辑名分段校验防路径逃逸；
    meta 缺失/损坏 fail-loud（调用方据异常自行决策，本层不降级）。"""
    for part in Path(logical_name).parts:
        _validate_dir_component(part, "checkpoint 逻辑名")
    meta_path = Path(root) / logical_name / META_FILENAME
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise FileNotFoundError(f"checkpoint meta 不存在: {meta_path}") from e
    except json.JSONDecodeError as e:
        raise ValueError(f"checkpoint meta.json 损坏: {meta_path} ({e})")


def load_checkpoint(root, logical_name: str) -> dict:
    """按相对逻辑名加载 checkpoint（单一加载面；训练侧权重恢复与未来
    推理侧 cnn 算法消费共用）。

    返回 {"state_dict": 编码器权重（CPU 侧，调用方自行 .to(device)）,
          "meta": 完整元数据（身份/曲线/选择信息）}。
    权重与 meta 必须同时存在（缺一即不完整的产物，fail-loud）。
    """
    for part in Path(logical_name).parts:
        _validate_dir_component(part, "checkpoint 逻辑名")
    ckpt_dir = Path(root) / logical_name
    ckpt_path = ckpt_dir / CHECKPOINT_FILENAME
    meta_path = ckpt_dir / META_FILENAME
    if not ckpt_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"checkpoint 不完整（checkpoint.pt 与 meta.json 必须同时存在）: {ckpt_dir}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"checkpoint meta.json 损坏: {meta_path} ({e})")
    state_dict = torch.load(ckpt_path, map_location="cpu")
    return {"state_dict": state_dict, "meta": meta}
