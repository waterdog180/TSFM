# dataset_util/dataset_load.py
import logging

import datasets
import pandas as pd
from gluonts.dataset.split import split
from sklearn.model_selection import train_test_split
from RAG_TSFM.config_util import (
    offset_alias_to_period_alias,
    DataConfig,
    SPLIT_METHOD_SERIES,
    SPLIT_METHOD_TEMPORAL,
)

logger = logging.getLogger(__name__)

# 把 HF 数据集转成 gluonts 单变量格式：每个时间序列列展开为一条 {"start","target"} 记录；
# 频率用第一条序列的 timestamp 经 pandas.infer_freq 推断；
# 该函数同时用 info.splits["train"].num_examples * 序列列数 校验行数（个别数据集可能缺 splits，需留意）。
def to_gluonts_univariate(hf_dataset: datasets.Dataset):
    series_fields = [
        col
        for col in hf_dataset.features
        if isinstance(hf_dataset.features[col], datasets.Sequence)
    ]
    series_fields.remove("timestamp")
    dataset_length = hf_dataset.info.splits["train"].num_examples * len(series_fields)
    dataset_freq = pd.infer_freq(hf_dataset[0]["timestamp"])
    dataset_freq = offset_alias_to_period_alias.get(dataset_freq, dataset_freq)

    gts_dataset = []
    for hf_entry in hf_dataset:
        for field in series_fields:
            gts_dataset.append(
                {
                    "start": pd.Period(
                        hf_entry["timestamp"][0],
                        freq=dataset_freq,
                    ),
                    "target": hf_entry[field],
                }
            )
    assert len(gts_dataset) == dataset_length

    return gts_dataset

# 数据管线入口：接收 DataConfig，加载 → 单变量化 → 按 split_method 划分
# （split_ratios=[train, valid, test]）：
#   "series"   = 以整条序列为单位随机拆分（split_seed 固定可复现，原有行为）；
#   "temporal" = 每条序列内部前中后时间划分（2026-11 新增，见 _split_within_series）。
# 测试/验证集用 gluonts split().generate_instances() 生成窗口：
#   offset=-H（从序列/段末尾回退 H 步）、windows=num_rolls（滚动窗数）、
#   distance（窗间间隔）、max_history=C（查询上下文长度）。
#   temporal 下这些调用作用于"段记录"，窗口只会落在各自段内 → 无跨段泄漏。
def load_and_split_dataset(data_config: DataConfig):
    hf_repo = data_config.hf_repo
    dataset_name = data_config.name
    offset = data_config.offset
    prediction_length = data_config.prediction_length
    num_rolls = data_config.num_rolls
    max_history = data_config.max_history
    distance = data_config.distance
    seed = data_config.split_seed
    train_ratio, valid_ratio, test_ratio = data_config.split_ratios  # 顺序固定 [train, valid, test]

    # This is needed because the datasets in autogluon/chronos_datasets_extra cannot
    # be distribued due to license restrictions and must be generated on the fly
    trust_remote_code = True if hf_repo == "autogluon/chronos_datasets_extra" else False

    ds = datasets.load_dataset(
        hf_repo, dataset_name, split="train", trust_remote_code=trust_remote_code
    )
    ds.set_format("numpy")

    gts_dataset = to_gluonts_univariate(ds)

    if data_config.split_method == SPLIT_METHOD_TEMPORAL:
        # 序列内前中后时间划分：三段互不重叠；下方 gluonts 开窗作用于
        # "段记录"，窗口只会落在各自段内 → 无跨段泄漏（见 _split_within_series）
        train_df, valid_df, test_df = _split_within_series(gts_dataset, data_config)
    else:
        train_df, remaining_df = train_test_split(gts_dataset, train_size=train_ratio, random_state=seed)
        valid_df, test_df = train_test_split(remaining_df, test_size=test_ratio / (1 - train_ratio), random_state=seed)

    # Split dataset for evaluation
    _, test_template = split(test_df, offset=offset)   
    test_data = test_template.generate_instances(prediction_length, windows=num_rolls, distance=distance, max_history=max_history)

    _, valid_template = split(valid_df, offset=offset)   
    valid_data = valid_template.generate_instances(prediction_length, windows=num_rolls, distance=distance, max_history=max_history)
    
    logger.info(f"Loading {dataset_name} (split_method={data_config.split_method})")
    
    return valid_data, test_data, train_df


# ---------- split_method = "temporal"：序列内前中后时间划分 ----------
# （SPLIT_METHOD_* 常量单点定义在 config_loader，此处经 config_util 导入）


def _temporal_segment_bounds(n: int, ratios: list) -> tuple[int, int]:
    """长度 n 的序列按 [train, valid, test] 比例切前中后的两道边界 (a, b)。

    段区间 = train [0, a) / valid [a, b) / test [b, n)——三段无重叠、
    并集恰为整条序列。

    边界用 round 而非 int 截断：0.7 的二进制浮点略小于精确值
    （1000*0.7 = 699.999…），截断会把整百边界系统性少切一个点；
    round 消除该噪声（round(699.999…) = 700）。b 以 min(b, n) 钳位
    兜底极端舍入；三段并集恒为整条序列，段长异常由可行性校验兜底。
    """
    a = round(n * ratios[0])
    b = min(a + round(n * ratios[1]), n)
    return a, b


def _split_within_series(gts_dataset: list, data_config: DataConfig) -> tuple[list, list, list]:
    """temporal 划分：每条序列按比例切前中后，返回 (train_df, valid_df, test_df)。

    无重叠保证（构造性，非事后检查）：三段区间互不相交且并集覆盖整条
    序列；下游所有窗口（检索库的 max_history 滑窗、微调的 C+H 训练窗、
    gluonts 实例窗）都从单条记录内部滑出 → 必然整窗落在所属段内，
    train/valid/test 之间不存在任何共享时间点。

    记录的 start 随段平移（valid 段 start = 原序列 start + a，test 段同理），
    时间戳保持与原始序列对齐；target 为对应段切片。

    可行性（fail-loud，聚合报错）：一条序列要能同时贡献三种角色，段长
    必须放下至少一个对应窗口——
      train 段   ≥ max_history（一个库窗 / 微调滑窗的最短需求）；
      valid/test 段 ≥ max_history + prediction_length + (num_rolls-1)*distance
      （一个实例窗；多 roll 时最早一窗向段首回退 (num_rolls-1)*distance）。
    放不下的序列（例如 728 点的月度序列在 valid 比例 0.1 下放不下 85 点
    实例窗）一次性列出并给出换算公式，而不是生成空窗口后让下游报出
    难懂的错。
    """
    ratios = data_config.split_ratios
    max_history = data_config.max_history
    min_instance_window = (
        data_config.max_history + data_config.prediction_length
        + (data_config.num_rolls - 1) * data_config.distance
    )

    offenders = []
    for idx, rec in enumerate(gts_dataset):
        n = len(rec["target"])
        a, b = _temporal_segment_bounds(n, ratios)
        seg_train, seg_valid, seg_test = a, b - a, n - b
        if seg_train < max_history or seg_valid < min_instance_window or seg_test < min_instance_window:
            offenders.append((idx, n, (seg_train, seg_valid, seg_test)))
    if offenders:
        from math import ceil

        min_series_len = ceil(min_instance_window / ratios[1])
        head = "; ".join(
            f"序列{idx}(长{n}) → 段长{list(segs)}" for idx, n, segs in offenders[:5]
        )
        raise ValueError(
            f"temporal 划分不可行：数据集 {data_config.name} 共 {len(offenders)}/"
            f"{len(gts_dataset)} 条序列放不下不重叠窗口。示例：{head}"
            f"\n要求：train 段 ≥ max_history({max_history})；valid/test 段 ≥ "
            f"max_history+prediction_length+(num_rolls-1)*distance = {min_instance_window}"
            f"\n当前 ratios={ratios} 下要求序列全长 ≥ ceil({min_instance_window}/"
            f"{ratios[1]}) = {min_series_len}；或按数据集实际长度调整 ratios / "
            f"max_history / prediction_length，或该数据集改用 split_method='series'"
        )

    train_df, valid_df, test_df = [], [], []
    for rec in gts_dataset:
        a, b = _temporal_segment_bounds(len(rec["target"]), ratios)
        train_df.append({"start": rec["start"], "target": rec["target"][:a]})
        valid_df.append({"start": rec["start"] + a, "target": rec["target"][a:b]})
        test_df.append({"start": rec["start"] + b, "target": rec["target"][b:]})
    return train_df, valid_df, test_df

if __name__=='__main__':
    print("测试dataset_loader")
    hf_repo = "autogluon/chronos_datasets_extra"
    dataset_name = "ETTh"
    offset = -20
    prediction_length = 20
    num_rolls = 1
    max_history = 50
    distance = 20
    seed = 42
    train_ratio, valid_ratio, test_ratio = [0.7,0.1,0.2]

    trust_remote_code = True if hf_repo == "autogluon/chronos_datasets_extra" else False
    ds = datasets.load_dataset(hf_repo, dataset_name, split="train", trust_remote_code=trust_remote_code)
    ds.set_format("numpy")
    print(type(ds))
    gts_dataset = to_gluonts_univariate(ds)
    train_df, remaining_df = train_test_split(gts_dataset, train_size=train_ratio, random_state=seed)
    valid_df, test_df = train_test_split(remaining_df, test_size=test_ratio / (1 - train_ratio), random_state=seed)
    print("type of train_df: ",type(train_df))
    # Split dataset for evaluation
    _, test_template = split(test_df, offset=offset)   
    test_data = test_template.generate_instances(prediction_length, windows=num_rolls, distance=distance, max_history=max_history)

    _, valid_template = split(valid_df, offset=offset)   
    valid_data = valid_template.generate_instances(prediction_length, windows=num_rolls, distance=distance, max_history=max_history)
    print(type(test_template))
    print(type(test_data))
