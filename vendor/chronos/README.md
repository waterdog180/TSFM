# vendor/chronos —— Chronos 冻结代码（vendored，第三方库）

> **冻结声明**：本目录内的全部代码是**冻结的第三方 vendored 代码**，不是项目
> 实验逻辑。底本为 amazon-science/chronos-forecasting 官方仓库（v1.1~v1.2
> 时代，含 `embed()`、无 `predict_quantiles()`）。上游 v2.x（base.py 拆分 /
> Bolt / chronos2）与本底本结构断裂，**禁止升级**——升级即破坏论文复现口径。

## 目录内容（同一上游库的两种消费形态，都保留、缺一不可）

| 文件 | 形态 | 状态 |
|---|---|---|
| `chronos_local.py` | 推理管线：官方 chronos.py 单文件化副本；predict 采样语义（num_samples / temperature / top_k / top_p）与官方逐字一致，无算法级改动 | 唯一已做修改 = 设备参数化（cuda:0 → SYS_DEVICE）；平移后由 `src/models/loader.py` 在运行期注入 SYS_DEVICE 值，**文件内部零改动** |
| `chronos_training/` | 训练引擎：官方微调训练栈原样拷贝（train.py + chronos/ 包）；设备中性、零改动 | 仅被训练编排层以**子进程**方式调用；目录形态必须保留（train.py 依赖"脚本所在目录进 sys.path"的运行方式，即 `python vendor/chronos/chronos_training/train.py ...`） |

## 消费边界（硬约束，详见 NOTE §6.3）

1. **单一消费面**：实验域代码只允许经薄封装 `src/models/loader.py` 取得
   ChronosPipeline；只使用三个方法：`from_pretrained`（loader 内部）/
   `predict` / `embed`（embed 即 naive_raf 向量映射的官方 API 来源）；
   **禁止 import** ChronosModel / ChronosConfig / Tokenizer 等内部类
   （训练引擎内部自用除外）。
2. **子进程边界**：训练编排层（run.py）以子进程调用本目录 train.py，
   定位路径 = 仓库根 / `vendor/chronos/chronos_training/train.py`
   （迁移中唯一必须修改的调用点；其余调用链零改动）。
3. **不感知 config**：vendor 层禁止 import config 子包；device/batch 由
   loader 从 SystemConfig 取得后下发；采样参数（temperature/top_k/top_p、
   种子）属 ChronosConfig（实验域），经 pipeline 方法参数传入，不进入
   vendor 层。
4. 微调产物 checkpoint 经 weights_registry 登记，评估侧仅以
   `model_id: "registry:..."` 引用消费，实验运行时不训练。
