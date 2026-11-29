# src/rag_tsfm/training/__init__.py
"""
training 子包 —— 训练侧算法栈（与实验评估闭环解耦的模型训练层）
================================================================

【定位】（TODO B 可学习检索器，2026-11-29 开工）
  实验运行时不训练（NOTE §7.1 口径：训练/微调算法单独运行获取
  checkpoint，实验运行时只消费训练结果）。本子包与 experiment 子包
  平行——experiment 承载"评估闭环"（run_unit / manager），training
  承载"训练闭环"（样本生成 → 编码器 → 训练循环 → checkpoint 落盘）。

【当前内容】
  checkpoint_store          通用 checkpoint 分级存储（落盘/加载/一致性
                            校验，参照 result/layout 的"目录承载身份"
                            精神，D6 决断 2026-11-29）
  manager                   TrainingManager：训练作业的多卡批量编排
                            （拓扑镜像 experiment.manager——每设备一个
                            spawn worker、动态分发、失败隔离、判重预筛；
                            训练/实验双 manager 分治，决断 2026-11-29）
  learned_retriever         可学习检索器训练栈（对比学习 dense
                            retriever）：train_config（训练身份牌）/
                            model_factory（网络族分发）/
                            sample_generator（候选宇宙 + gap 防线 +
                            标签方法注册表）/ train_loop（InfoNCE 闭环）。
                            网络定义不在本子包——按决断 2026-11-30 住
                            各算法子包（当前 retrieval/algorithm/cnn/
                            model.py；**一个算法子包只负责一类相似的
                            神经网络**，规模/层数由参数控制）

【与其它子包的关系（依赖方向，无环）】
  - 消费 rag_tsfm.data.data_loader.load_data 取训练池/验证池——与实验
    同源同划分（series 划分同 seed），检索器训练分布与推理建库一致；
  - 复用 rag_tsfm.retrieval.windows.enumerate_library_windows（窗口
    枚举共享口径——训练候选宇宙 = 推理候选宇宙，几何逐字一致）；
  - 不 import experiment / result / vendor（训练闭环独立于实验闭环；
    vendored 冻结代码不经本子包触碰）。

【训练产物消费方向】
  checkpoint 由本子包 checkpoint_store 统一落盘/加载（单一事实来源）；
  实验侧检索算法（retrieval/algorithm/cnn/algorithm.py，后续实现）经
  load_checkpoint 消费权重——训练结果进实验，实验永不回写训练。
"""
