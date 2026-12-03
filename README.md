# B601-RS Battery Insertion | 真机电池插槽装配

**Real-Robot Manipulation · Imitation Learning · VLA Fine-Tuning · Real-Time Inference**

基于 Seeed B601-RS 单臂机械臂和 Hugging Face LeRobot，实现从电池抓取、搬运、对准到精细插入的完整任务。项目从 ACT 模仿学习出发，进一步完成 π0.5 的微调策略对比、异步推理及 Real-Time Chunking（RTC）的真机工程优化。

| 最佳真机成功率 | 全量微调收益 | RTC 工程验证 |
| :---: | :---: | :---: |
| **84%**（21/25） | **+40 pp**（36% → 76%） | **57/57** 个动作块正确对齐 |
| π0.5 Full FT + RTC | Full FT vs LoRA r32 | 62k checkpoint 调试记录 |

[项目讲解 PPT（17 页）](./presentation/B601RS_project_presentation.pptx) · [观测任务全过程](#demo) · [真机实验结果](#results) · [关键技术问题与解决方案](#engineering) · [技术资料与复现](#docs)

<a id="demo"></a>
## 1. 真机演示 / Real-Robot Demo

<p align="center">
  <a href="./assets/real-robot-demo.mp4">
    <img src="./assets/real-robot-demo-preview.webp" width="760" alt="B601-RS 单臂完成抓取电池、对准插槽及精细插入的真实演示">
  </a>
</p>

<p align="center">
  <a href="./assets/real-robot-demo.mp4"><b>观看完整 MP4</b></a> ·
  <a href="./assets/real-robot-demo-frames.png">查看 8 个操作关键帧</a>
</p>

任务流程：接近电池 → 抓取 → 移动 → 对准插槽 → 插入 → 回撤。精细对准和接触阶段对末端位姿误差及动作连续性尤为敏感。

<a id="results"></a>
## 2. 真机实验结果 / Evaluation

### π0.5：微调策略与 RTC

| 方法 / 推理配置 | 参数更新范围 | 训练步数 | 成功次数 | 成功率 |
| --- | --- | ---: | ---: | ---: |
| LoRA r32 | 低秩适配器 | 80k | 9/25 | 36% |
| Expert-Only | Action Expert | 80k | 13/25 | 52% |
| Full Fine-Tuning | 全量微调 | 80k | 19/25 | 76% |
| **Full FT + RTC** | 复用 Full FT，优化推理 | 无额外训练 | **21/25** | **84%** |

- **微调范围**： 在本任务中，Full FT 相比 LoRA r32 提高 40 个百分点，相比 Expert-Only 提高 24 个百分点。
- **推理策略**： 同一 Full FT checkpoint 启用 RTC 后提升 8 个百分点（多成功 2 次），无需另行训练模型。

### ACT：从基线到动作平滑

| 实验阶段 | 关键改动 | 成功次数 | 成功率 |
| --- | --- | ---: | ---: |
| 初始 ACT | 初始相机视角与末端推压轨迹 | 14/25 | 56% |
| ACT 优化 | 腕部相机视角、插入推压轨迹 | 18/25 | 72% |
| **ACT + TE** | 加入 Temporal Ensembling | **20/25** | **80%** |

每组均进行了 25 次真机测试。结果反映当前单臂、电池插槽任务和对应实验设置，不代表跨任务泛化或统计显著性。不同模型使用各自的数据集与训练配置，不将其差值直接归因于模型架构。

详细口径：[π0.5 评测记录](./pi0.5/EVALUATION.md) · [ACT 实验记录](./ACT/README.md)

<a id="engineering"></a>
## 3. 关键技术问题与解决方案 / Engineering Highlights

| 问题 | 诊断与解决方案 |
| --- | --- |
| **ACT 潜变量失效风险** | 单侧示教时 KL loss 远低于重建损失（约 0.00002 vs 0.02），提示可能发生 posterior collapse；改为左右位置覆盖后，观察到 KL 恢复非零。 |
| **ACT 插入失败与动作抖动** | 复盘失败阶段，修正腕部相机视角和末端推压轨迹；引入 TE 对重叠预测加权融合，降低动作块切换的不连续性。 |
| **π0.5 资源与适配能力的取舍** | 从受限的 LoRA、Expert-Only 实验推进到双 RTX 4090 的 BF16/DDP 全量微调，比较相同训练步数下的真机结果。 |
| **同步推理停顿、朴素异步跳变** | 将动作执行与下一块推理解耦；再使用 RTC 在生成过程中约束新旧动作块的重叠前缀，兼顾连续性与新观测响应。 |
| **RTC 回弹仍然存在** | 测量端到端延迟，定位冷启动延迟污染、估计步数与实际消费步数不一致，以及动作队列索引/前缀读取错位；完成延迟估计、原子快照和队列合并修复，再逐项调参。 |

### RTC 排障：从现象到可验证修复

使用 Full FT **62k checkpoint** 开展独立的真机工程调试，将延迟从毫秒换算到控制步数，避免仅关注模型 forward 耗时。

| 调试阶段 | 端到端 P95 | 典型延迟步数 | 队列对齐情况 |
| --- | ---: | ---: | --- |
| 50 Hz | 150.81 ms | 8 | 12/34 次相差 1 步 |
| 30 Hz，修复前 | 156.84 ms | 5 | 9/19 次相差 1 步 |
| **30 Hz，修复后** | **159.02 ms** | **5** | **57/57 次正确对齐** |

**最终调试配置**： 30 Hz，queue threshold 20，execution horizon 10，max guidance weight 5，EXP 衰减；采用 guided P95 估计延迟，排除冷启动，并按实际消费步数合并动作块。

修复后完成一次 60 秒真机 rollout：57 个 guided chunks 全部正确对齐，零 mismatch / underrun 警告。该工程验证与上文 **80k checkpoint 的 84% 正式成功率** 分开统计。

完整排障过程、参数取舍、延迟日志及复现方式见 [RTC 调试记录](./pi0.5/RTC_EXPERIMENT.md)。

## 4. 实验平台与数据 / Setup

| 项目 | 配置 |
| --- | --- |
| 机器人 | Seeed B601-RS Follower + reBot Arm 102 Leader |
| 软件框架 | LeRobot，PyTorch，Accelerate/DDP |
| 视觉 | Front / Side 双视角，640 × 480，30 FPS |
| ACT 数据 | `test1012_2`，50 Episodes / 29,737 Frames |
| π0.5 数据 | `test_1102`，50 Episodes / 32,666 Frames |
| 正式数据的初始位置 | 左 25 条 / 右 25 条，每 5 条调整初始位置 |
| 训练 | ACT：300k steps（约 80.7 epochs）；π0.5：80k steps（约 19.6 epochs，按记录的全局 batch 8 估算） |
| π0.5 Full FT 硬件 | 2 × RTX 4090，BF16，gradient checkpointing |

```mermaid
flowchart LR
    A["Leader–Follower 遥操作"] --> B["双视角图像 / 本体状态 / 动作"]
    B --> C["LeRobot Dataset"]
    C --> D["ACT + TE"]
    C --> E["π0.5 Fine-Tuning + RTC"]
    D --> F["真机 Rollout"]
    E --> F
    F --> G["失败复盘与优化"]
    G --> C
    G --> F
```

<a id="docs"></a>
## 5. 技术资料与复现 / Documentation

| 文档 | 适合阅读的内容 |
| --- | --- |
| [项目讲解 PPT](./presentation/B601RS_project_presentation.pptx) | 17 页中文面试汇报，包含真机演示、关键帧、实验对比、RTC 排障和演讲备注 |
| [ACT](./ACT/README.md) | CVAE、Action Chunking、KL 诊断、TE、训练配置及真机结果 |
| [π0.5 技术与复现](./pi0.5/README.md) | 数据处理、模型输入、微调方法、DDP 训练、RTC 原理 |
| [π0.5 实验台账](./pi0.5/EXPERIMENTS.md) | LoRA / Expert-Only / Full FT 参数范围与 80k 训练配置 |
| [π0.5 真机评测](./pi0.5/EVALUATION.md) | 25 次测试口径、成功次数、结果比较与限制 |
| [RTC 工程调试](./pi0.5/RTC_EXPERIMENT.md) | 50/30 Hz 延迟测量、回弹根因、代码修复及参数选择 |
| [GR00T](./groot/README.md) | 后续模型适配方向（尚无正式结果） |

本仓库是项目技术记录和实验作品集，公开提供实验配置、评测结果与真机演示素材；**未直接托管原始示教数据集、模型 checkpoint 或完整 LeRobot 修改源码**。复现需另行准备相应权重、数据和硬件环境。

## 6. 实践体会与下一步 / Lessons & Next Steps

以下是本项目的真机实践体会，其中数据质量、场景多样性和训练边际收益仍需进一步做受控消融：

- **训练资源优先级**： 训练到约 30k steps 后观察到收益趋缓；与继续堆训练步数相比，更值得优先检查数据与部署瓶颈。
- **示教质量**： 自由空间动作应连贯，精细对准与接触阶段主动减速，以降低长动作块过早预测精细动作造成的误差。
- **数据覆盖**： 相比单一场景的重复采集，优先扩大初始位置、背景及真机失败状态的覆盖；考虑 DAgger 式纠错采集。

下一阶段的验证计划：

- 按抓取、对准、插入等失败阶段记录逐次试验，定向采集高质量纠错数据。
- 在一致评测协议下验证不同场景覆盖和示教速度的影响，增加测试样本。
- 扩展到 GR00T 等 VLA 模型，比较适配成本与真机表现。

## 参考 / References

[Hugging Face LeRobot](https://github.com/huggingface/lerobot) · [Physical Intelligence OpenPI](https://github.com/Physical-Intelligence/openpi) · [π0.5 真机微调与 RTC 实践](https://www.cnblogs.com/ZikangZhou/p/23390824/pi05-real-robot-finetuning-data-rtc) · [License](./LICENSE)
