# 课程项目与实验索引

本目录按课程专题组织全部课程实践项目与实验代码，同一专题下按作业或讲次顺序使用 `01_` / `01a_` 编号。各项目默认独立维护依赖、文档与测试；本地虚拟环境（`.venv`）、模型权重、数据文件与生成结果默认不纳入 Git。

## 深度学习应用（`deep_learning/`）

| 编号与目录 | 对应作业 | 内容简述 | 核心文档 |
| :--- | :--- | :--- | :--- |
| [01a_cnn_cartoon_portrait](deep_learning/01a_cnn_cartoon_portrait/README.md) | 作业 1（v1） | GrabCut 交互抠图与多尺度逐通道卷积特征漫画化 | [研究方案与设计](deep_learning/01a_cnn_cartoon_portrait/研究方案与设计.md) |
| [01b_cnn_cartoon_portrait_v2](deep_learning/01b_cnn_cartoon_portrait_v2/README.md) | 作业 1（v2） | 五段函数式管道重构与离线交互观察室 | [README](deep_learning/01b_cnn_cartoon_portrait_v2/README.md) |
| [02a_cnn_face_cartoon](deep_learning/02a_cnn_face_cartoon/README.md) | 作业 2（阶段一） | 四种预训练分类 CNN 特征引导人脸漫画化对比 | [技术路线](deep_learning/02a_cnn_face_cartoon/docs/技术路线.md) · [方法说明](deep_learning/02a_cnn_face_cartoon/docs/方法说明.md) |
| [02b_realtime_cartoon_camera](deep_learning/02b_realtime_cartoon_camera/README.md) | 作业 2（阶段二） | Tauri 2 + OpenVINO 桌面端与 Android ONNX Runtime 实时漫画相机 | [技术路线](deep_learning/02b_realtime_cartoon_camera/docs/技术路线.md) · [架构说明](deep_learning/02b_realtime_cartoon_camera/docs/架构说明.md) |
| [03_multiface_sketch_hat](deep_learning/03_multiface_sketch_hat/README.md) | 作业 3 | YOLOv5s-Face 多人素描生成与二维几何虚拟戴帽 Web 系统 | [技术路线](deep_learning/03_multiface_sketch_hat/docs/技术路线.md) · [方案评审](deep_learning/03_multiface_sketch_hat/docs/方案评审.md) |
| [04_unet_face_cartoon](deep_learning/04_unet_face_cartoon/README.md) | 作业 4 | CelebAMask-HQ UNet 语义分割引导的人脸漫画生成 | [技术路线](deep_learning/04_unet_face_cartoon/docs/技术路线.md) · [实现说明](deep_learning/04_unet_face_cartoon/docs/实现说明.md) |
| [05_final_face_sketch_synthesis](deep_learning/05_final_face_sketch_synthesis/README.md) | 期末综合考核 | 多模型（Res-FCN / 门控 U-Net / PatchGAN / SD-LoRA 融合）人脸素描生成与 SVG 矢量化 | [执行计划与可行性](deep_learning/05_final_face_sketch_synthesis/docs/01-完整执行计划与可行性分析.md) · [思路与技巧详解](../深度学习应用/深度学习应用（x）：期末作业整体思路和技巧设计详解.md) |
| [06_controllable_portrait_studio](deep_learning/06_controllable_portrait_studio/README.md) | 期末拓展 | 语义引导的媒介起稿、局部精修与可编辑笔层 | [系统表示与架构](deep_learning/06_controllable_portrait_studio/docs/01-系统表示与架构.md) |
| [07_final_submission](deep_learning/07_final_submission/README.md) | 期末交付 | 系统架构、独立测试、算法副本、数据与权重说明、答辩排练 | [实验报告](deep_learning/07_final_submission/report/报告.md) · [答辩稿](deep_learning/07_final_submission/demo/答辩.md) |

## 大数据与舆论分析导论（`opinion_analysis/`）

| 编号与目录 | 对应讲次 | 内容简述 | 核心文档 |
| :--- | :--- | :--- | :--- |
| [01_iphone18pro](opinion_analysis/01_iphone18pro/README.md) | 第 3 讲（数据收集与存储） | iPhone 18 Pro 国际媒体 GDELT 布尔检索与小样本案例核读 | [课程作业报告](opinion_analysis/01_iphone18pro/课程作业报告.md) |
| [02_youtube_ev_sentiment](opinion_analysis/02_youtube_ev_sentiment/README.md) | 第 5–7 讲（主题与情感分析） | RoBERTa + BERTopic + BART-MNLI + DeBERTa ABSA 评论情感探索 | [技术路线](opinion_analysis/02_youtube_ev_sentiment/docs/技术路线.md) · [预处理说明](opinion_analysis/02_youtube_ev_sentiment/预处理说明.md) |
| [03_nepal_mudslide_factcheck](opinion_analysis/03_nepal_mudslide_factcheck/README.md) | 第 10 讲（谣言传播） | 2026 年中尼边境泥石流灾害事实核查与信息真空双模网络实证 | [事实核查与舆论演化报告](opinion_analysis/03_nepal_mudslide_factcheck/report/事实核查与舆论演化报告.md) |
| [04_social_bot_coordination](opinion_analysis/04_social_bot_coordination/README.md) | 第 11 讲（网络水军和识别） | 以跨日同文共发与单号批量重发筛选六个优先复核账号 | [实验说明与本地交付方式](opinion_analysis/04_social_bot_coordination/README.md#复现课程报告) |
| [05_midterm_coordinated_anomaly](opinion_analysis/05_midterm_coordinated_anomaly/README.md) | 期中研究论文 | 11 万条视频号全样本多尺度异常传播检测与 BiCM 零模型多层协同网络分析 | [论文目标与总体设计](opinion_analysis/05_midterm_coordinated_anomaly/docs/01-论文目标与总体环节设计.md) · [README](opinion_analysis/05_midterm_coordinated_anomaly/README.md) |
| [06_final_ai_coding_control](opinion_analysis/06_final_ai_coding_control/README.md) | 期末研究论文 | AI 编程与智能体浪潮下的技术社区话语框架演进、有符号网络与内外动因实证 | [研究计划与核心思路](opinion_analysis/06_final_ai_coding_control/docs/01-研究计划与核心思路.md) · [README](opinion_analysis/06_final_ai_coding_control/README.md) |

## 机器学习（`machine_learning/`）

| 编号与目录 | 对应阶段 | 内容简述 | 核心文档 |
| :--- | :--- | :--- | :--- |
| [01_paper_survey_2026](machine_learning/01_paper_survey_2026/README.md) | 期中 / 期末选题 | 2026 年 ICML 五篇候选论文（NT-SSM、AIEC 等）方法梳理与复现评估 | [五篇论文选题调研](machine_learning/01_paper_survey_2026/五篇论文选题调研_2026.md) |
| [02_nt_ssm_final](machine_learning/02_nt_ssm_final/README.md) | 期末实验 | LightGCN 与 NT-SSM：公式核验、双数据集复现、A–E 五组消融 | [实验设计](machine_learning/02_nt_ssm_final/docs/01-整体计划与实验设计.md) · [源码阅读](machine_learning/02_nt_ssm_final/docs/02-源码阅读与公式对应.md) |
