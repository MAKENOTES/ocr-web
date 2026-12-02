# 统一文字检测

本包用可切换骨干的 EAST 同时定位 UI 小图、PDF 页面和网页表格中的水平文字框；
默认 ResNet18，可选 MobileNetV3-Large。训练、推理和评估只依赖包内实现，不导入
两个历史检测目录或识别子系统；ONNX 导出在根目录
[detection_export_onnx.py](../detection_export_onnx.py) 完成，复用包内模型加载和
运行时配置。

接口细节见[统一检测架构](../docs/detection/architecture.md)；历史实现见
[小图检测](../detection_small/README.md)和[大图检测](../detection_larger/README.md)。

## 目录

```text
detection/
├── README.md                 # 用途、数据迁移、常用入口和约束
├── train.py                  # 统一检测训练入口
├── inference.py              # PyTorch/GPU 推理与共享后处理
├── report_training.py        # 训练分析静态 HTML 报告入口
├── report_inference.py       # 部署入口推理评估报告入口
├── report_size_policy.py     # 固定 768 与小图 256 输入策略对比入口
├── components/               # 只放训练链路需要的模块
│   ├── image.py              # EXIF 方向与透明通道合成
│   ├── preprocessing.py      # 尺寸校验、缩放补边、归一化和坐标还原
│   ├── dataset.py            # 严格标签配对和 bbox4/quad8 解析
│   ├── augmentation.py       # 30 种按框安全增强与批次课程
│   ├── transforms.py         # 训练增强接线、真值和张量
│   ├── ground_truth.py       # 置信度、log1p 几何和忽略掩码
│   ├── loss.py               # Dice + Smooth L1
│   └── eval_metrics.py       # 训练期与目录级 Precision/Recall/F1
├── models/                   # 网络定义
│   ├── backbones.py          # ResNet18 / MobileNetV3-Large 骨干注册表
│   └── east_model.py         # EAST 多尺度融合头，按骨干通道构建
├── runtime/                  # 部署运行包；生成文件勿手改
│   ├── backends.py           # ONNX Runtime/OpenVINO 后端
│   ├── cli.py                # 推理命令行
│   ├── engine.py             # 单图预测和批量输出
│   ├── config.py             # 配置契约（生成）
│   ├── image.py              # 图片读取（生成）
│   ├── postprocess.py        # 解码、NMS 和裁片命名（生成）
│   └── preprocessing.py      # 预处理和坐标还原（生成）
├── utils/                    # 检查点、后处理和报告
│   ├── config.py             # 检查点/ONNX 配置契约与校验
│   ├── checkpoint.py         # 检查点读写
│   ├── postprocess.py        # 连通域解码、NMS、框扩边和裁片命名
│   ├── training_eval.py      # 报告数据收集、曲线与 HTML 渲染
│   ├── inference_eval.py     # 部署推理指标、后端一致性与报告渲染
│   └── size_policy_eval.py   # 输入尺寸策略的精度/耗时汇总与报告渲染
└── data/                     # 本地迁移数据、清单和推理产物，不提交
```

## 数据

`tools/prepare_unified_detection_data.py` 从两个历史检测目录读取图片和标签，
按图片内容 MD5 去重后写入 `detection/data/`，并用固定种子对每个来源域做
80/20 划分。当前结果为 4974 张训练图、1243 张验证图；同一内容不会同时出现在
train 和 val。`split_manifest.csv` 记录样本归属、来源路径和内容摘要。

文件名用 `ui_` 和 `doc_` 前缀区分来源，标签统一为 `gt_<stem>.txt`。
`detection/data/` 全部由本地生成，不提交；完整训练前不要手工复制验证图片
到训练目录。`test_images/` 是从历史文档检测目录复制的推理演示图片，其中部分
内容与 train/val 重复，只能用于演示，不能作为独立测试集；独立评估使用
`val_images/`。

## 训练

```bash
.venv/bin/python detection/train.py
```

配置集中在 [train.py](train.py) 顶部，不提供命令行参数：默认 RGB、`768×768`、
batch 8、`NUM_WORKERS=8`、最多 620 轮；Adam 构造学习率 1.5e-4，OneCycleLR 峰值 4.5e-4；
训练使用 30 种按框安全增强，验证使用确定性缩放。检查点只保存 `config` 和 `model`；训练从
`PRETRAINED` 指定的 ImageNet 初始化或随机初始化开始。骨干由
[models/backbones.py](models/backbones.py) 的 `DEFAULT_BACKBONE` 选择，改这一处即可
切换训练骨干（默认 `resnet18`，可选 `mobilenet_v3_large`）；检查点会记录骨干，
推理和导出按记录自动构建对应网络。切换骨干后需要重新训练。训练和验证目录路径
必须不同。

每次运行在 `detection/checkpoints/<run>/` 下新建检查点目录，`<run>` 为
`ocr_experiment_<纳秒时间戳>`，根目录由 `CHECKPOINT_ROOT` 控制；TensorBoard 事件
写入 `detection/runs/<run>/`，根目录由 `RUNS_ROOT` 控制。同时保留两套 Top-3：

- 验证损失最低：`best_detection_epoch_<轮数>_loss_<损失>.pth`；
- 验证 F1 最高：`best_f1_detection_epoch_<轮数>_f1_<F1>.pth`。

F1 每 `METRIC_VAL_INTERVAL`（默认 10）轮评估一次，默认按 `METRIC_INPUT_SIZE=768`
（当前部署最佳尺寸）推理，并按 `ui_`/`doc_` 前缀分组记录，避免只因 loss 轮换而删除
实际 F1 更好的检查点。

## TensorBoard 记录

保留的曲线：

- `epoch/loss`、`epoch/score Loss`、`epoch/geo Loss`：训练/验证损失；
- `Learning Rate`、`Augmentation/*`：学习率和增强阶段权重；
- `Val/Precision`、`Val/Recall`、`Val/F1`，以及 `_ui`、`_doc` 分组；
- `Val/best_F1`：当前最佳 F1；
- `Performance/train_epoch_seconds`、`train_images_per_second`、`validation_seconds`。

降频/关闭的高开销记录：

- `batch/loss` 每 `BATCH_LOG_INTERVAL`（默认 50）个 batch 一次；
- `Gradient/total_norm` 每 `GRADIENT_LOG_INTERVAL`（默认 500）个 batch 一次；
- `Vis/*` 每 `VIS_INTERVAL`（默认 20）轮一次，只写输入图和预测置信度图；
- 不再写逐参数 `Gradients/*` 直方图、`Gradient_Norm/*`、逐 batch score/geo loss，
  以及重复的 `epoch/loss_train` 组。旧 run 的事件文件约 5.4GB，主要来自逐参数梯度
  直方图和每轮可视化；新配置会显著减小体积。

## 训练分析报告

```bash
.venv/bin/python detection/report_training.py --run detection/checkpoints/<run>
```

默认输出 `detection/reports/<run>/index.html` 和 `summary.json`，报告自包含
内嵌 SVG 曲线和错误图片，可以直接用浏览器离线打开。逐图错误另外写到同目录的
`errors_{train,val}.csv`、`error_previews_{train,val}.csv` 和
`error_previews/<split>/` 原尺寸叠加预览图，字段与部署推理报告的错误产物保持一致。
内容包括：

- 验证集 F1、训练/验证 loss、学习率和增强阶段曲线；
- 主配置在验证集和训练集（in-sample）的总体/doc/ui TP/FP/FN/P/R/F1，以及两者的 F1 差；
- 验证集和训练集在训练尺寸与更大输入、不同置信度阈值下的工作点对比；
- 最佳 F1、最佳 loss 和最后一轮检查点的主配置指标（只在验证集复算）；
- 两个划分各自的错误集中度、横向/纵向文档页拆分，以及最差图片的漏检/误检可视化；
- 逐图错误明细表：列出全部有 FP/FN 的图片，支持按文件名筛选和点击表头排序，
  “预览”列链接到原尺寸叠加图（橙色为漏检真值框，红色为误检预测框）；
- 历史标注复核是否过期、推理和 ONNX 导出默认值是否与最佳检查点一致。

叠加预览图按原图尺寸、JPEG 质量 82 保存，不额外放大；同一报告目录重新生成时会
删除本次错误清单之外的旧预览图，避免不同检查点的产物混杂。两个划分的逐图统计
统一使用验证集选出的最佳工作点，训练集只做同工作点的 in-sample 对照，不参与
检查点或工作点选择。

报告会在验证集上重新评估最佳 F1、最佳 loss 和最后一轮检查点，并在训练集上对
主检查点做相同尺寸/阈值的复算，建议在 GPU 环境运行（训练集图片数是验证集的
约 4 倍，耗时会相应增加）。验证集同时用于检查点选择和工作点对比，报告中的最佳
工作点存在乐观偏差；训练集指标是 in-sample 结果，只表示拟合程度。上线前应使用
未参与训练和调参的独立标注集复核。`detection/reports/` 属于本地产物，不提交到仓库。

## 部署推理评估报告

```bash
.venv/bin/python detection/report_inference.py
.venv/bin/python detection/report_inference.py --skip-inference
.venv/bin/python detection/report_inference.py --skip-inference --error-previews
```

默认用 [inference.py](inference.py)（PyTorch/GPU）和根目录
[detection_inference_onnx.py](../detection_inference_onnx.py)（ONNX/OpenVINO CPU）
分别在 `detection/data/train_images` 和 `detection/data/val_images` 上推理，按训练期
相同口径（匹配 IoU 0.5、`###` 忽略区）重新计算总体和 doc/ui 的 P/R/F1，并与
`detection/reports/<run>/summary.json` 的训练期验证指标、TensorBoard 曲线和入口耗时
对照。输出：

- `detection/data/inference_eval/<backend>_<split>/`：画框图、预测 bbox4 标签和耗时汇总；
- `detection/reports/<run>/inference/index.html` 和 `summary.json`：可离线打开的报告；
- `detection/reports/<run>/inference/errors_train.csv`、`errors_val.csv`：逐图错误明细，
  只保留至少一个后端有 FP/FN 的图片，并同时列出 PyTorch 与 ONNX 的 TP/FP/FN。

`--error-previews` 在上述错误明细生成后，用 `detection/inference.py` 的 PyTorch
入口对这些错误图片重新推理，并按该入口相同的红色预测框、原尺寸和原格式保存预览图到
错误 CSV 同层的 `error_previews/<split>/`；逐图命中数和耗时记录到
`error_previews_<split>.csv`。预览 CSV 和图片齐全时自动跳过；`--force-previews`
只重算预览，`--force` 在重跑四次推理时一并重算预览。

预测标签齐全时自动跳过对应推理，`--skip-inference` 只重建报告，`--force` 强制重跑。
ONNX 入口使用其默认 OpenVINO CPU 后端；ONNX Runtime 在当前机器上单图前向明显更慢。
训练集指标是 in-sample 结果，只表示拟合程度；验证集参与过检查点和阈值选择，离线 F1
仍存在乐观偏差，上线前需独立留出集复核。

## 输入尺寸策略对比报告

```bash
.venv/bin/python detection/report_size_policy.py
.venv/bin/python detection/report_size_policy.py --use-cache
```

对比“全部固定 768×768”和“宽高都小于 256px 用 256、其余 768”两种策略，在
`train_images`/`val_images` 上重新计算 P/R/F1 和入口耗时。PyTorch 覆盖训练/验证集，
ONNX/OpenVINO 只在验证集复算 CPU 耗时和精度。输出
`detection/reports/<run>/size_policy/index.html`、`summary.json`；中间指标缓存到
`raw_metrics.json`，`--use-cache` 只重新渲染报告。该入口只做对比分析，不修改
`detection/inference.py` 的部署默认值。

## 数据增强与批次执行

增强代码集中在 [components/augmentation.py](components/augmentation.py)，共 30 种；
验证和推理不启用。

| 类别 | 操作 |
| --- | --- |
| 几何（4） | 随机裁剪、随机补边、随机宽高补边、轻微各向异性缩放 |
| 光度（23） | 亮度、对比度、饱和度、色相、Gamma、自动对比度、直方图均衡、色调分离、曝光过度、锐化、高斯/运动/中值模糊、高斯/椒盐噪声、JPEG 压缩、低分辨率重建、CLAHE、通道增益、阴影渐变、背景染色、暗角、反色 |
| 遮挡（3） | 避文字框的随机擦除、随机表格线、随机斑点 |

执行方案：

- 几何增强在原图执行，缩放补边到训练输入尺寸（默认 768）后再执行光度/遮挡增强，
  避免在数千像素的 PDF 页面上重复做模糊、JPEG 和 CLAHE。
- 每个样本先从当前阶段权重采样 `light`、`standard` 或 `strong`；三个阶段合计
  采样 2-4、3-6、5-8 种操作，概率和幅度随阶段放大。
- 操作固定按“几何 → 光度 → 遮挡”执行；每个几何操作后裁剪四边形并删除退化框，
  标签不会越界。
- 轮次课程由 `policy_weights_for_epoch` 控制：前 15% 以轻增强为主，15%-70% 以标准
  增强为主，最后 30% 提高强增强比例。`train.py` 只在阶段边界重建训练 DataLoader，
  不会每轮重启 worker；设置 `USE_AUGMENTATION_CURRICULUM=False` 可固定标准增强。
- 同一批次自然混合不同强度样本；验证集只做确定性缩放，保证指标可复现。
- 旋转、透视和剪切会破坏水平框契约，因此不在默认增强中；JPEG 压缩、CLAHE、运动
  模糊和中值模糊属于较重操作，已使用较低概率。若数据加载成为瓶颈，优先降低这些
  操作的概率或提高 `NUM_WORKERS`。

## 推理与导出

`detection/inference.py` 面向 PyTorch/GPU 推理；根目录 `detection_inference_onnx.py`
只保留默认常量，ONNX CPU 推理实现在 `detection/runtime/`。runtime 中的图片读取、
预处理、后处理和配置契约由 `tools/sync_detection_runtime.py` 从仓库源文件生成，
部署包由 `tools/build_detection_bundle.py` 组装，包含 runtime、入口和 `.onnx` 模型，
避免仓库与部署代码各自维护。

```bash
# 修改共享图片/预处理/后处理/配置后先同步部署快照
.venv/bin/python tools/sync_detection_runtime.py
.venv/bin/python tools/sync_detection_runtime.py --check

# 构建独立部署目录；默认在隔离路径下完成一次推理自检
.venv/bin/python tools/build_detection_bundle.py \
  --model best_detection_m_dynamic.onnx --out dist/detection_runtime

# 直接运行包内入口（PyTorch/GPU）：修改 detection/inference.py 的 MODEL_PATH 和 IMAGE_PATH
.venv/bin/python detection/inference.py

# ONNX CPU 入口：常量提供默认值，命令行覆盖本次输入
.venv/bin/python detection_inference_onnx.py --image_path detection/data/test_images
.venv/bin/python detection_inference_onnx.py --backend openvino --save_crops

# 导出前确认 detection_export_onnx.py 的 CHECKPOINT_PATH、OUTPUT_PATH 和 INPUT_SIZE
.venv/bin/python detection_export_onnx.py
```

推理默认动态尺寸：`DYNAMIC_INPUT=True`，按原图宽高比把最长边缩放到 `INPUT_SIZE`
（当前 896），每条边向上取整到 32 的倍数、最少 64；上采样倍数不超过
`MAX_UPSCALE`（当前 4.0），避免几十像素的小图被放大十几倍；短边不足长边一半时
补背景抬到一半（画布长宽比不超过 2:1）。不设短边下限时，45:1 的地址栏细条短边
会被压到 64，/32 特征图只剩一两行，F1 会明显下降；补边不改变内容缩放。
全量验证集（1243 张）实测：动态上限 896 的 F1 为 0.9786（固定 896 为 0.9790，
像素量约为固定 896 的 55%），细条分组不再退化；上限 768 为 0.9743（固定 768
为 0.9763）。加入 4 倍上采样上限后 F1 为 0.97859（与无上限差 1 个框），平均
输入像素从 445k 降到 202k，小于 64px 的小图组为 0.9868；6 倍上限 F1 0.97869、
291k，小图组保持 1.0，是零退化档位；3 倍上限降到 0.97704，不建议。超过 896
（如 1280）会偏离训练尺度分布，未补多尺度训练前不建议。以上是 ResNet18 检查点的
历史记录；当前 MobileNetV3 检查点在 768/0.70 为 0.9666，896/0.70 为 0.9704，
896/0.85 为 0.9708（均为验证集，存在调参乐观偏差）。
需要固定画布时设 `DYNAMIC_INPUT=False`，整图按 `INPUT_SIZE` 等比缩放并补边到
方形画布。动态导出的 ONNX/OpenVINO 使用元数据记录的 `input_size` 作为长边上限，
固定导出始终使用模型自身尺寸。
输出 `images/<原图文件名>` 画框预览和 `labels/gt_<stem>.txt` bbox4 标签；
`SAVE_CROPS=True` 时额外保存原图裁片。

后处理默认按低占用列把粘连的整行连通域拆成词/短语框，可通过
`decode_maps(..., split_word_gaps=False)` 保留整段输出。当前部署配置为
Epoch 560 / 动态 896 / 0.70；历史评估中 566/768/0.88 在验证集上拆分前后 F1 相同，
说明模型已基本输出词/短语级框；拆分器主要作为低分辨率或后续模型的兼容保护。

命令行入口默认 `MERGE_SAME_ROW=True`，把同排词框合并为整行框：水平间隙不超过
较矮框高度的一半、垂直中心偏移不超过较矮框高度的 1/4 时合并，分数取组内最大值。
该开关只作用于 `detection/inference.py` 的输出、裁片和标签，`DocumentDetector.predict`、
评估、部署报告和 ONNX 入口仍输出词/短语粒度，两种粒度的 F1 不能直接比较。UI
验证集上按合并后的整行真值评估，F1 为 0.9884（未合并的词级为 0.9900）；需要
词/短语裁片时把 `MERGE_SAME_ROW` 设为 `False`。

命令行入口默认按框高向外扩边：左右各 `EXPAND_RATIO_W`（当前 0.10）、上下各
`EXPAND_RATIO_H`（当前 0.20），用于给识别裁片留白；扩边量以框高为基准，并裁剪
到原图边界。设为 0 即关闭，扩边只影响该入口的标签、裁片和预览，评估、部署报告
和 ONNX 入口仍输出原始框。

导出默认 `DYNAMIC_SPATIAL=True`、`INPUT_SIZE=896`；MobileNetV3 检查点输出动态高宽到
`best_detection_m_dynamic.onnx`，并校验 batch 1/2 及不同高宽。历史 ResNet18 的动态模型
`best_detection_dynamic.onnx` 和固定 768 模型 `best_detection.onnx` 保留原名，供旧报告对照；
两个动态文件不要相互覆盖。导出会直接覆盖
同名目标文件并随后完成数值校验，不再创建
`onnx-export-*` 临时目录；校验失败时目标文件保留本次产物，需修复后重新导出。
导出实现、尺寸和动态开关都在根目录
[detection_export_onnx.py](../detection_export_onnx.py) 顶部，按本次检查点和输出路径运行。
导出时只定向抑制 torch 2.9 对 torchvision schema 和动态 shape 的内部 WARNING，
ERROR 及以上仍会输出，PyTorch/ONNX Runtime 数值校验不受影响。
当前推理默认检查点为 Epoch 560、动态 896；修改检查点或尺寸后必须重新导出
ONNX/OpenVINO，已有模型文件不会自动使用新权重。

## 评估与检查

```bash
.venv/bin/python detection/components/eval_metrics.py \
  --model /path/to/model.pth \
  --image-dir detection/data/val_images \
  --label-dir detection/data/val_labels

.venv/bin/python -m pytest tests/test_detection_unified.py tests/test_detection_augmentation.py tests/test_detection_isolation.py -q
```

评估按置信度一对一匹配，默认 IoU 0.5，`###` 区域内的预测不计误检。
