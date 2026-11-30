"""识别输入契约：输入高度、宽度上限和补边常量。

训练、评估、PyTorch/ONNX/OpenVINO 推理和部署快照共用这里的取值，避免各入口
各写一份高度。改 ``IMG_HEIGHT`` 会同时决定模型纵向下采样块数、预处理缩放高度
和窄图画布宽度，必须与权重训练时一致。

推理加载 checkpoint 时，运行时优先按权重实际结构匹配高度；只有训练流程和
不带高度信息的旧产物才使用这里的 ``IMG_HEIGHT``。因此切换 32 高推理时，
训练侧改本文件，推理侧无需再改代码。
"""

# 本文件由 tools/sync_recognition_runtime.py 从 recognition/config.py 生成。
# 请勿手改；修改源文件后重新运行同步脚本。

# 模型输入高度，单位 px。当前只支持两种结构：
# 32 高在 block3 后已下采样到 1 行；48 高多一个 block4 再纵向减半。
IMG_HEIGHT = 32

# 可构建的输入高度；新增结构时同步更新模型分支、预处理画布和测试。
SUPPORTED_IMG_HEIGHTS = (32, 48)

# 缩放宽度上限，单位 px；训练和训练期验证超过此值会横向压缩。
IMG_WIDTH = 2700

# 窄图补背景后的画布宽度，单位 px；按 1.5 倍输入高度取整。
MIN_IMAGE_WIDTH = IMG_HEIGHT * 3 // 2

# 每张图右侧至少保留的 CNN 背景像素。48 高 MobileFeatureExtractor 的横向
# 感受野为 69 px，最后一帧向右需要约 35 px；32 高少一个 block4，感受野更小，
# 40 同时覆盖两种结构。改块数或宽度 stride 时必须重新计算并跑 batch 一致性测试。
CNN_RIGHT_CONTEXT = 40
