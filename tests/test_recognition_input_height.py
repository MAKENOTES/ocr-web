"""输入高度是模型、预处理和部署入口共同遵守的契约，必须只有一套取值。"""

import pytest
import torch

from recognition import evaluate_robustness, evaluate_val, inference, training_data
from recognition.components.inference_data import CNN_RIGHT_CONTEXT
from recognition.components.preprocessing import MIN_IMAGE_WIDTH
from recognition.config import IMG_HEIGHT, SUPPORTED_IMG_HEIGHTS
from recognition.models.model import CRNN
from recognition.models.model import IMG_HEIGHT as MODEL_IMG_HEIGHT
from recognition.runtime.backends import IMG_HEIGHT as RUNTIME_IMG_HEIGHT
from recognition.runtime.model import IMG_HEIGHT as RUNTIME_MODEL_IMG_HEIGHT
from recognition.utils.checkpoint import infer_img_height


def test_all_entry_points_use_the_config_input_height():
    assert IMG_HEIGHT in SUPPORTED_IMG_HEIGHTS
    assert {
        training_data.IMG_HEIGHT,
        evaluate_val.IMG_HEIGHT,
        inference.IMG_HEIGHT,
        evaluate_robustness.IMG_HEIGHT,
        MODEL_IMG_HEIGHT,
        RUNTIME_IMG_HEIGHT,
        RUNTIME_MODEL_IMG_HEIGHT,
    } == {IMG_HEIGHT}


def test_narrow_canvas_and_guard_scale_with_input_height():
    # 窄图画布按 1.5 倍高度留白；右侧保护区要覆盖最后一帧所需的一半感受野。
    assert MIN_IMAGE_WIDTH == IMG_HEIGHT * 3 // 2
    assert CNN_RIGHT_CONTEXT >= 35


@pytest.mark.parametrize("img_height", SUPPORTED_IMG_HEIGHTS)
def test_model_builds_and_runs_for_each_supported_height(img_height):
    model = CRNN(img_height, 3, 11, num_layers=1).eval()
    width = 128
    images = torch.rand(2, 3, img_height, width)
    with torch.inference_mode():
        output = model(images)
    # 宽度下采样只由 stem 和 pool 决定，与高度分支无关。
    assert output.shape == (model._calc_cnn_output_width(width), 2, 11)


def test_block4_only_exists_for_48_height():
    # 48 高在 block3 后仍有 2 行，需要 block4 收到 1 行；32 高已经在 block3 收到 1 行。
    assert CRNN(48, 3, 11, num_layers=1).cnn.block4 is not None
    assert CRNN(32, 3, 11, num_layers=1).cnn.block4 is None


def test_checkpoint_height_detection_follows_block4_presence():
    block3 = "cnn.block3.0.depthwise.weight"
    block4 = "cnn.block4.0.depthwise.weight"
    assert infer_img_height({block3: torch.empty(0)}) == 32
    assert infer_img_height({block3: torch.empty(0), block4: torch.empty(0)}) == 48
    # 非 MobileFeatureExtractor 的旧权重退回调用方给的默认值。
    assert infer_img_height({"cnn.conv1.weight": torch.empty(0)}, default=48) == 48


def test_32_height_checkpoint_drives_inference_and_export(tmp_path):
    """32 高权重无需改推理代码：后端和导出都按 checkpoint 结构带出 32。"""
    from PIL import Image
    import onnx

    from recognition.runtime import RecognitionEngine
    from recognition.runtime.loader import build_inference_loader
    from recognition_export_onnx_layer import export_onnx

    keys_path = tmp_path / "keys.txt"
    keys_path.write_text("a\nb\n", encoding="utf-8")

    model = CRNN(32, 3, 4, num_layers=1).eval()
    checkpoint_path = tmp_path / "model.pth"
    torch.save({"state_dict": model.state_dict()}, checkpoint_path)

    onnx_path = tmp_path / "model.onnx"
    export_onnx(
        str(checkpoint_path), str(onnx_path), str(keys_path),
        img_width=128, num_threads=1,
    )

    properties = {prop.key: prop.value for prop in onnx.load(str(onnx_path)).metadata_props}
    assert properties["img_height"] == "32"

    assert RecognitionEngine(
        checkpoint_path, keys_path, backend="pytorch"
    ).img_height == 32
    assert RecognitionEngine(
        onnx_path, keys_path, backend="onnx"
    ).img_height == 32

    image_path = tmp_path / "line.png"
    Image.new("RGB", (96, 32), "white").save(image_path)
    images, _, _ = next(iter(build_inference_loader([str(image_path)], 3, 32, 1, 0)))
    assert images.shape[2] == 32
