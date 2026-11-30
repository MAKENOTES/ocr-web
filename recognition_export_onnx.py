"""
recognition_export_onnx.py — 将训练好的 CRNN PyTorch 模型导出为 ONNX 格式 (修复版)
=====================================================================
修复问题:
  1. GRU 的 h0 在 batch_size=1 时被 trace 为常量，导致 batch>1 推理时
     hidden state 形状不匹配，反向 GRU 输出错乱 → 字符重复（如 "乙乙方"）
  2. ONNX 不支持 img_widths 的 Python for-loop 动态计算，
     改用纯 tensor 算术使有效长度可导出
  3. 双向 GRU 必须接收 sequence_lens，彻底跳过每张图片的右侧 padding

解决方案:
  用 OnnxExportWrapper 包装原始模型:
  - h0 改为由输入 batch 维度动态构建（expand 而非 zeros(b,...)）
  - img_widths 作为第二个输入传入 ONNX，驱动 GRU sequence_lens 和输出 mask
  - CNN 宽度下采样公式用 torch 算术替代 Python int 循环

用法:
    .venv/bin/python recognition_export_onnx.py --model_path recognition/checkpoints/<model>.pth

依赖:
    pip install onnx onnxruntime onnxsim
"""

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import os
import numpy as np
import argparse
import hashlib

# ---- 路径修正 ----
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from recognition.models.model import CRNN
from recognition.components.converter import LabelConverter
from recognition.components.dataset import CNN_RIGHT_CONTEXT
from recognition.components.preprocessing import MIN_IMAGE_WIDTH
from recognition.config import IMG_HEIGHT
from recognition.utils.checkpoint import (
    extract_state_dict,
    infer_img_height,
    infer_num_channels,
)


class _OnnxLengthAwareGRU(torch.autograd.Function):
    """仅供导出：将完整的长度感知 BiGRU 映射到标准 ONNX GRU。

    trace 的前向仍执行原始 GRU；symbolic 直接写入 sequence_lens，避免
    PackPadded/PadPacked 中间节点和通用 RNN 导出器的 batch 警告。
    不注册全局 symbolic，也不参与训练模型的前向或反向传播。
    """

    @staticmethod
    def forward(ctx, conv, lengths, h0, hidden_size, *weights):
        packed = pack_padded_sequence(conv, lengths.cpu(), enforce_sorted=False)
        # 与 nn.GRU 的 PackedSequence 路径使用相同 ATen 算子，显式传入权重，
        # 避免在 autograd.Function 中捕获模块参数或 trace Python 形状检查。
        sorted_h0 = h0.index_select(1, packed.sorted_indices)
        packed_output, _ = torch.ops.aten.gru.data(
            packed.data, packed.batch_sizes, sorted_h0, list(weights),
            True, 1, 0.0, False, True,
        )
        output, _ = torch.ops.aten._pad_packed_sequence.default(
            packed_output, packed.batch_sizes, False, 0.0, conv.size(0),
        )
        return output.index_select(1, packed.unsorted_indices)

    @staticmethod
    def symbolic(g, conv, lengths, h0, hidden_size, *weights):
        def constant(values):
            return g.op("Constant", value_t=torch.tensor(values, dtype=torch.long))

        def reorder(weight):
            # PyTorch: reset/update/new；ONNX: update/reset/new。
            gates = [
                g.op("Slice", weight, constant([start * hidden_size]),
                     constant([end * hidden_size]), constant([0]))
                for start, end in ((1, 2), (0, 1), (2, 3))
            ]
            return g.op("Concat", *gates, axis_i=0)

        directions = []
        for offset in (0, 4):
            w_ih, w_hh, b_ih, b_hh = [reorder(w) for w in weights[offset:offset + 4]]
            bias = g.op("Concat", b_ih, b_hh, axis_i=0)
            directions.append([
                g.op("Unsqueeze", value, constant([0]))
                for value in (w_ih, w_hh, bias)
            ])
        w, r, bias = [g.op("Concat", forward, reverse, axis_i=0)
                      for forward, reverse in zip(*directions)]
        output, _ = g.op(
            "GRU", conv, w, r, bias, g.op("Cast", lengths, to_i=6), h0,
            hidden_size_i=hidden_size, direction_s="bidirectional",
            linear_before_reset_i=1, outputs=2,
        )
        # ONNX [T,2,B,H] → CRNN [T,B,2H]，保留动态 T/B。
        output = g.op("Transpose", output, perm_i=[0, 2, 1, 3])
        return g.op("Reshape", output, constant([0, 0, -1]), allowzero_i=0)


class OnnxExportWrapper(torch.nn.Module):
    """
    ONNX 导出专用包装器。

    解决三个核心问题:
    1. h0 动态化: 用 expand 从 [num_layers*2, 1, hidden] 广播到任意 batch，
       避免 trace 时 batch 维度被烧死为常量。
    2. img_widths 支持: 将 _calc_cnn_output_width 的 Python 循环
       替换为纯 tensor 算术，使 padding mask 对 ONNX 可见。
    3. 导出时直接生成带 sequence_lens 的 ONNX GRU；普通 PyTorch 前向
       仍使用 PackedSequence，正反向均跳过每张图片右侧的 batch padding。
    """

    def __init__(self, crnn_model: CRNN, output_type: str = "log_probs"):
        super().__init__()
        if output_type not in ("log_probs", "logits"):
            raise ValueError(f"未知 output_type: {output_type}")
        self.output_type = output_type
        self.cnn = crnn_model.cnn
        self.cnn_dropout = crnn_model.cnn_dropout
        self.rnn = crnn_model.rnn
        if (self.rnn.num_layers != 1 or not self.rnn.bidirectional
                or not self.rnn.bias or self.rnn.batch_first):
            raise ValueError("ONNX 导出需要单层、带 bias、batch_first=False 的双向 GRU")
        self.rnn_dropout = crnn_model.rnn_dropout
        self.embedding = crnn_model.embedding

        # 预计算 h0 模板: [num_layers * num_directions, 1, hidden_size]
        num_layers = self.rnn.num_layers
        num_directions = 2 if self.rnn.bidirectional else 1
        hidden_size = self.rnn.hidden_size
        # 注册为 buffer（不参与梯度，但会随 .to(device) 移动）
        self.register_buffer(
            'h0_template',
            torch.zeros(num_layers * num_directions, 1, hidden_size)
        )

    @staticmethod
    def _calc_cnn_width_tensor(pixel_widths: torch.Tensor) -> torch.Tensor:
        """
        纯 tensor 运算版本的 CNN 宽度下采样计算。
        对应 MobileFeatureExtractor: stem(s=2,p=1,k=3) → pool(k=2,s=2)

        stem: w = floor((W + 2*1 - 3) / 2) + 1 = floor((W - 1) / 2) + 1
        pool: w = floor((w_stem - 2) / 2) + 1
        """
        # stem: Conv2d(k=3, s=2, p=1)
        w = (pixel_widths + 2 * 1 - 3) // 2 + 1
        # pool: MaxPool2d(k=2, s=2)
        w = (w - 2) // 2 + 1
        return w

    def forward(self, input: torch.Tensor, img_widths: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input:      [B, C, 48, W] 图像张量（含 padding）
            img_widths: [B] 每张图片 padding 前的真实像素宽度 (int32/int64)
        Returns:
            output:     [SeqLen, B, NumClasses] log_probs 或 logits
        """
        # ---- CNN ----
        conv = self.cnn(input)           # [B, 256, 1, W/4]
        conv = conv.squeeze(2)           # [B, 256, W/4]
        conv = conv.permute(2, 0, 1)     # [SeqLen, B, 256]
        conv = self.cnn_dropout(conv)

        b = conv.size(1)
        seq_len = conv.size(0)

        # ---- h0: 动态 batch（关键修复） ----
        # expand 不分配新内存，ONNX 能正确处理动态 batch 维
        h0 = self.h0_template.expand(-1, b, -1).contiguous()

        # ---- 每个样本的有效序列长度 ----
        real_seq_lens = self._calc_cnn_width_tensor(img_widths.long())
        real_seq_lens = real_seq_lens.clamp(min=1, max=seq_len)

        # ---- 长度感知 GRU ----
        if torch.onnx.is_in_onnx_export():
            weights = [
                getattr(self.rnn, f"{name}_l0{suffix}")
                for suffix in ("", "_reverse")
                for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
            ]
            rnn_out = _OnnxLengthAwareGRU.apply(
                conv, real_seq_lens, h0, self.rnn.hidden_size, *weights,
            )
        else:
            packed_conv = pack_padded_sequence(
                conv, real_seq_lens.detach().cpu(), enforce_sorted=False,
            )
            packed_rnn_out, _ = self.rnn(packed_conv, h0)
            rnn_out, _ = pad_packed_sequence(packed_rnn_out, total_length=seq_len)
        rnn_out = self.rnn_dropout(rnn_out)
        output = self.embedding(rnn_out)  # [SeqLen, B, n_class]

        # 屏蔽 padding 区域的 logits
        # 将 padding 位置所有类别设为 -1e9，blank (idx=0) 设为 0
        time_indices = torch.arange(seq_len, device=conv.device).unsqueeze(1)
        padding_mask = time_indices >= real_seq_lens.unsqueeze(0)
        mask_expanded = padding_mask.unsqueeze(2)  # [SeqLen, B, 1]
        neg_inf = torch.full_like(output, -1e9)
        neg_inf[:, :, 0] = 0.0  # blank 位保持 0
        output = torch.where(mask_expanded, neg_inf, output)

        # greedy CTC 的 argmax 不依赖 LogSoftmax，可显式导出 logits 减少 CPU 运算。
        return output if self.output_type == "logits" else F.log_softmax(output, dim=2)


def export_onnx(model_path: str, output_path: str, keys_path: str,
                img_height: int | None = None, img_width: int = 256,
                output_type: str = "log_probs", num_threads: int = 1):
    """
    将 PyTorch CRNN 模型导出为 ONNX 格式。
    """
    print("=" * 60)
    print("CRNN 模型 → ONNX 导出工具 (修复版)")
    print("=" * 60)

    if num_threads < 1:
        raise ValueError("num_threads 必须大于 0")
    torch.set_num_threads(num_threads)
    torch.manual_seed(20260908)
    device = torch.device("cpu")

    # 1. 加载模型
    print(f"\n[1/5] 加载 PyTorch 模型: {model_path}")
    converter = LabelConverter(keys_path)
    num_classes = converter.num_classes

    checkpoint = torch.load(model_path, map_location=device)
    state_dict = extract_state_dict(checkpoint)
    num_channels = infer_num_channels(state_dict)
    # 高度必须与权重结构一致：48 高权重含 block4，32 高权重不含。
    checkpoint_height = infer_img_height(state_dict, default=IMG_HEIGHT)
    if img_height is None:
        img_height = checkpoint_height
    elif img_height != checkpoint_height:
        raise ValueError(
            f"img_height={img_height} 与权重结构高度 {checkpoint_height} 不一致"
        )
    model = CRNN(img_height=img_height, nc=num_channels, n_class=num_classes)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    print(f"    类别数: {num_classes}")
    print(f"    输入通道: {num_channels} ({'RGB' if num_channels == 3 else '灰度'})")
    print(f"    输入高度: {img_height} px")

    # 2. 包装模型
    print(f"[2/5] 包装模型 (OnnxExportWrapper)")
    wrapper = OnnxExportWrapper(model, output_type=output_type)
    wrapper.eval()
    wrapper.to(device)

    if img_width < MIN_IMAGE_WIDTH + CNN_RIGHT_CONTEXT:
        raise ValueError(
            f"img_width 至少为 {MIN_IMAGE_WIDTH + CNN_RIGHT_CONTEXT}，"
            "需要容纳最窄图片和 CNN 右侧背景保护区"
        )

    # 3. 准备混合有效宽度输入，确保 sequence_lens 进入导出图。
    export_batch = 2
    print(f"[3/5] 准备虚拟输入 ({export_batch}, {num_channels}, {img_height}, {img_width})")
    dummy_input = torch.randn(export_batch, num_channels, img_height, img_width, device=device)
    max_valid_width = img_width - CNN_RIGHT_CONTEXT
    dummy_widths = torch.tensor(
        [max(MIN_IMAGE_WIDTH, max_valid_width // 2), max_valid_width],
        dtype=torch.long,
        device=device,
    )

    # 4. 导出 ONNX
    print(f"[4/5] 导出 ONNX 到: {output_path}")
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    torch.onnx.export(
        wrapper,
        (dummy_input, dummy_widths),
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input", "img_widths"],
        output_names=["output"],
        dynamic_axes={
            "input":      {0: "batch_size", 3: "width"},
            "img_widths": {0: "batch_size"},
            "output":     {0: "seq_len", 1: "batch_size"},
        },
        verbose=False,
        dynamo=False,
    )
    print(f"    ✓ 基础 ONNX 导出完成")

    # 图结构检查不能依赖可选的 onnxsim 是否安装。
    import onnx
    graph_model = onnx.load(output_path)
    onnx.checker.check_model(graph_model)
    gru_nodes = [node for node in graph_model.graph.node if node.op_type == "GRU"]
    if len(gru_nodes) != 1 or len(gru_nodes[0].input) <= 4 or not gru_nodes[0].input[4]:
        raise RuntimeError("导出的 ONNX GRU 缺少 sequence_lens 输入")

    # 5. onnxsim 简化
    print(f"[5/5] 尝试使用 onnx-simplifier 进行图优化...")
    try:
        import onnx
        from onnxsim import simplify

        model_onnx = onnx.load(output_path)
        onnx.checker.check_model(model_onnx)

        gru_nodes = [node for node in model_onnx.graph.node if node.op_type == "GRU"]
        if len(gru_nodes) != 1 or len(gru_nodes[0].input) <= 4 or not gru_nodes[0].input[4]:
            raise RuntimeError("导出的 ONNX GRU 缺少 sequence_lens 输入")

        model_simplified, check = simplify(model_onnx)
        if check:
            simplified_gru_nodes = [
                node for node in model_simplified.graph.node if node.op_type == "GRU"
            ]
            if (
                len(simplified_gru_nodes) != 1
                or len(simplified_gru_nodes[0].input) <= 4
                or not simplified_gru_nodes[0].input[4]
            ):
                raise RuntimeError("简化后的 ONNX GRU 丢失 sequence_lens 输入")
            onnx.save(model_simplified, output_path)
            size_mb = os.path.getsize(output_path) / 1024 / 1024
            print(f"    ✓ 简化成功！模型大小: {size_mb:.1f} MB")
        else:
            print("    ⚠ 简化校验失败，保留原始 ONNX")
    except ImportError:
        print("    ⚠ onnxsim 未安装，跳过简化步骤")
        print("    → 安装命令: pip install onnxsim")

    graph_model = onnx.load(output_path)
    with open(keys_path, "rb") as keys_file:
        keys_hash = hashlib.sha256(keys_file.read()).hexdigest()
    onnx.helper.set_model_props(graph_model, {
        "output_type": output_type, "output_layout": "TBC",
        "keys_sha256": keys_hash, "num_channels": str(num_channels),
        "img_height": str(img_height),
        "cnn_right_context": str(CNN_RIGHT_CONTEXT),
    })
    onnx.save(graph_model, output_path)

    # ---- 验证：对比 PyTorch 与 ONNX 在不同 batch_size 下的输出 ----
    print(f"\n[验证] 对比 PyTorch 与 ONNX 输出...")
    try:
        import onnxruntime as ort

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = num_threads
        sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        ort_session = ort.InferenceSession(output_path, sess_options=sess_options,
                                           providers=["CPUExecutionProvider"])

        width_cases = {
            1: [max_valid_width],
            4: [
                max(MIN_IMAGE_WIDTH, max_valid_width // 4),
                max(MIN_IMAGE_WIDTH, max_valid_width // 2),
                max(MIN_IMAGE_WIDTH, max_valid_width * 3 // 4),
                max_valid_width,
            ],
        }
        # 同时验证不同 batch 和不同实际张量宽度，防止 trace 固化 shape。
        for test_batch, valid_widths in width_cases.items():
            test_width = img_width if test_batch == 1 else img_width + 80
            test_input = torch.randn(test_batch, num_channels, img_height, test_width, device=device)
            test_widths = torch.tensor(valid_widths, dtype=torch.long)

            # PyTorch (原始模型，带 img_widths)
            with torch.no_grad():
                pt_output = model(test_input, img_widths=test_widths).numpy()

            # ONNX Runtime
            ort_inputs = {
                "input": test_input.numpy(),
                "img_widths": test_widths.numpy(),
            }
            ort_output = ort_session.run(None, ort_inputs)[0]

            comparable_output = ort_output
            if output_type == "logits":
                comparable_output = torch.log_softmax(torch.from_numpy(ort_output), dim=2).numpy()
            max_err = np.max(np.abs(pt_output - comparable_output))
            status = "✓" if max_err < 1e-3 else "⚠"
            print(
                f"    batch={test_batch}, widths={valid_widths}: "
                f"最大误差 {max_err:.2e} {status}"
            )
            if max_err >= 1e-3:
                raise RuntimeError(
                    f"PyTorch/ONNX 输出不一致: batch={test_batch}, max_err={max_err:.2e}"
                )

    except ImportError:
        print("    ⚠ onnxruntime 未安装，跳过验证")

    # ---- Benchmark ----
    print(f"\n[Benchmark] 速度对比 (CPU, 5次预热 + 20次计时)...")
    try:
        import onnxruntime as ort
        import time

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = num_threads
        sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        ort_session = ort.InferenceSession(output_path, sess_options=sess_options,
                                           providers=["CPUExecutionProvider"])

        bench_input = torch.randn(1, num_channels, img_height, img_width, device=device)
        bench_widths = torch.full((1,), img_width - CNN_RIGHT_CONTEXT, dtype=torch.long)
        ort_inputs = {
            "input": bench_input.numpy(),
            "img_widths": bench_widths.numpy(),
        }

        # PyTorch
        for _ in range(5):
            with torch.no_grad():
                model(bench_input, img_widths=bench_widths)
        t0 = time.perf_counter()
        for _ in range(20):
            with torch.no_grad():
                model(bench_input, img_widths=bench_widths)
        pt_time = (time.perf_counter() - t0) / 20 * 1000

        # ONNX
        for _ in range(5):
            ort_session.run(None, ort_inputs)
        t0 = time.perf_counter()
        for _ in range(20):
            ort_session.run(None, ort_inputs)
        ort_time = (time.perf_counter() - t0) / 20 * 1000

        print(f"    PyTorch (CPU):    {pt_time:.1f} ms/张")
        print(f"    ONNX Runtime:     {ort_time:.1f} ms/张")
        print(f"    加速比:           {pt_time/ort_time:.2f}x")

    except Exception as e:
        print(f"    Benchmark 失败: {e}")

    print(f"\n{'='*60}")
    print(f"✓ 导出完成: {output_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="导出动态宽度、长度感知的 CRNN ONNX")
    parser.add_argument("--model_path", default="recognition/checkpoints/ocr_exp_1790169909626811297/epoch_655.pth")
    parser.add_argument("--output_path", default="best_recognition.onnx")
    parser.add_argument("--keys_path", default="recognition/keys.txt")
    parser.add_argument("--img_height", type=int, default=None,
                        help="输入高度；默认按权重结构自动识别 32/48")
    parser.add_argument("--img_width", type=int, default=256, help="trace 样例宽度，不限制部署宽度")
    parser.add_argument("--output_type", choices=["log_probs", "logits"], default="log_probs",
                        help="logits 适用于 greedy 解码；需要概率/CTC loss 时保留 log_probs")
    parser.add_argument("--num_threads", type=int, default=1)
    args = parser.parse_args()
    export_onnx(**vars(args))
