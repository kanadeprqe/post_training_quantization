# pytorch_to_onnx_converter.py
# Convert PyTorch model to ONNX format
# Dependencies: pip install torch torchvision onnx onnxruntime

import os
import torch
import torch.nn as nn
from torchvision import models
import numpy as np
import onnx
import onnxruntime as ort


# class MobileNetV2PyTorch(nn.Module):
#     def __init__(self, num_classes=2, freeze_backbone=False):
#         super(MobileNetV2PyTorch, self).__init__()
#         self.backbone = models.mobilenet_v2(weights=None, width_mult=0.25)
#         if freeze_backbone:
#             for param in self.backbone.parameters():
#                 param.requires_grad = False
#         self.backbone.classifier = nn.Identity()
#         feature_dim = 1280
#         self.classifier = nn.Sequential(
#             nn.AdaptiveAvgPool2d((1, 1)),
#             nn.Flatten(),
#             nn.Linear(feature_dim, num_classes),
#         )
#
#     def forward(self, x):
#         features = self.backbone.features(x)
#         return self.classifier(features)


# class MobileNetV2PyTorch(nn.Module):
#     """MobileNetV2 for binary classification"""
#
#     def __init__(self, num_classes=2, freeze_backbone=False):
#         super(MobileNetV2PyTorch, self).__init__()
#
#         self.backbone = models.mobilenet_v2(weights=None, width_mult=0.05)
#
#         if freeze_backbone:
#             for param in self.backbone.parameters():
#                 param.requires_grad = False
#             print("Backbone frozen - only training classifier head")
#
#         self.backbone.features = self.backbone.features[:4]
#         self.backbone.classifier = nn.Identity()
#
#         feature_dim = int(8)  # 320 ×0.25
#
#         self.classifier = nn.Sequential(
#             nn.AdaptiveAvgPool2d((1, 1)),
#             nn.Flatten(),
#             nn.Linear(feature_dim, num_classes, bias=False),
#         )
#
#     def forward(self, x):
#         features = self.backbone.features(x)
#         output = self.classifier(features)
#         return output


class DepthwiseSeparableConv(nn.Module):
    """Depthwise Separable Convolution: Core component of MobileNetV1"""

    def __init__(self, in_channels, out_channels, stride=1):
        super(DepthwiseSeparableConv, self).__init__()

        # Depthwise Convolution
        self.depthwise = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=3, stride=stride, padding=1,
            groups=in_channels, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU6(inplace=True)

        # Pointwise Convolution
        self.pointwise = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=1, stride=1, padding=0, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn1(x)
        x = self.relu1(x)

        x = self.pointwise(x)
        x = self.bn2(x)
        x = self.relu2(x)
        return x


class TinyMobileNetV1(nn.Module):
    """Ultra-lightweight MobileNetV1 designed for microcontrollers like Arduino"""

    def __init__(self, num_classes=2, width_mult=0.05, num_layers=3):
        super(TinyMobileNetV1, self).__init__()

        # Calculate channel numbers (apply width_mult)
        def make_divisible(ch, divisor=8):
            return int(ch * width_mult)

        # First layer: Standard convolution
        self.first_conv = nn.Sequential(
            nn.Conv2d(3, make_divisible(32), kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(make_divisible(32)),
            nn.ReLU6(inplace=True)
        )

        # Build depthwise separable convolution layers
        layers = []
        in_ch = make_divisible(32)

        # Layer configurations: (out_channels, stride)
        configs = [
            (64, 1),  # Layer 1
            (128, 2),  # Layer 2 (downsample)
            (128, 1),  # Layer 3
            (256, 2),  # Layer 4 (downsample)
            (256, 1),  # Layer 5
            (512, 2),  # Layer 6 (downsample)
        ]

        # Use only first num_layers
        for i in range(min(num_layers, len(configs))):
            out_ch, stride = configs[i]
            out_ch = make_divisible(out_ch)
            layers.append(DepthwiseSeparableConv(in_ch, out_ch, stride))
            in_ch = out_ch

        self.features = nn.Sequential(*layers)
        self.final_channels = in_ch

        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(self.final_channels, num_classes, bias=False),
        )

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)

    def forward(self, x):
        x = self.first_conv(x)
        x = self.features(x)
        x = self.classifier(x)
        return x


# Usage examples and different configurations
def build_model(config='mini'):
    """Create TinyMobileNetV1 with different complexity levels"""

    configs = {
        'ultra_tiny': {
            'width_mult': 0.1,
            'num_layers': 2,
            'description': 'Ultra lightweight for strictest memory constraints'
        },
        'tiny': {
            'width_mult': 0.1,
            'num_layers': 3,
            'description': 'Lightweight, balanced performance and size'
        },
        'small': {
            'width_mult': 0.1,
            'num_layers': 4,
            'description': 'Small size, better feature extraction capability'
        },
        'mini': {
            'width_mult': 0.1,
            'num_layers': 5,
            'description': 'Mini size, approaching practical performance'
        }
    }

    if config not in configs:
        raise ValueError(f"Available configs: {list(configs.keys())}")

    cfg = configs[config]
    print(f"Creating {config} model: {cfg['description']}")

    return TinyMobileNetV1(
        num_classes=2,
        width_mult=cfg['width_mult'],
        num_layers=cfg['num_layers']
    )



def convert_pytorch_to_onnx():
    """Convert PyTorch model to ONNX format"""

    # File paths
    # model_path = r"D:\code\Quantization\DSG\post_training_quantization\VWW\models_new\val=82.20\best_model_weights.pth"
    # onnx_path = r"/post_training_quantization/VWW/models_new/val=82.20/model.onnx"

    model_path = r"D:\code\Quantization\DSG\post_training_quantization\VWW\models_new\0711_lre-2_decay_7635\0711_best_model_weights.pth"
    onnx_path = r"D:\code\Quantization\DSG\post_training_quantization\VWW\models_new\0711_lre-2_decay_7635\0711.onnx"

    # Create output directory
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)

    print("Starting PyTorch to ONNX conversion...")

    # Load PyTorch model
    try:
        # model = MobileNetV2PyTorch(num_classes=2)
        model = build_model()
        state_dict = torch.load(model_path, map_location="cpu")
        model.load_state_dict(state_dict)
        model.eval()
        print("PyTorch model loaded successfully")
    except Exception as e:
        print(f"Failed to load PyTorch model: {e}")
        return False

    # Export to ONNX
    try:
        dummy_input = torch.randn(1, 3, 96, 96)

        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch"},
                "output": {0: "batch"}
            },
            opset_version=13,
            export_params=True,
            do_constant_folding=True,
            verbose=False
        )
        print("ONNX model exported successfully")
    except Exception as e:
        print(f"ONNX export failed: {e}")
        return False

    # Verify ONNX model
    if verify_onnx_model(onnx_path):
        print("ONNX model verification passed")
    else:
        print("ONNX model verification failed")
        return False

    # Compare outputs
    if compare_outputs(model, onnx_path, dummy_input):
        print("PyTorch and ONNX outputs match")
    else:
        print("PyTorch and ONNX outputs differ")

    return True


def verify_onnx_model(onnx_path):
    """Verify ONNX model validity"""
    try:
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        return True
    except Exception as e:
        print(f"ONNX model verification failed: {e}")
        return False


def compare_outputs(pytorch_model, onnx_path, dummy_input):
    """Compare PyTorch and ONNX model outputs"""
    try:
        # PyTorch inference
        with torch.no_grad():
            pytorch_output = pytorch_model(dummy_input).numpy()

        # ONNX inference
        ort_session = ort.InferenceSession(onnx_path)
        onnx_output = ort_session.run(None, {"input": dummy_input.numpy()})[0]

        # Calculate difference
        diff = np.abs(pytorch_output - onnx_output)
        max_diff = np.max(diff)

        print(f"Max difference: {max_diff:.8f}")

        tolerance = 1e-5
        if max_diff < tolerance:
            return True
        else:
            return False

    except Exception as e:
        print(f"Output comparison failed: {e}")
        return False


def main():
    """Main function"""
    print("PyTorch to ONNX Converter")

    # Check dependencies
    try:
        import torch
        import onnx
        import onnxruntime
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Please install: pip install torch torchvision onnx onnxruntime")
        return

    # Execute conversion
    success = convert_pytorch_to_onnx()

    if success:
        print("Conversion completed successfully")
    else:
        print("Conversion failed")


if __name__ == "__main__":
    main()