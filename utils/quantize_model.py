#*
# @file Different utility functions
# Copyright (c) Yaohui Cai, Zhewei Yao, Zhen Dong, Amir Gholami
# All rights reserved.
# This file is part of ZeroQ repository.
#
# ZeroQ is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# ZeroQ is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with ZeroQ repository.  If not, see <http://www.gnu.org/licenses/>.
#*


import copy
import argparse
import torch.nn as nn
# from quantization_utils.quant_modules import Quant_Conv2d, Quant_Linear, QuantAct

# Python 版本兼容性处理
try:
    from typing import Dict, Any, Optional, List, Tuple
except ImportError:
    Dict = dict
    Any = object
    Optional = object
    List = list
    Tuple = tuple

from .quantization_utils.quant_modules import *


def quantize_model(model, act_q_method='minmax', w_bit=8, a_bit=8, debug=False):
    """
    Enhanced recursive quantization for complex architectures like MobileNetV2
    """
    if debug:
        print(f"Processing: {type(model).__name__}")

    if isinstance(model, nn.Conv2d):
        quant_mod = Quant_Conv2d(weight_bit=w_bit)
        quant_mod.set_param(model)
        if debug:
            print(f"  -> Quantized Conv2d: {model.in_channels}->{model.out_channels}")
        return quant_mod

    elif isinstance(model, nn.Linear):
        quant_mod = Quant_Linear(weight_bit=w_bit)
        quant_mod.set_param(model)
        if debug:
            print(f"  -> Quantized Linear: {model.in_features}->{model.out_features}")
        return quant_mod

    elif isinstance(model, (nn.ReLU, nn.ReLU6)):
        quant_act = nn.Sequential(
            model,
            QuantAct(activation_bit=a_bit, act_q_method=act_q_method)
        )
        if debug:
            print(f"  -> Quantized {type(model).__name__}")
        return quant_act

    # BatchNorm层保持不变
    elif isinstance(model, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        if debug:
            print(f"  -> Keeping BatchNorm unchanged")
        return model

    # Dropout等层保持不变
    elif isinstance(model, (nn.Dropout, nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d,
                            nn.AvgPool2d, nn.MaxPool2d, nn.Flatten)):
        if debug:
            print(f"  -> Keeping {type(model).__name__} unchanged")
        return model

    # Sequential的智能处理
    elif isinstance(model, nn.Sequential):
        return quantize_sequential_smart(model, act_q_method=act_q_method,
                                         w_bit=w_bit, a_bit=a_bit, debug=debug)

    # 自定义模块的处理（如ConvBNActivation, InvertedResidual等）
    else:
        return quantize_custom_module(model, act_q_method=act_q_method,
                                      w_bit=w_bit, a_bit=a_bit, debug=debug)


def quantize_sequential_smart(sequential_model, act_q_method='minmax', w_bit=8, a_bit=8, debug=False):
    if debug:
        print(f"  Processing Sequential with {len(list(sequential_model.children()))} layers")

    layers = list(sequential_model.children())
    quantized_layers = []

    i = 0
    while i < len(layers):
        current_layer = layers[i]

        if debug:
            print(f"    [{i}] {type(current_layer).__name__}")

        pattern_handled, skip_count = handle_layer_patterns(
            layers, i, quantized_layers, act_q_method, w_bit, a_bit, debug
        )

        if pattern_handled:
            i += skip_count
        else:
            quantized_layer = quantize_model(current_layer, act_q_method=act_q_method,
                                             w_bit=w_bit, a_bit=a_bit, debug=debug)
            quantized_layers.append(quantized_layer)
            i += 1

    return nn.Sequential(*quantized_layers)


def handle_layer_patterns(layers: List[nn.Module], start_idx: int, quantized_layers: List[nn.Module],
                          act_q_method: str, w_bit: int, a_bit: int, debug: bool) -> Tuple[bool, int]:
    """处理常见的层模式组合"""
    current = layers[start_idx]

    # 模式1: Conv + BN + Activation
    if (isinstance(current, nn.Conv2d) and
            start_idx + 2 < len(layers) and
            isinstance(layers[start_idx + 1], (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) and
            isinstance(layers[start_idx + 2], (nn.ReLU, nn.ReLU6))):

        if debug:
            print(f"      Pattern: Conv + BN + Activation")

        quant_conv = Quant_Conv2d(weight_bit=w_bit)
        quant_conv.set_param(current)
        quantized_layers.append(quant_conv)
        if debug:
            print(f"      -> Quantized Conv2d: {current.in_channels}->{current.out_channels}")

        # 保持BN
        quantized_layers.append(layers[start_idx + 1])
        if debug:
            print(f"      -> Keeping BatchNorm unchanged")

        activation = layers[start_idx + 2]
        quant_act = nn.Sequential(activation, QuantAct(activation_bit=a_bit, act_q_method=act_q_method))
        quantized_layers.append(quant_act)
        if debug:
            print(f"      -> Quantized {type(activation).__name__}")

        return True, 3

    # 模式2: Conv + BN (无激活函数，如残差连接的末端)
    elif (isinstance(current, nn.Conv2d) and
          start_idx + 1 < len(layers) and
          isinstance(layers[start_idx + 1], (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) and
          (start_idx + 2 >= len(layers) or
           not isinstance(layers[start_idx + 2], (nn.ReLU, nn.ReLU6)))):

        if debug:
            print(f"      Pattern: Conv + BN (no activation)")

        quant_conv = Quant_Conv2d(weight_bit=w_bit)
        quant_conv.set_param(current)
        quantized_layers.append(quant_conv)
        if debug:
            print(f"      -> Quantized Conv2d: {current.in_channels}->{current.out_channels}")

        quantized_layers.append(layers[start_idx + 1])
        if debug:
            print(f"      -> Keeping BatchNorm unchanged")

        return True, 2

    # 模式3: Conv + Activation (无BN)
    elif (isinstance(current, nn.Conv2d) and
          start_idx + 1 < len(layers) and
          isinstance(layers[start_idx + 1], (nn.ReLU, nn.ReLU6))):

        if debug:
            print(f"      Pattern: Conv + Activation")

        quant_conv = Quant_Conv2d(weight_bit=w_bit)
        quant_conv.set_param(current)
        quantized_layers.append(quant_conv)
        if debug:
            print(f"      -> Quantized Conv2d: {current.in_channels}->{current.out_channels}")

        activation = layers[start_idx + 1]
        quant_act = nn.Sequential(activation, QuantAct(activation_bit=a_bit, act_q_method=act_q_method))
        quantized_layers.append(quant_act)
        if debug:
            print(f"      -> Quantized {type(activation).__name__}")

        return True, 2

    # 模式4: Linear + Activation
    elif (isinstance(current, nn.Linear) and
          start_idx + 1 < len(layers) and
          isinstance(layers[start_idx + 1], (nn.ReLU, nn.ReLU6))):

        if debug:
            print(f"      Pattern: Linear + Activation")

        quant_linear = Quant_Linear(weight_bit=w_bit)
        quant_linear.set_param(current)
        quantized_layers.append(quant_linear)
        if debug:
            print(f"      -> Quantized Linear: {current.in_features}->{current.out_features}")

        activation = layers[start_idx + 1]
        quant_act = nn.Sequential(activation, QuantAct(activation_bit=a_bit, act_q_method=act_q_method))
        quantized_layers.append(quant_act)
        if debug:
            print(f"      -> Quantized {type(activation).__name__}")

        return True, 2

    return False, 0


def quantize_custom_module(model, act_q_method='minmax', w_bit=8, a_bit=8, debug=False):
    module_name = type(model).__name__
    if debug:
        print(f"  Processing custom module: {module_name}")

    # 特殊处理已知的模块类型
    if hasattr(model, '__dict__') and any(isinstance(getattr(model, attr, None), nn.Module)
                                          for attr in dir(model) if not attr.startswith('_')):

        quantized_module = copy.deepcopy(model)

        for name, child_module in model.named_children():
            if debug:
                print(f"    Quantizing child: {name} -> {type(child_module).__name__}")

            quantized_child = quantize_model(child_module, act_q_method=act_q_method,
                                             w_bit=w_bit, a_bit=a_bit, debug=debug)
            setattr(quantized_module, name, quantized_child)

            # 添加成功替换的打印信息
            if debug:
                if isinstance(child_module, nn.Conv2d):
                    print(f"    -> Quantized Conv2d child: {name}")
                elif isinstance(child_module, nn.Linear):
                    print(f"    -> Quantized Linear child: {name}")
                elif isinstance(child_module, (nn.ReLU, nn.ReLU6)):
                    print(f"    -> Quantized {type(child_module).__name__} child: {name}")
                elif isinstance(child_module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    print(f"    -> Keeping BatchNorm child unchanged: {name}")
                else:
                    print(f"    -> Processed custom child: {name}")

        return quantized_module

    else:
        quantized_module = copy.deepcopy(model)

        for attr_name in dir(model):
            if (not attr_name.startswith('_') and
                    not attr_name in ['training', 'dump_patches'] and
                    hasattr(model, attr_name)):

                attr_value = getattr(model, attr_name)
                if isinstance(attr_value, nn.Module):
                    if debug:
                        print(f"    Quantizing attribute: {attr_name} -> {type(attr_value).__name__}")

                    if 'norm' in attr_name.lower() and not isinstance(attr_value,
                                                                      (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                        continue

                    quantized_attr = quantize_model(attr_value, act_q_method=act_q_method,
                                                    w_bit=w_bit, a_bit=a_bit, debug=debug)
                    setattr(quantized_module, attr_name, quantized_attr)

                    # 添加成功替换的打印信息
                    if debug:
                        if isinstance(attr_value, nn.Conv2d):
                            print(f"    -> Quantized Conv2d attr: {attr_name}")
                        elif isinstance(attr_value, nn.Linear):
                            print(f"    -> Quantized Linear attr: {attr_name}")
                        elif isinstance(attr_value, (nn.ReLU, nn.ReLU6)):
                            print(f"    -> Quantized {type(attr_value).__name__} attr: {attr_name}")
                        elif isinstance(attr_value, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                            print(f"    -> Keeping BatchNorm attr unchanged: {attr_name}")
                        else:
                            print(f"    -> Processed custom attr: {attr_name}")

        return quantized_module


def freeze_model(model):
    """freeze the activation range"""
    if type(model) == QuantAct:
        model.fix()
    elif type(model) == nn.Sequential:
        mods = []
        for n, m in model.named_children():
            freeze_model(m)
    else:
        for attr in dir(model):
            mod = getattr(model, attr)
            if isinstance(mod, nn.Module) and 'norm' not in attr:
                freeze_model(mod)
        return model


def unfreeze_model(model):
    """unfreeze the activation range"""
    if type(model) == QuantAct:
        model.unfix()
    elif type(model) == nn.Sequential:
        mods = []
        for n, m in model.named_children():
            unfreeze_model(m)
    else:
        for attr in dir(model):
            mod = getattr(model, attr)
            if isinstance(mod, nn.Module) and 'norm' not in attr:
                unfreeze_model(mod)
        return model


def verify_quantization_replacement(original_model, quantized_model):
    """
    验证量化是否真的替换了原始层，而不仅仅是识别
    """
    print("=" * 60)
    print("量化替换验证报告")
    print("=" * 60)

    # 统计原始模型的层
    original_stats = {
        'conv2d': 0,
        'linear': 0,
        'relu': 0,
        'relu6': 0
    }

    # 统计量化模型的层
    quantized_stats = {
        'quant_conv2d': 0,
        'quant_linear': 0,
        'quant_act': 0,
        'original_conv2d': 0,  # 检查是否还有未替换的
        'original_linear': 0  # 检查是否还有未替换的
    }

    # 分析原始模型
    for name, module in original_model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            original_stats['conv2d'] += 1
        elif isinstance(module, torch.nn.Linear):
            original_stats['linear'] += 1
        elif isinstance(module, torch.nn.ReLU):
            original_stats['relu'] += 1
        elif isinstance(module, torch.nn.ReLU6):
            original_stats['relu6'] += 1

    # 分析量化模型


    for name, module in quantized_model.named_modules():
        if isinstance(module, Quant_Conv2d):
            quantized_stats['quant_conv2d'] += 1
        elif isinstance(module, Quant_Linear):
            quantized_stats['quant_linear'] += 1
        elif isinstance(module, QuantAct):
            quantized_stats['quant_act'] += 1
        elif isinstance(module, torch.nn.Conv2d):
            quantized_stats['original_conv2d'] += 1
            print(f"⚠️  发现未替换的Conv2d: {name}")
        elif isinstance(module, torch.nn.Linear):
            quantized_stats['original_linear'] += 1
            print(f"⚠️  发现未替换的Linear: {name}")

    # 打印对比结果
    print(f"\n📊 替换对比:")
    print(f"{'层类型':<15} {'原始模型':<10} {'量化模型':<10} {'状态':<10}")
    print("-" * 50)

    # Conv2d替换检查
    conv_status = "✅ 完全替换" if quantized_stats['original_conv2d'] == 0 else "❌ 部分未替换"
    print(f"{'Conv2d':<15} {original_stats['conv2d']:<10} {quantized_stats['quant_conv2d']:<10} {conv_status}")

    # Linear替换检查
    linear_status = "✅ 完全替换" if quantized_stats['original_linear'] == 0 else "❌ 部分未替换"
    print(f"{'Linear':<15} {original_stats['linear']:<10} {quantized_stats['quant_linear']:<10} {linear_status}")

    # 激活函数检查
    total_activations = original_stats['relu'] + original_stats['relu6']
    act_status = "✅ 已包装" if quantized_stats['quant_act'] > 0 else "❌ 未包装"
    print(f"{'激活函数':<15} {total_activations:<10} {quantized_stats['quant_act']:<10} {act_status}")

    # 总体评估
    print(f"\n🎯 总体评估:")
    if (quantized_stats['original_conv2d'] == 0 and
            quantized_stats['original_linear'] == 0 and
            quantized_stats['quant_conv2d'] == original_stats['conv2d'] and
            quantized_stats['quant_linear'] == original_stats['linear']):
        print("✅ 量化替换完全成功！所有可量化层都已正确替换。")
    else:
        print("⚠️  量化替换可能不完整，请检查上述详情。")

    return original_stats, quantized_stats


# 类型检查函数
def check_layer_types(model, model_name="Model"):
    """快速检查模型中的层类型"""
    print(f"\n🔍 {model_name} 层类型检查:")
    print("-" * 30)

    layer_types = {}
    for name, module in model.named_modules():
        layer_type = type(module).__name__
        if layer_type not in layer_types:
            layer_types[layer_type] = 0
        layer_types[layer_type] += 1

    # 按字母顺序排序并打印
    for layer_type in sorted(layer_types.keys()):
        count = layer_types[layer_type]
        print(f"  {layer_type:<20}: {count:>3}")

    return layer_types

# ========================================== BN Fold Test ==========================================

# def fold_bn_into_conv(conv, bn):
#     """
#     Fold BatchNorm parameters into Conv layer
#
#     Args:
#         conv: Conv2d layer
#         bn: BatchNorm2d layer
#     Returns:
#         Conv2d layer with folded BN parameters
#     """
#     # Get BN parameters
#     gamma = bn.weight.data
#     beta = bn.bias.data
#     mean = bn.running_mean.data
#     var = bn.running_var.data
#     eps = bn.eps
#
#     # Calculate folding parameters
#     std = torch.sqrt(var + eps)
#     weight_scale = gamma / std
#     bias_shift = beta - mean * weight_scale
#
#     # Create new conv layer
#     new_conv = copy.deepcopy(conv)
#
#     # Update conv weights
#     new_conv.weight.data = new_conv.weight.data * weight_scale.view(-1, 1, 1, 1)
#
#     # Update conv bias
#     if new_conv.bias is None:
#         new_conv.bias = nn.Parameter(bias_shift)
#     else:
#         new_conv.bias.data = new_conv.bias.data * weight_scale + bias_shift
#
#     return new_conv
#
#
# def simple_bn_fold(model):
#     """
#     Simple BN folding for quantized models
#
#     Args:
#         model: Quantized model with BN layers
#     Returns:
#         Model with BN layers folded into Conv layers
#     """
#     from utils.quantization_utils.quant_modules import Quant_Conv2d
#
#     # Extract model from DataParallel if needed
#     if isinstance(model, nn.DataParallel):
#         actual_model = model.module
#     else:
#         actual_model = model
#
#     folded_model = copy.deepcopy(actual_model)
#
#     # Find all modules
#     modules = list(folded_model.named_modules())
#
#     # Find Conv+BN pairs and fold them
#     for i, (name, module) in enumerate(modules):
#         if isinstance(module, (Quant_Conv2d, nn.Conv2d)):
#             # Look for next BN layer
#             for j in range(i + 1, min(i + 3, len(modules))):  # Look ahead max 2 layers
#                 next_name, next_module = modules[j]
#                 if isinstance(next_module, nn.BatchNorm2d):
#                     try:
#                         # Perform folding
#                         folded_conv = fold_bn_into_conv(module, next_module)
#
#                         # Replace conv layer
#                         _set_module(folded_model, name, folded_conv)
#
#                         # Replace BN with Identity
#                         _set_module(folded_model, next_name, nn.Identity())
#
#                         print(f"Folded: {name} + {next_name}")
#                         break
#
#                     except Exception as e:
#                         print(f"Failed to fold {name} + {next_name}: {e}")
#                         break
#
#                 elif isinstance(next_module, (Quant_Conv2d, nn.Conv2d)):
#                     # Stop if we hit another conv layer
#                     break
#
#     return folded_model
#
#
# def _set_module(model, module_name, new_module):
#     """Set module by name"""
#     parts = module_name.split('.')
#     current = model
#
#     for part in parts[:-1]:
#         if part.isdigit():
#             current = current[int(part)]
#         else:
#             current = getattr(current, part)
#
#     if parts[-1].isdigit():
#         current[int(parts[-1])] = new_module
#     else:
#         setattr(current, parts[-1], new_module)

def fold_bn_into_conv(conv, bn):
    """
    Fold BatchNorm parameters into Conv layer

    Args:
        conv: Conv2d layer
        bn: BatchNorm2d layer
    Returns:
        Conv2d layer with folded BN parameters
    """
    # Ensure inputs are valid
    if not isinstance(bn, nn.BatchNorm2d):
        raise ValueError("BN layer must be BatchNorm2d")

    # Get BN parameters
    gamma = bn.weight.data
    beta = bn.bias.data
    mean = bn.running_mean.data
    var = bn.running_var.data
    eps = bn.eps

    # Calculate folding parameters
    std = torch.sqrt(var + eps)
    weight_scale = gamma / std
    bias_shift = beta - mean * weight_scale

    # Create new conv layer
    new_conv = copy.deepcopy(conv)

    # Update conv weights
    new_conv.weight.data = new_conv.weight.data * weight_scale.view(-1, 1, 1, 1)

    # Update conv bias
    if new_conv.bias is None:
        new_conv.bias = nn.Parameter(bias_shift)
    else:
        new_conv.bias.data = new_conv.bias.data * weight_scale + bias_shift

    return new_conv


def simple_bn_fold(model):
    """
    Corrected BN folding for quantized models.
    Only folds if BN layer immediately follows a Conv layer.

    Args:
        model: Quantized model with BN layers
    Returns:
        Model with BN layers folded into Conv layers
    """

    # Extract model from DataParallel if needed
    if isinstance(model, nn.DataParallel):
        actual_model = model.module
    else:
        actual_model = model

    # Ensure model is in eval mode for correct BN statistics
    actual_model.eval()
    folded_model = copy.deepcopy(actual_model)

    # Get module list
    modules = list(folded_model.named_modules())

    # Find Conv+BN pairs and fold them (only direct adjacent pairs)
    folded_count = 0
    for i, (name, module) in enumerate(modules):
        # Check if it's a Conv layer and not the last layer
        if isinstance(module, (Quant_Conv2d, nn.Conv2d)) and i < len(modules) - 1:
            next_name, next_module = modules[i + 1]

            # Check if the next layer is immediately a BatchNorm2d
            if isinstance(next_module, nn.BatchNorm2d):
                try:
                    # Perform folding
                    folded_conv = fold_bn_into_conv(module, next_module)

                    # Replace conv layer
                    _set_module(folded_model, name, folded_conv)

                    # Replace BN with Identity
                    _set_module(folded_model, next_name, nn.Identity())

                    print(f"Folded: {name} + {next_name}")
                    folded_count += 1

                except Exception as e:
                    print(f"Failed to fold {name} + {next_name}: {e}")

    print(f"Successfully folded {folded_count} Conv-BN pairs")
    return folded_model


def _set_module(model, module_name, new_module):
    """Set module by name with improved error handling"""
    try:
        parts = module_name.split('.')
        current = model

        for part in parts[:-1]:
            if part.isdigit():
                current = current[int(part)]
            else:
                current = getattr(current, part)

        if parts[-1].isdigit():
            current[int(parts[-1])] = new_module
        else:
            setattr(current, parts[-1], new_module)

    except Exception as e:
        raise RuntimeError(f"Failed to set module {module_name}: {e}")