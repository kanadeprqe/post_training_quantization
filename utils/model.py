# -*- coding:utf-8 -*-
"""
Author: Daimin Tan
Date: 21-0-2025
Description: Import the pre-trained models
Version: V2.0.0
"""

import logging
import torch
from torchvision.models import resnet50, resnet18, mobilenet_v2, shufflenet_v2_x1_0,squeezenet1_0, vgg16_bn
import torchvision.models as models
import torch.nn as nn
from post_training_quantization.VWW.train import TinyMobileNetV1, build_model as build_tiny_mobilenet
import os
# import timm

class MobileNetV2PyTorch(nn.Module):
    """MobileNetV2 for binary classification"""

    def __init__(self, num_classes=2, freeze_backbone=False):
        super(MobileNetV2PyTorch, self).__init__()

        self.backbone = models.mobilenet_v2(weights=None, width_mult=0.25)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("Backbone frozen - only training classifier head")

        self.backbone.classifier = nn.Identity()

        feature_dim = int(1280)  # 320 ×0.25

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(feature_dim, num_classes),
        )

    def forward(self, x):
        features = self.backbone.features(x)
        output = self.classifier(features)
        return output


def create_model(arch, dataset='imagenet', pre_trained=True, hub_dir=None):

    logger = logging.getLogger()

    model = None

    if hub_dir is not None:
        old_dir = torch.hub.get_dir()
        torch.hub.set_dir(hub_dir)
        logger.info(f"Changed torch.hub cache directory from {old_dir} to {hub_dir}")

    if dataset in ['imagenet', 'mini-imagenet']:
        if arch == 'resnet18':
            # model = timm.create_model('gluon_resnet18_v1b', pretrained=pre_trained)
            model = resnet18(pretrained=pre_trained)
        elif arch == 'mobilenetv2':
            model = mobilenet_v2(pretrained=pre_trained)
        elif arch == 'resnet50':
            model = resnet50(pretrained=pre_trained)
        elif arch == 'shufflenet':
            model = shufflenet_v2_x1_0(pretrained=pre_trained)
        elif arch == 'squeezenet':
            model = squeezenet1_0(pretrained=pre_trained)
        elif arch == 'vgg16_bn':
            model = vgg16_bn(pretrained=pre_trained)
        # elif arch == 'efficientnet_lite':
        #     model = timm.create_model('efficientnet_lite0', pretrained=pre_trained)
        else:
            logger.error('Unsupported architecture for imagenet: %s' % arch)
            exit(-1)

    elif dataset in ['cifar10', 'cifar100']:
        # https://github.com/chenyaofo/pytorch-cifar-models
        cifar_architectures = [
            'resnet20', 'resnet32', 'resnet44', 'resnet56',
            'vgg11_bn', 'vgg13_bn', 'vgg16_bn', 'vgg19_bn',
            'mobilenetv2_x0_5', 'mobilenetv2_x0_75', 'mobilenetv2_x1_0', 'mobilenetv2_x1_4'
            'shufflenetv2_x0_5', 'shufflenetv2_x1_0', 'shufflenetv2_x1_5', 'shufflenetv2_x2_0'
        ]

        hub_arch = arch

        if hub_arch in cifar_architectures:
            model_name = f"{dataset}_{hub_arch}"
            try:
                model = torch.hub.load("chenyaofo/pytorch-cifar-models", model_name, pretrained=pre_trained)
                logger.info(f"Loaded model '{model_name}' from chenyaofo/pytorch-cifar-models")
            except Exception as e:
                logger.error(f"Error loading model '{model_name}': {str(e)}")
                exit(-1)
        else:
            logger.error(f'Unsupported architecture for {dataset}: {arch}')
            logger.info(f'Available architectures: {", ".join(cifar_architectures)}')

    elif dataset in ['emnist', 'svhn']:
        # TODO: 添加EMNIST和SVHN数据集的模型支持
        pass
    elif dataset == 'mnist':
        pass
    elif dataset in ['vww']:
        if arch == 'mobilenetv2':
            model_path = r'D:\code\Quantization\DSG\post_training_quantization\VWW\models_new\val=82.20\best_model_weights.pth'
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = MobileNetV2PyTorch(num_classes=2)
            state_dict = torch.load(model_path, map_location=device)
            model.load_state_dict(state_dict)
        elif arch == 'mobilenetv1':
            # model_path = r'D:\code\Quantization\DSG\post_training_quantization\VWW\models_new\0X05_3_weights.pth'
            model_path = r'D:\code\Quantization\DSG\post_training_quantization\VWW\models_new\0711_lre-2_decay_7635\0711_best_model_weights.pth'
            # model_path = r"D:\code\Quantization\DSG\post_training_quantization\VWW\models_new\0709_selected\0709_best_model_weights.pth"
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = build_tiny_mobilenet('mini')  # 使用 mini 配置
            if os.path.exists(model_path):
                state_dict = torch.load(model_path, map_location=device)
                model.load_state_dict(state_dict)
                logger.info(f"Loaded pre-trained weights from {model_path}")
            else:
                logger.warning(f"Pre-trained weights not found at {model_path}, using random initialization")
        else:
            logger.error('Unsupported architecture for VWW/COCO: %s' % arch)
            exit(-1)

    if model is None:
        logger.error('Model architecture `%s` for `%s` dataset is not supported' % (arch, dataset))
        exit(-1)

    msg = 'Created `%s` model for `%s` dataset' % (arch, dataset)
    msg += '\n          Use pre-trained model = %s' % pre_trained
    logger.info(msg)

    return model
