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

from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
import torch
import logging
import sys
import os
import numpy as np
from post_training_quantization.VWW.dataset import VWWDataset


log_format = '%(asctime)s %(message)s'
logging.basicConfig(stream=sys.stdout,
                    level=logging.INFO,
                    format=log_format,
                    datefmt='%m/%d %I:%M:%S %p')
logger = logging.getLogger()


class UniformDataset(Dataset):
    """
    get random uniform samples with mean 0 and variance 1
    """
    def __init__(self, length, size, transform):
        self.length = length
        self.transform = transform
        self.size = size

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        sample = (torch.randint(high=255, size=self.size).float() -
                  127.5) / 5418.75
        return sample

def generate_sample(size):
    x = torch.randn((size))
    x = x.view(size[0], -1)
    dim = x.shape[1]
    points, weights = subsampled_dense_grid(dim, dim / 2, gamma=0.01)
    x_transformed = rbf_feature_map(x, points, weights)
    x_transformed = torch.tensor(x_transformed).view(size).float()
    return x_transformed

class GaussDataset(Dataset):
    """
    get random uniform samples with mean 0 and variance 1
    """
    def __init__(self, length, size, transform):
        self.length = length
        self.transform = transform
        self.size = size

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        sample = torch.rand(size = self.size)
        return sample

def getRandomData(dataset='cifar10', batch_size=512, for_inception=False, seed=42):
    """
    get random sample dataloader
    dataset: name of the dataset
    batch_size: the batch size of random data
    for_inception: whether the data is for Inception because inception has input size 299 rather than 224
    """
    if dataset == 'cifar10':
        size = (3, 32, 32)
    elif dataset == 'cifar100':
        size = (3, 32, 32)
    elif dataset == 'imagenet':
        if not for_inception:
            size = (3, 224, 224)
        else:
            size = (3, 299, 299)
    elif dataset == "vww":
        size = (3, 96, 96)
    else:
        raise NotImplementedError
    dataset = GaussDataset(length=10000, size=size, transform=None) # gauss initialization

    data_loader = DataLoader(dataset,
                             batch_size=batch_size,
                             shuffle=False,
                             num_workers=0)

    return data_loader


def getTestData(dataset='imagenet',
                batch_size=1024,
                path='data/imagenet',
                shuffle=False,
                for_inception=False):
    """
    Get dataloader of testset
    dataset: name of the dataset
    batch_size: the batch size of random data
    path: the path to the data
    for_inception: whether the data is for Inception because inception has input size 299 rather than 224
    """
    if path[-1] != '/':
        path = path + '/'
    if dataset == 'imagenet':
        input_size = 299 if for_inception else 224
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        test_dataset = datasets.ImageFolder(
            path,
            transforms.Compose([
                transforms.Resize(int(input_size / 0.875)),
                transforms.CenterCrop(input_size),
                transforms.ToTensor(),
                normalize,
            ]))
        test_loader = DataLoader(test_dataset,
                                 batch_size=batch_size,
                                 shuffle=shuffle,
                                 num_workers=0,
                                 pin_memory=False,
                                 persistent_workers=False)
        return test_loader

    elif dataset == 'cifar10':
        normalize = transforms.Normalize(mean=(0.4914, 0.4822, 0.4465),
                                         std=(0.2023, 0.1994, 0.2010))
        transform_test = transforms.Compose([transforms.ToTensor(), normalize])

        test_dataset = datasets.CIFAR10(root=path,
                                        train=False,
                                        transform=transform_test)
        test_loader = DataLoader(test_dataset,
                                 batch_size=batch_size,
                                 shuffle=shuffle,
                                 num_workers=8)
        return test_loader

    elif dataset == 'cifar100':
        normalize = transforms.Normalize(mean=(0.5071, 0.4867, 0.4408),
                                         std=(0.2675, 0.2565, 0.2761))
        transform_test = transforms.Compose([transforms.ToTensor(), normalize])

        test_dataset = datasets.CIFAR100(root=path,
                                         train=False,
                                         transform=transform_test)
        test_loader = DataLoader(test_dataset,
                                 batch_size=batch_size,
                                 shuffle=shuffle,
                                 num_workers=8)
        return test_loader

    elif dataset == 'vww':

        transform_test = transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.ToTensor(),
        ])

        dataset_dir = path.replace('vww', 'coco2014')
        anno_dir = os.path.join(path, 'vww') if 'vww' not in path else path

        test_dataset = VWWDataset(
            dataset_dir=dataset_dir,
            anno_dir=anno_dir,
            split='val',
            transform=transform_test
        )

        test_loader = DataLoader(test_dataset,
                                 batch_size=batch_size,
                                 shuffle=shuffle,
                                 num_workers=0,
                                 pin_memory=False,
                                 persistent_workers=False)

        return test_loader


class SimpleRealDataSampler:
    """简单的真实数据随机采样器"""

    def __init__(self, dataset_name, data_path, device='cuda'):
        self.dataset_name = dataset_name
        self.data_path = data_path
        self.device = device
        self.logger = logging.getLogger(__name__)

        # 数据集配置
        self.dataset_configs = {
            'cifar10': {'num_classes': 10, 'input_size': (3, 32, 32)},
            'cifar100': {'num_classes': 100, 'input_size': (3, 32, 32)},
            'imagenet': {'num_classes': 1000, 'input_size': (3, 224, 224)}
        }

        self.config = self.dataset_configs.get(dataset_name, self.dataset_configs['cifar10'])

    def load_dataset(self, split='test', for_inception=False):
        """加载数据集"""
        if self.dataset_name == 'cifar10':
            normalize = transforms.Normalize(mean=(0.4914, 0.4822, 0.4465),
                                             std=(0.2023, 0.1994, 0.2010))
            transform = transforms.Compose([transforms.ToTensor(), normalize])

            if split == 'train':
                dataset = datasets.CIFAR10(root=self.data_path, train=True,
                                           download=True, transform=transform)
            else:
                dataset = datasets.CIFAR10(root=self.data_path, train=False,
                                           download=True, transform=transform)

        elif self.dataset_name == 'cifar100':
            normalize = transforms.Normalize(mean=(0.5071, 0.4867, 0.4408),
                                             std=(0.2675, 0.2565, 0.2761))
            transform = transforms.Compose([transforms.ToTensor(), normalize])

            if split == 'train':
                dataset = datasets.CIFAR100(root=self.data_path, train=True,
                                            download=True, transform=transform)
            else:
                dataset = datasets.CIFAR100(root=self.data_path, train=False,
                                            download=True, transform=transform)

        elif self.dataset_name == 'imagenet':

            imagenet_path = '/content/ILSVRC2012_img_val'

            input_size = 299 if for_inception else 224
            normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                             std=[0.229, 0.224, 0.225])

            if split == 'train':
                # 训练集不可用，因为只有验证集
                self.logger.warning("ImageNet training set not available, using validation set instead")
                transform = transforms.Compose([
                    transforms.Resize(int(input_size / 0.875)),
                    transforms.CenterCrop(input_size),
                    transforms.ToTensor(),
                    normalize,
                ])
                dataset_path = imagenet_path
            else:
                transform = transforms.Compose([
                    transforms.Resize(int(input_size / 0.875)),
                    transforms.CenterCrop(input_size),
                    transforms.ToTensor(),
                    normalize,
                ])
                dataset_path = imagenet_path

            # 检查路径是否存在
            if not os.path.exists(dataset_path):
                self.logger.error(f"ImageNet path does not exist: {dataset_path}")
                self.logger.info(f"Expected structure:")
                self.logger.info(f"  {imagenet_path}/")
                self.logger.info(f"  ├── n01440764/")
                self.logger.info(f"  ├── n01443537/")
                self.logger.info(f"  ├── n01484850/")
                self.logger.info(f"  └── ... (1000 class folders)")
                self.logger.info(f"")
                self.logger.info(f"Note: Class folders should be directly under {imagenet_path}/")
                raise FileNotFoundError(f"ImageNet path not found: {dataset_path}")

            # 检查是否有类别文件夹
            class_folders = [d for d in os.listdir(dataset_path)
                             if os.path.isdir(os.path.join(dataset_path, d)) and d.startswith('n')]

            if len(class_folders) == 0:
                self.logger.error(f"No ImageNet class folders found in {dataset_path}")
                self.logger.info(f"Expected class folders starting with 'n' (e.g., n01440764, n01443537, ...)")
                raise FileNotFoundError(f"No ImageNet class folders found in {dataset_path}")

            self.logger.info(f"Loading ImageNet from: {dataset_path}")
            self.logger.info(f"Found {len(class_folders)} class folders")
            dataset = datasets.ImageFolder(dataset_path, transform=transform)

        else:
            raise ValueError(f"Unsupported dataset: {self.dataset_name}")

        return dataset

    def random_sample_calibration_data(self, num_samples, batch_size=32,
                                       split='test', for_inception=False,
                                       ensure_class_balance=False):
        """
        从真实数据中随机采样校准集

        Args:
            num_samples: 需要的样本数量
            batch_size: 每个batch的大小
            split: 数据集分割 ('train', 'test')
            for_inception: 是否为Inception模型
            ensure_class_balance: 是否确保类别相对平衡

        Returns:
            calibration_dataloader: 校准数据的DataLoader列表
        """
        self.logger.info(f"Random sampling {num_samples} samples from {self.dataset_name} {split} set")

        # 加载数据集
        dataset = self.load_dataset(split=split, for_inception=for_inception)
        total_samples = len(dataset)

        if num_samples > total_samples:
            self.logger.warning(f"Requested {num_samples} samples, but only {total_samples} available")
            num_samples = total_samples

        # 随机采样
        if ensure_class_balance:
            selected_indices = self._stratified_random_sampling(dataset, num_samples)
        else:
            selected_indices = np.random.choice(total_samples, num_samples, replace=False)

        self.logger.info(f"Selected {len(selected_indices)} samples using random sampling")

        # 创建子数据集
        calibration_dataset = Subset(dataset, selected_indices)

        # 创建DataLoader列表（模拟DSG的输出格式）
        calibration_dataloader = []

        # 将采样的数据按batch_size分组
        num_batches = (len(calibration_dataset) + batch_size - 1) // batch_size

        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(calibration_dataset))

            batch_indices = list(range(start_idx, end_idx))
            batch_dataset = Subset(calibration_dataset, batch_indices)
            batch_loader = DataLoader(batch_dataset, batch_size=len(batch_dataset),
                                      shuffle=False, num_workers=0)

            # 获取batch数据
            for batch_data, _ in batch_loader:
                calibration_dataloader.append(batch_data.cuda())
                break

        self.logger.info(f"Created {len(calibration_dataloader)} calibration batches")

        # 分析样本分布
        if ensure_class_balance:
            self._analyze_selected_samples(dataset, selected_indices)

        return calibration_dataloader

    def _stratified_random_sampling(self, dataset, num_samples):
        """分层随机采样：确保每个类别都有代表"""
        if hasattr(dataset, 'targets'):
            targets = np.array(dataset.targets)
        elif hasattr(dataset, 'samples'):
            targets = np.array([s[1] for s in dataset.samples])
        else:
            # 如果无法获取标签，使用纯随机采样
            self.logger.warning("Cannot access labels, falling back to pure random sampling")
            return np.random.choice(len(dataset), num_samples, replace=False)

        num_classes = self.config['num_classes']
        samples_per_class = num_samples // num_classes
        remaining_samples = num_samples % num_classes

        selected_indices = []

        for class_id in range(num_classes):
            class_indices = np.where(targets == class_id)[0]

            if len(class_indices) == 0:
                continue

            # 每个类别采样的数量
            n_samples = samples_per_class
            if class_id < remaining_samples:
                n_samples += 1

            if len(class_indices) >= n_samples:
                selected = np.random.choice(class_indices, n_samples, replace=False)
            else:
                selected = class_indices

            selected_indices.extend(selected)

        return np.array(selected_indices)

    def _analyze_selected_samples(self, dataset, selected_indices):
        """分析选中样本的分布"""
        if hasattr(dataset, 'targets'):
            all_targets = np.array(dataset.targets)
        elif hasattr(dataset, 'samples'):
            all_targets = np.array([s[1] for s in dataset.samples])
        else:
            return

        selected_targets = all_targets[selected_indices]
        num_classes = self.config['num_classes']

        self.logger.info("Selected sample distribution by class:")
        for class_id in range(num_classes):
            count = np.sum(selected_targets == class_id)
            percentage = count / len(selected_targets) * 100
            self.logger.info(f"  Class {class_id}: {count} samples ({percentage:.1f}%)")


def getRealCalibrationData(dataset_name, data_path, num_samples, batch_size=32,
                           split='test', for_inception=False,
                           ensure_class_balance=False, verbose=True):
    """
    便捷函数：从真实数据中随机获取校准集

    Args:
        dataset_name: 数据集名称 ('cifar10', 'cifar100', 'imagenet')
        data_path: 数据路径（对于ImageNet会被忽略，使用写死的路径）
        num_samples: 需要的样本数量
        batch_size: batch大小
        split: train或test
        for_inception: 是否为Inception模型
        ensure_class_balance: 是否确保类别平衡
        verbose: 是否详细输出

    Returns:
        calibration_dataloader: 校准数据的DataLoader列表
    """
    logger = logging.getLogger(__name__)

    if verbose:
        logger.info("=" * 60)
        logger.info("Real Data Random Sampling for Calibration")
        logger.info("=" * 60)
        logger.info(f"Dataset: {dataset_name}")
        logger.info(f"Split: {split}")
        logger.info(f"Target samples: {num_samples}")
        logger.info(f"Batch size: {batch_size}")
        logger.info(f"Class balance: {ensure_class_balance}")

        # 对于ImageNet特别说明路径
        if dataset_name == 'imagenet':
            logger.info(f"ImageNet path: /content/ILSVRC2012_img_val (hardcoded)")
            logger.info(f"Input data_path '{data_path}' will be ignored for ImageNet")
        else:
            logger.info(f"Data path: {data_path}")
        logger.info("=" * 60)

    # 对于ImageNet，data_path参数会被忽略，使用写死的路径
    sampler = SimpleRealDataSampler(dataset_name, data_path)

    calibration_dataloader = sampler.random_sample_calibration_data(
        num_samples=num_samples,
        batch_size=batch_size,
        split=split,
        for_inception=for_inception,
        ensure_class_balance=ensure_class_balance
    )

    if verbose:
        logger.info(f"Calibration set ready: {len(calibration_dataloader)} batches")
        total_calibration_samples = sum([batch.size(0) for batch in calibration_dataloader])
        logger.info(f"Total calibration samples: {total_calibration_samples}")

    return calibration_dataloader


from PIL import Image
import glob


class VWWJPGDataset(Dataset):

    def __init__(self, image_paths, input_height=96, input_width=96):
        self.image_paths = image_paths
        self.transform = self._get_training_compatible_transforms(input_height, input_width)

    def _get_training_compatible_transforms(self, input_height, input_width):
        return transforms.Compose([
            transforms.Resize((input_height, input_width)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]

        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            image = Image.new('RGB', (96, 96), (0, 0, 0))

        image = self.transform(image)
        return image, 0  # 返回图片和虚拟标签


def getRealCalibrationData_VWW(dataset_name, data_path, num_samples=None, batch_size=32,
                            verbose=True,
                           input_height=96, input_width=96):

    # 仅支持VWW数据集
    if dataset_name.lower() != 'vww':
        raise ValueError("This function only supports 'vww' dataset")

    logger = logging.getLogger(__name__)

    if verbose:
        logger.info("=" * 60)
        logger.info("VWW JPG Dataset - Training-Compatible Preprocessing")
        logger.info("=" * 60)
        logger.info(f"Data path: {data_path}")
        logger.info(f"Batch size: {batch_size}")
        logger.info(f"Input size: {input_height}x{input_width}")
        logger.info(f"Preprocessing: Resize({input_height}, {input_width}) -> ToTensor()")
        logger.info("Note: No normalization applied (consistent with training)")
        logger.info("=" * 60)

    # 检查路径是否存在
    if not os.path.exists(data_path):
        raise ValueError(f"Data path does not exist: {data_path}")

    # 查找所有JPG文件
    jpg_patterns = [
        os.path.join(data_path, "*.jpg"),
        os.path.join(data_path, "*.JPG"),
        os.path.join(data_path, "*.jpeg"),
        os.path.join(data_path, "*.JPEG"),
        os.path.join(data_path, "**", "*.jpg"),
        os.path.join(data_path, "**", "*.JPG"),
        os.path.join(data_path, "**", "*.jpeg"),
        os.path.join(data_path, "**", "*.JPEG"),
    ]

    all_image_paths = []
    for pattern in jpg_patterns:
        all_image_paths.extend(glob.glob(pattern, recursive=True))

    # 去重并排序（保证一致性）
    all_image_paths = sorted(list(set(all_image_paths)))

    if len(all_image_paths) == 0:
        raise ValueError(f"No JPG images found in {data_path}")

    if verbose:
        logger.info(f"Found {len(all_image_paths)} JPG images")
        logger.info("Sample image paths:")
        for i, path in enumerate(all_image_paths[:5]):
            logger.info(f"  {i + 1}. {os.path.basename(path)}")
        if len(all_image_paths) > 5:
            logger.info(f"  ... and {len(all_image_paths) - 5} more")

    # 创建数据集和数据加载器
    dataset = VWWJPGDataset(all_image_paths, input_height=input_height, input_width=input_width)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False
    )

    if verbose:
        logger.info(f"DataLoader ready: {len(dataloader)} batches")
        logger.info(f"Total images: {len(all_image_paths)}")

        # 显示预处理详情和数据范围
        logger.info("Preprocessing pipeline details:")
        for i, t in enumerate(dataset.transform.transforms):
            logger.info(f"  Step {i + 1}: {t}")

        # 测试一个batch以确认数据范围
        test_batch = next(iter(dataloader))
        images = test_batch[0]
        logger.info("Data verification:")
        logger.info(f"  Batch shape: {images.shape}")
        logger.info("=" * 60)

    return dataloader








