# *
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
# *

from utils import *
from utils.train_utils import analyze_labels, all_labels, save_distilled
from tqdm import tqdm
import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
import time
import logging
from utils.func import get_timestamp


def convert_to_tflite_format(tensor_list):

    converted_list = []

    for tensor in tensor_list:
        if tensor.dim() == 4:
            # (N, H, W, C)
            tensor_nhwc = tensor.permute(0, 2, 3, 1)

            numpy_array = tensor_nhwc.cpu().detach().numpy()
            converted_list.append(numpy_array)
        else:
            numpy_array = tensor.cpu().detach().numpy()
            converted_list.append(numpy_array)

    return converted_list


def verify_conversion(original_tensor, converted_array):
    """
    验证从 NCHW 到 NHWC 的转换是否正确
    """
    if original_tensor.dim() == 4:
        # 将转换后的数组转回 PyTorch 张量并重新排列为 NCHW
        back_converted = torch.from_numpy(converted_array).permute(0, 3, 1, 2)

        # 检查是否与原始张量相等（考虑浮点误差）
        is_equal = torch.allclose(original_tensor.cpu(), back_converted, rtol=1e-5, atol=1e-5)

        print(f"Original shape (NCHW): {original_tensor.shape}")
        print(f"Converted shape (NHWC): {converted_array.shape}")
        print(f"Conversion verification: {'✓ Passed' if is_equal else '✗ Failed'}")

        return is_equal
    return True


def main_loss(A, B):

    return torch.norm(A - B) ** 2 / B.size(0)


class output_hook(object):
    """
    Forward_hook used to get the output of the intermediate layer.
    """

    def __init__(self):
        super(output_hook, self).__init__()
        self.outputs = None

    def hook(self, module, input, output):
        self.outputs = output

    def clear(self):
        self.outputs = None


def getDistilData(args,
                  teacher_model,
                  dataset,
                  batch_size,
                  num_batch=1,
                  for_inception=False,
                  timestamp=None,
                  save_data=False):
    """
    Generate distilled data according to the BatchNorm statistics in the pretrained single-precision model.
    Currently only support a single GPU.

    Args:
        args: arguments
        teacher_model: pretrained single-precision model
        dataset: the name of the dataset
        batch_size: the batch size of generated distilled data
        num_batch: the number of batch of generated distilled data
        for_inception: whether the data is for Inception because inception has input size 299 rather than 224
    """
    start_time = time.time()

    verbose = getattr(args, 'verbose', 0)

    if verbose != 0:
        logging.basicConfig(level=logging.INFO,
                            format='%(asctime)s - %(message)s',
                            datefmt='%m/%d %I:%M:%S %p')
    else:
        logging.basicConfig(level=logging.WARNING,
                            format='%(asctime)s - %(message)s',
                            datefmt='%m/%d %I:%M:%S %p')

    seed = args.seed

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    label_dict = {
        'cifar10': 10,
        'cifar100': 100,
        'imagenet': 1000,
        'vww': 2
    }

    num_classes = label_dict.get(dataset, 10)

    # initialize distilled data with random noise according to the dataset
    dataloader = getRandomData(dataset=dataset,
                               batch_size=batch_size,
                               for_inception=for_inception)
    eps = 1e-6

    # initialize hooks and single-precision model
    hooks, hook_handles, bn_stats, refined_gaussian = [], [], [], []
    initial_gaussian = []

    teacher_model = teacher_model.cuda()
    teacher_model = teacher_model.eval()

    # get number of BatchNorm layers in the model
    layers = sum([
        1 if isinstance(layer, nn.BatchNorm2d) else 0
        for layer in teacher_model.modules()
    ])


    for n, m in teacher_model.named_modules():
        if isinstance(m, nn.Conv2d) and len(hook_handles) < layers:
            # register hooks on the convolutional layers to get the intermediate output after convolution and before BatchNorm.
            hook = output_hook()
            hooks.append(hook)
            hook_handles.append(m.register_forward_hook(hook.hook))
        if isinstance(m, nn.BatchNorm2d):
            # get the statistics in the BatchNorm layers
            bn_stats.append(
                (m.running_mean.detach().clone().flatten().cuda(),
                 torch.sqrt(m.running_var +
                            eps).detach().clone().flatten().cuda()))
    assert len(hooks) == len(bn_stats)

    labels_list = []

    batch_pbar = tqdm(range(1, num_batch + 1), desc="Processing batches",
                      position=0, dynamic_ncols=True,
                      disable=verbose == 0)
    cumulative_stats = {
        'total_samples': 0,
        'class_counts': [0] * num_classes
    }

    for current_batch in batch_pbar:

        batch_pbar.set_description(f"Processing batch {current_batch}/{num_batch}")

        try:
            gaussian_data = next(iter(dataloader))
            initial_gaussian.append(gaussian_data.clone())
        except StopIteration:
            print("Dataloader exhausted before completing requested batches")
            break

        labels = Variable(torch.randint(low=0, high=num_classes, size=(batch_size,)))
        labels_list.append(labels.clone().cpu())
        cumulative_stats = analyze_labels(labels, num_classes, current_batch, cumulative_stats)

        gaussian_data = gaussian_data.cuda()
        gaussian_data.requires_grad = True
        labels = labels.cuda()

        batch_pbar.set_postfix({
            'batch': f"{current_batch}/{num_batch}",
            'status': 'initializing'
        })

        optimizer = optim.AdamW([gaussian_data], lr=0.9, weight_decay=1e-2)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            min_lr=1e-4,
            patience=260
        )

        input_mean = torch.zeros(1, 3).cuda()
        input_std = torch.ones(1, 3).cuda()

        lim_0 = 30

        it_num = 500                      # distill optimizer iter number!!!

        iter_start_time = time.time()

        iter_pbar = tqdm(range(it_num), desc=f"Optimizing batch {current_batch}/{num_batch}", leave=False,
                         dynamic_ncols=True, position=0,
                         disable=verbose == 0)

        for it in iter_pbar:
            teacher_model.zero_grad()
            optimizer.zero_grad()

            for hook in hooks:
                hook.clear()

            output = teacher_model(gaussian_data)

            mean_loss = 0
            std_loss = 0

            # Start optimizing the generated samples
            for cnt, (bn_stat, hook) in enumerate(zip(bn_stats, hooks)):
                tmp_output = hook.outputs
                bn_mean, bn_std = bn_stat[0], bn_stat[1]

                tmp_mean = torch.mean(tmp_output.view(tmp_output.size(0), tmp_output.size(1), -1), dim=2)
                tmp_std = torch.sqrt(torch.var(tmp_output.view(tmp_output.size(0),
                                                               tmp_output.size(1), -1), dim=2) + eps)

                mean_loss += main_loss(bn_mean, tmp_mean.mean(dim=0))
                std_loss += main_loss(bn_std, tmp_std.mean(dim=0))

            tmp_mean = torch.mean(gaussian_data.view(gaussian_data.size(0), 3, -1), dim=2)
            tmp_std = torch.sqrt(torch.var(gaussian_data.view(gaussian_data.size(0), 3, -1), dim=2) + eps)

            mean_loss += main_loss(input_mean.squeeze(), tmp_mean.mean(dim=0))
            std_loss += main_loss(input_std.squeeze(), tmp_std.mean(dim=0))

            off1 = torch.randint(-lim_0, lim_0, size=(1,)).item()
            inputs_jit = torch.roll(gaussian_data, shifts=(off1, off1), dims=(2, 3))
            loss_l2 = torch.norm(inputs_jit.view(batch_size, -1), dim=1).mean()

            total_loss = mean_loss + std_loss + 0.01 * loss_l2

            loss_history = {
                'total_loss': total_loss.item(),
                'mean_loss': mean_loss.item(),
                'std_loss': std_loss.item(),
                'loss_l2': loss_l2.item()
            }

            if (it + 1) % 50 == 0:
                iter_pbar.set_postfix({
                    'loss': f"{loss_history['total_loss']:.4f}",
                    'mean': f"{loss_history['mean_loss']:.4f}",
                    'std': f"{loss_history['std_loss']:.4f}"
                })
                batch_pbar.set_postfix({
                    'batch': f"{current_batch}/{num_batch}",
                    'loss': f"{loss_history['total_loss']:.4f}"
                })

                if args.verbose != 0:
                    print('\n')
                    tqdm.write(f"Iter {it + 1}/{it_num} - Batch {current_batch}/{num_batch} - Losses:")
                    tqdm.write(f"  Total: {loss_history['total_loss']:.6f}")
                    tqdm.write(f"  Mean: {loss_history['mean_loss']:.6f}")
                    tqdm.write(f"  Std: {loss_history['std_loss']:.6f}")
                    tqdm.write(f"  L2: {loss_history['loss_l2']:.6f}")

            # update the distilled data
            total_loss.backward()
            optimizer.step()
            scheduler.step(total_loss.item())

        # 存储结果
        gaussian_data_detached = gaussian_data.detach().clone()
        refined_gaussian.append(gaussian_data_detached)

        # 计算并打印每个批次的优化时间
        batch_time = time.time() - iter_start_time
        if args.verbose >= 1:
            logging.info(f"Batch {current_batch}/{num_batch} optimization completed in {batch_time:.2f} seconds")

    for handle in hook_handles:
        handle.remove()

    total_time = time.time() - start_time

    all_labels(cumulative_stats, num_classes)
    logging.info(f"Distillation completed - {num_batch} batches generated in {total_time:.2f} seconds")

    if timestamp is None:
        timestamp = get_timestamp()

    if save_data:

        dir_initial = save_distilled(initial_gaussian, labels_list, args, dataset,
                                     timestamp=timestamp, stage="initial")
        logging.info(f"Initial random data (PyTorch format) saved to {dir_initial}")

        dir_refined = save_distilled(refined_gaussian, labels_list,
                                     args, dataset, timestamp=timestamp, stage="refined")
        logging.info(f"Refined distilled data (PyTorch format) saved to {dir_refined}")


        save_tflite = getattr(args, 'save_tflite', 0)
        if save_tflite:
            logging.info("Converting and saving TFLite format...")

            initial_tflite = convert_to_tflite_format(initial_gaussian)
            refined_tflite = convert_to_tflite_format(refined_gaussian)

            dir_initial_tflite = save_tflite_data(initial_tflite, labels_list, args, dataset,
                                                  timestamp=timestamp, stage="initial_tflite")
            logging.info(f"Initial random data (TFLite format) saved to {dir_initial_tflite}")

            dir_refined_tflite = save_tflite_data(refined_tflite, labels_list, args, dataset,
                                                  timestamp=timestamp, stage="refined_tflite")
            logging.info(f"Refined distilled data (TFLite format) saved to {dir_refined_tflite}")

            if args.verbose > 0 and len(refined_gaussian) > 0:
                logging.info("Verifying TFLite format conversion...")
                verify_conversion(refined_gaussian[0], refined_tflite[0])

    else:
        logging.info("Data generation completed. Data not saved to disk (save_data=False)")

    return refined_gaussian