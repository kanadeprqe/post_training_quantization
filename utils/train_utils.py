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

import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import recall_score, f1_score, confusion_matrix
import logging
import os
import json
import logging
from datetime import datetime

def test(model, test_loader, interval=10):
    model.eval()

    total = 0
    correct_top1 = 0
    correct_top5 = 0

    all_targets = []
    all_predictions = []

    pbar = tqdm(
        enumerate(test_loader),
        total=len(test_loader),
        desc="Testing",
        unit="batch",
        mininterval=0.5,
        miniters=interval,
        ncols=100,
        leave=True
    )

    with torch.no_grad():
        for batch_idx, (inputs, targets) in pbar:
            inputs, targets = inputs.cuda(), targets.cuda()
            outputs = model(inputs)

            batch_size = targets.size(0)
            total += batch_size

            _, predicted_top1 = outputs.max(1)
            correct_top1 += predicted_top1.eq(targets).sum().item()
            top1_acc = correct_top1 / total

            num_classes = outputs.size(1)
            if num_classes >= 5:
                _, predicted_top5 = outputs.topk(5, 1, True, True)
                predicted_top5 = predicted_top5.t()
                correct_top5_batch = predicted_top5.eq(targets.view(1, -1).expand_as(predicted_top5))
                correct_top5 += correct_top5_batch.any(0).sum().item()
            else:

                correct_top5 = correct_top1

            top5_acc = correct_top5 / total

            all_targets.extend(targets.cpu().numpy())
            all_predictions.extend(predicted_top1.cpu().numpy())

            if (batch_idx + 1) % interval == 0:
                pbar.set_postfix({
                    'Top1': f'{top1_acc:.4f}',
                    'Top5': f'{top5_acc:.4f}',
                    'Batch': f'{batch_idx + 1}/{len(test_loader)}'
                })

                tqdm.write(f'[Batch {batch_idx + 1:4d}/{len(test_loader)}] '
                           f'Top1: {top1_acc:.4f} ({correct_top1:5d}/{total:5d}) | '
                           f'Top5: {top5_acc:.4f} ({correct_top5:5d}/{total:5d})')

    final_top1 = correct_top1 / total
    final_top5 = correct_top5 / total

    all_targets = np.array(all_targets)
    all_predictions = np.array(all_predictions)

    try:
        recall = recall_score(all_targets, all_predictions, average='macro', zero_division=0)
        f1 = f1_score(all_targets, all_predictions, average='macro', zero_division=0)
    except Exception as e:
        tqdm.write(f"Warning: Error calculating recall/f1 score: {e}")
        recall = 0.0
        f1 = 0.0

    print(f'\n{"=" * 60}')
    print('Test Results:')
    print(f'Top-1 Accuracy: {100 * final_top1:.2f}% ({correct_top1}/{total})')
    print(f'Top-5 Accuracy: {100 * final_top5:.2f}% ({correct_top5}/{total})')
    print(f'Recall (macro): {100 * recall:.2f}%')
    print(f'F1 Score (macro): {100 * f1:.2f}%')
    print(f'{"=" * 60}')

    pbar.close()

    model.train()

    return {
        'top1': final_top1,
        'top5': final_top5,
        'recall': recall,
        'f1': f1
    }


def update(quantized_model, distilD):
    """
    Update activation range according to distilled data
    quantized_model: a quantized model whose activation range to be updated
    distilD: distilled data (可以是DataLoader或张量列表)
    """
    with torch.no_grad():
        if isinstance(distilD, list):
            # 如果是列表（如calibration_data），直接迭代里面的批次数据
            for batch_idx, batch in enumerate(distilD):
                if isinstance(batch, list):
                    batch = batch[0]
                batch = batch.cuda()
                outputs = quantized_model(batch)
        else:
            # 如果是DataLoader对象，使用原有的枚举方式
            for batch_idx, inputs in enumerate(distilD):
                if isinstance(inputs, list):
                    inputs = inputs[0]
                inputs = inputs.cuda()
                outputs = quantized_model(inputs)
    return quantized_model


def analyze_labels(labels, high_labels, current_batch, cumulative_stats=None, verbose=0):
    """
    Analyze the distribution of pseudo labels for a batch of samples.

    Args:
        labels (Tensor): The pseudo labels tensor
        high_labels (int): The total number of possible classes
        current_batch (int): The current batch number
        cumulative_stats (dict, optional): Dictionary to accumulate label statistics across batches
        verbose (int): Verbosity level (0 = silent, 1 = print statistics)

    Returns:
        dict: Updated cumulative statistics
    """
    if cumulative_stats is None:
        cumulative_stats = {
            'total_samples': 0,
            'class_counts': [0] * high_labels
        }

    cumulative_stats['total_samples'] += len(labels)
    for label_idx in labels:
        cumulative_stats['class_counts'][label_idx.item()] += 1

    unique_labels = torch.unique(labels)
    label_counts = {}
    for l in range(high_labels):
        count = (labels == l).sum().item()
        if count > 0:
            label_counts[l] = count

    if verbose:
        print(f"\n=== Batch {current_batch} Pseudo Labels ===")
        for i in range(len(labels)):
            print(f"  Sample {i + 1}: Class {labels[i].item()}")

        print(f"\nLabel Coverage Statistics (Current Batch):")
        print(f"  Covered {len(unique_labels)}/{high_labels} classes ({len(unique_labels) / high_labels * 100:.2f}%)")
        print(f"  Uncovered classes: {high_labels - len(unique_labels)}")

        print("\nSamples per class (Current Batch):")
        for label, count in sorted(label_counts.items()):
            print(f"  Class {label}: {count} samples")

        if len(unique_labels) == high_labels:
            print("\n✅ All classes are covered")
        else:
            print("\n⚠️ Not all classes are covered")
            missing_labels = set(range(high_labels)) - set(unique_labels.cpu().numpy())
            print(f"  Missing classes: {sorted(missing_labels)}")

        print("=" * 40)

    return cumulative_stats


def all_labels(cumulative_stats, high_labels):
    """
    Print the statistics of all batches combined.

    Args:
        cumulative_stats (dict): Dictionary containing accumulated statistics
        high_labels (int): The total number of possible classes
    """
    print("\n" + "=" * 50)
    print("OVERALL STATISTICS ACROSS ALL BATCHES")
    print("=" * 50)

    total_samples = cumulative_stats['total_samples']
    class_counts = cumulative_stats['class_counts']

    covered_classes = sum(1 for count in class_counts if count > 0)
    coverage_percentage = (covered_classes / high_labels) * 100

    print(f"\nOverall Label Coverage:")
    print(f"  Total samples: {total_samples}")
    print(f"  Covered {covered_classes}/{high_labels} classes ({coverage_percentage:.2f}%)")

    print("\nSamples per class (All Batches):")
    for label, count in enumerate(class_counts):
        percentage = (count / total_samples) * 100 if total_samples > 0 else 0
        print(f"  Class {label}: {count} samples ({percentage:.2f}%)")

    uncovered_classes = [i for i, count in enumerate(class_counts) if count == 0]
    if uncovered_classes:
        print("\n  Some classes are not covered in any batch")
        print(f"  Uncovered classes: {uncovered_classes}")
    else:
        print("\n✅ All classes are covered across all batches")

    max_count = max(class_counts)
    min_count = min(count for count in class_counts if count > 0) if covered_classes > 0 else 0
    avg_count = total_samples / covered_classes if covered_classes > 0 else 0

    print("\nLabel Distribution Analysis:")
    print(f"  Min samples per class: {min_count}")
    print(f"  Max samples per class: {max_count}")
    print(f"  Average samples per class: {avg_count:.2f}")

    if covered_classes > 0:
        imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
        print(f"  Imbalance ratio (max/min): {imbalance_ratio:.2f}")

    # 计算标准差，衡量分布的均匀性
    std_dev = np.std([count for count in class_counts if count > 0]) if covered_classes > 0 else 0
    print(f"  Standard deviation: {std_dev:.2f}")

    # 计算香农熵，衡量分布的多样性
    distribution = [count / total_samples for count in class_counts if count > 0]
    entropy = -sum(p * np.log2(p) for p in distribution) if distribution else 0
    max_entropy = np.log2(covered_classes) if covered_classes > 0 else 0
    norm_entropy = entropy / max_entropy if max_entropy > 0 else 0

    print(f"  Shannon entropy: {entropy:.4f} (normalized: {norm_entropy:.4f})")
    print("=" * 50)


def save_distilled(data_batches, labels, args, dataset, timestamp=None, stage="refined", save_numpy=True):
    """
    Save distilled data with options for both PyTorch (.pt) and NumPy (.npy) formats.

    Args:
        data_batches: List of tensor batches containing the data to save
        labels: List of tensor batches containing the class labels
        args: Arguments containing model and quantization settings
        dataset: Name of the dataset used for distillation
        stage: Identifier for the stage of data ("initial" or "refined")
        save_numpy: Whether to also save data in NumPy format
    """

    if timestamp is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")

    # Create root directory structure
    root_dir = os.path.join("data", "distilled", f"{args.model}_{dataset}_{timestamp}")
    os.makedirs(root_dir, exist_ok=True)

    # Create metadata
    metadata = {
        "model": args.model,
        "dataset": dataset,
        "batch_size": args.batch_size,
        "num_batches": args.num_batch,
        "weight_bit": args.w_bit,
        "activation_bit": args.a_bit,
        # "mean_percentile": float(args.μ_perc),
        # "std_percentile": float(args.σ_perc),
        "timestamp": timestamp,
        "stage": stage
    }

    # Save metadata in JSON format
    with open(os.path.join(root_dir, "metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=4)

    # Save each batch in a separate subfolder
    for batch_idx, (batch_data, batch_labels) in enumerate(zip(data_batches, labels)):
        # Create subfolder for this batch
        batch_dir = os.path.join(root_dir, f"{stage}_batch_{batch_idx}")
        os.makedirs(batch_dir, exist_ok=True)

        for sample_idx, (sample, label) in enumerate(zip(batch_data, batch_labels)):
            label_value = label.item() if hasattr(label, 'item') else int(label)
            sample_filename_base = f"idx{sample_idx}_label{label_value}"

            torch.save(sample, os.path.join(batch_dir, f"{sample_filename_base}.pt"))

            if save_numpy:
                np.save(
                    os.path.join(batch_dir, f"{sample_filename_base}.npy"),
                    sample.cpu().numpy()
                )

        torch.save(batch_data, os.path.join(batch_dir, f"full_batch.pt"))
        torch.save(batch_labels, os.path.join(batch_dir, f"labels.pt"))

        if save_numpy:
            np.save(
                os.path.join(batch_dir, "full_batch.npy"),
                batch_data.cpu().numpy()
            )
            np.save(
                os.path.join(batch_dir, "labels.npy"),
                batch_labels.cpu().numpy()
            )

    print(f"Saved {stage} data to {root_dir}")
    print(f"Total batches saved: {len(data_batches)}")
    print(f"Formats: PyTorch (.pt){' and NumPy (.npy)' if save_numpy else ''}")

    return root_dir


def save_results(args, fp32, quant, timestamp=None, save_dir="/data/results"):
    """
    Save experiment results to JSON file

    Args:
        args: Command line arguments
        fp32: Full precision model results (can be None if skipped)
        quant: Quantized model results
        timestamp: Timestamp string
        save_dir: Directory to save results
    """

    os.makedirs(save_dir, exist_ok=True)

    if timestamp is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")

    args_dict = vars(args)

    # Handle case where fp32 results are None (skipped)
    if fp32 is None:
        logging.info("Full precision results not available (test was skipped)")
        fp32_metrics = {"accuracy": "not_tested", "note": "FP32 test was skipped"}
        drop_metrics = {"accuracy": "cannot_calculate"}
    else:
        # If fp32 is a single value (accuracy), convert to dict format
        if isinstance(fp32, (int, float)):
            fp32_metrics = {"accuracy": fp32}
        elif isinstance(fp32, dict):
            fp32_metrics = fp32
        else:
            fp32_metrics = {"accuracy": fp32}

        # Calculate accuracy drop if both results are available
        drop_metrics = {}
        if isinstance(quant, (int, float)) and isinstance(fp32, (int, float)):
            drop_metrics["accuracy"] = fp32 - quant
        elif isinstance(quant, dict) and isinstance(fp32_metrics, dict):
            for metric in fp32_metrics:
                if metric in quant and isinstance(fp32_metrics[metric], (int, float)):
                    drop_metrics[metric] = fp32_metrics[metric] - quant[metric]

    # Handle quantized results format
    if isinstance(quant, (int, float)):
        quant_metrics = {"accuracy": quant}
    elif isinstance(quant, dict):
        quant_metrics = quant
    else:
        quant_metrics = {"accuracy": quant}

    result = {
        "config": args_dict,
        "metrics": {
            "fp32": fp32_metrics,
            "quantized": quant_metrics,
            "acc_drop": drop_metrics
        },
        "timestamp": timestamp
    }

    # Create filename with test mode indicator
    test_mode = "with_fp32" if fp32 is not None else "skip_fp32"
    filename = f"{args.model}_{args.dataset}_w{args.w_bit}a{args.a_bit}_{test_mode}_{timestamp}.json"
    filepath = os.path.join(save_dir, filename)

    try:
        with open(filepath, 'w') as f:
            json.dump(result, f, indent=4, ensure_ascii=False)

        logging.info(f"Experiment results saved to: {filepath}")

        # Print summary
        if fp32 is not None:
            if isinstance(fp32, (int, float)) and isinstance(quant, (int, float)):
                logging.info(f"Results Summary - FP32: {fp32:.4f}, Quantized: {quant:.4f}, Drop: {fp32 - quant:.4f}")
            else:
                logging.info(f"Results Summary - FP32: {fp32_metrics}, Quantized: {quant_metrics}")
        else:
            logging.info(f"Results Summary - FP32: SKIPPED, Quantized: {quant_metrics}")

    except Exception as e:
        logging.error(f"Failed to save results: {e}")
        return 1

    return 0


def save_tflite_data(data_list, labels_list, args, dataset, timestamp=None, stage="refined_tflite"):
    """
    保存 TFLite 格式数据，每个样本单独保存（推荐用于PTQ校准）

    Args:
        data_list: numpy 数组列表（NHWC 格式）
        labels_list: 标签列表
        args: 参数配置
        dataset: 数据集名称
        timestamp: 时间戳
        stage: 保存阶段名称

    Returns:
        str: 保存目录路径
    """

    if timestamp is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")

    base_dir = os.path.join("data", "distilled", f"{args.model}_{dataset}_{timestamp}")
    save_dir = os.path.join(base_dir, stage)
    os.makedirs(save_dir, exist_ok=True)

    sample_idx = 0
    all_labels = []

    for batch_idx, data_array in enumerate(data_list):
        batch_size = data_array.shape[0]

        for i in range(batch_size):
            sample = data_array[i:i + 1]  # 保持 (1, H, W, C) 形状
            filename = os.path.join(save_dir, f"sample_{sample_idx:03d}.npy")
            np.save(filename, sample)
            sample_idx += 1

        if batch_idx < len(labels_list):
            labels = labels_list[batch_idx]
            if hasattr(labels, 'cpu'):
                labels_np = labels.cpu().detach().numpy()
            else:
                labels_np = labels
            all_labels.extend(labels_np)

    if all_labels:
        labels_filename = os.path.join(save_dir, "labels.npy")
        np.save(labels_filename, np.array(all_labels))

    sample_list_file = os.path.join(save_dir, "sample_list.txt")
    with open(sample_list_file, 'w') as f:
        for i in range(sample_idx):
            f.write(f"sample_{i:03d}.npy\n")

    config = {
        "model": args.model,
        "dataset": dataset,
        "batch_size": args.batch_size,
        "num_batch": args.num_batch,
        "total_samples": sample_idx,
        "w_bit": args.w_bit,
        "a_bit": args.a_bit,
        "act_q_method": args.act_q_method,
        "seed": args.seed,
        "timestamp": timestamp,
        "stage": stage,
        "format": "TFLite_NHWC_Individual",
        "data_shape_format": "NHWC",
        "sample_shape": f"(1, {data_list[0].shape[1]}, {data_list[0].shape[2]}, {data_list[0].shape[3]})",
        "storage_format": "individual_samples",
        "calibration_ready": True,
    }

    config_filename = os.path.join(save_dir, "config.json")
    with open(config_filename, 'w') as f:
        json.dump(config, f, indent=2)

    info_filename = os.path.join(save_dir, "data_info.txt")
    with open(info_filename, 'w') as f:
        f.write(f"TFLite PTQ Calibration Data\n")
        f.write(f"===========================\n")
        f.write(f"Format: NHWC (Batch, Height, Width, Channels)\n")
        f.write(f"Storage: Individual samples\n")
        f.write(f"Sample Shape: {config['sample_shape']}\n")
        f.write(f"Data Type: {data_list[0].dtype}\n")
        f.write(f"Total Samples: {sample_idx}\n")
        f.write(f"Value Range: [{data_list[0].min():.4f}, {data_list[0].max():.4f}]\n")
        f.write(f"Calibration Ready: Yes\n")
        f.write(f"\nUsage in TFLite:\n")
        f.write(f"representative_dataset = load_calibration_data('{save_dir}')\n")

    print(f"Saved TFLite calibration data to {save_dir}")
    print(f"Total samples saved: {sample_idx}")
    print(f"Format: Individual NHWC samples (TFLite PTQ ready)")

    return save_dir


