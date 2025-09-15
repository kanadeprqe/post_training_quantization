# -*- coding:utf-8 -*-
"""
Author: DaiminTan
Date: 22-06-2025
Description: VWW Quantization Test (Simplified - No BN Folding)
Version:
"""

import argparse
import random
from utils.model import *
from vww_distill_data import *
from utils.train_utils import *
import logging
import sys
from utils.func import get_timestamp
import torch
import torch.nn as nn

timestamp = get_timestamp()

log_format = '%(asctime)s %(message)s'
logging.basicConfig(stream=sys.stdout,
                    level=logging.INFO,
                    format=log_format,
                    datefmt='%m/%d %I:%M:%S %p')
logger = logging.getLogger()


def arg_parse():
    parser = argparse.ArgumentParser(
        description='Experiment 2 - VWW Zero-Shot Quantization Test ')

    parser.add_argument('--dataset',
                        type=str,
                        default='vww',
                        help='type of dataset')
    parser.add_argument('--jpg_data_path',
                        type=str,
                        default=r'D:\code\Quantization\DSG\post_training_quantization\data\real_vww\vww_128',
                        help='path of VWW dataset JPG images')
    parser.add_argument('--model',
                        type=str,
                        default = 'mobilenetv1',
                        choices = ['mobilenetv1', 'mobilenetv2'],
                        help='model to be quantized')
    parser.add_argument('--data_path',
                        type=str,
                        default='D:/code/data/vww',  # path/to/dataset
                        help='path of dataset')

    # —— Calibration Data Source —— #
    parser.add_argument('--calibration_mode',
                        type=str,
                        default='real_jpg',
                        choices=['distilled', 'real_jpg'],
                        help='calibration data source: distilled data or real JPG images')

    # —— Distilled Sample Generation  —— #
    parser.add_argument('--batch_size',
                        type=int,
                        default=128,
                        help='batch size of distilled data')
    parser.add_argument('--num_batch',
                        type=int,
                        default=1,
                        help='number of batches of distilled data to generate')

    # —— Real JPG Settings (only used if calibration_mode='real_jpg') —— #
    parser.add_argument('--jpg_batch_size',
                        type=int,
                        default=8,
                        help='batch size for real JPG images')

    # —— Quantization —— #
    parser.add_argument('--w_bit',
                        type=int,
                        default=8)
    parser.add_argument('--a_bit',
                        type=int,
                        default=8)
    parser.add_argument('--act_q_method',
                        type=str,
                        default='minmax',
                        help='minmax,ema,perc,mse')

    # —— Others —— #
    parser.add_argument('--cache_dir',
                        type=str,
                        default='/root/.cache/torch/hub',
                        help='The store directory of pretrained model')
    parser.add_argument('--save_tflite',
                        type=int,
                        default=1,
                        choices=[0, 1],
                        help='Whether to save data in TFLite format (0: no, 1: yes)')
    parser.add_argument('--test_batch_size',
                        type=int,
                        default=512,
                        help='batch size of test data')
    parser.add_argument('--verbose',
                        type=int,
                        default=1)
    parser.add_argument('--seed',
                        type=int,
                        default=42)

    args = parser.parse_args()
    return args


def setup_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed(seed)


if __name__ == '__main__':
    args = arg_parse()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    setup_seed(args.seed)

    current_dir = os.path.dirname(__file__)
    print(f"Current directory: {current_dir}")

    # Load pretrained model
    model = create_model(
        arch=args.model,
        dataset=args.dataset,
        pre_trained=True,
        hub_dir=args.cache_dir
    )

    logger.info('seed: {}'.format(args.seed))
    logger.info('model: ' + str(args.model))
    logger.info('dataset: ' + str(args.dataset))
    logger.info('calibration_mode: ' + str(args.calibration_mode))
    logger.info('w_bit: ' + str(args.w_bit))
    logger.info('a_bit: ' + str(args.a_bit))
    logger.info('act_q_method: ' + str(args.act_q_method))
    logger.info("args: " + str(args))
    print('\n')
    logger.info('****** Full precision model loaded ******')

    # Load validation data
    test_loader = getTestData(args.dataset,
                              batch_size=args.test_batch_size,
                              path=args.data_path,
                              for_inception=args.model.startswith('inception'))
    logger.info('****** Test Data loaded ******')

    model = model.cuda()
    logger.info(f"Model architecture:\n{model}")

    # Generate or load calibration data based on mode
    if args.calibration_mode == 'distilled':
        logger.info('****** Generating Distilled Calibration Data ******')
        # Generate distilled data
        dataloader = getDistilData(
            args,
            model.cuda(),
            args.dataset,
            batch_size=args.batch_size,
            num_batch=args.num_batch,
            for_inception=args.model.startswith('inception'),
            timestamp=timestamp,
            save_data=False)
        logger.info('****** Distilled Calibration Data Ready ******')

    elif args.calibration_mode == 'real_jpg':
        logger.info('****** Loading Real JPG Calibration Data ******')
        # Load real JPG images
        dataloader = getRealCalibrationData_VWW(
            dataset_name=args.dataset,
            data_path=args.jpg_data_path,
            batch_size=args.jpg_batch_size,
            verbose=args.verbose >= 1
        )
        logger.info('****** Real JPG Calibration Data Ready ******')

    else:
        raise ValueError(f"Unsupported calibration mode: {args.calibration_mode}")

    print('\n')

    # # Test full precision model
    # logger.info('****** Testing Full Precision Model ******')
    # fp_acc = test(model, test_loader)
    # logger.info(f'Full Precision Top-1 Accuracy: {fp_acc["top1"]:.4f}')
    # print('\n')

    # Quantize model
    logger.info('****** Starting Quantization ******')
    quantized_model = quantize_model(model, act_q_method=args.act_q_method, w_bit=args.w_bit, a_bit=args.a_bit)

    quantized_model.eval()
    quantized_model = quantized_model.cuda()

    # Update activation ranges with calibration data
    logger.info('****** Updating Activation Ranges ******')
    update(quantized_model, dataloader)
    logger.info('****** Zero Shot Quantization Finished ******')

    # Freeze activation ranges
    freeze_model(quantized_model)
    quantized_model = nn.DataParallel(quantized_model).cuda()

    # Test quantized model
    logger.info('****** Testing Quantized Model ******')
    quantized_acc = test(quantized_model, test_loader)

    # Print results summary
    logger.info('=' * 60)
    logger.info('QUANTIZATION RESULTS SUMMARY')
    logger.info('=' * 60)
    logger.info(f'Model: {args.model}')
    logger.info(f'Dataset: {args.dataset}')
    logger.info(f'Calibration Mode: {args.calibration_mode}')
    logger.info(f'Weight Bits: {args.w_bit}')
    logger.info(f'Activation Bits: {args.a_bit}')
    logger.info(f'Activation Quantization Method: {args.act_q_method}')
    logger.info('-' * 60)
    # logger.info(f'Full Precision Top-1 Accuracy: {fp_acc["top1"]:.4f}')
    logger.info(f'Quantized Top-1 Accuracy: {quantized_acc["top1"]:.4f}')
    # logger.info(f'Accuracy Drop: {fp_acc["top1"] - quantized_acc["top1"]:.4f}')
    # logger.info(f'Accuracy Retention: {(quantized_acc["top1"] / fp_acc["top1"]) * 100:.2f}%')
    logger.info('=' * 60)
    logger.info('****** Experiment Completed ******')