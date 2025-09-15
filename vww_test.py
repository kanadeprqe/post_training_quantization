# -*- coding:utf-8 -*-
"""
Author: DaiminTan
Date:
Description:
Version:
"""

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

import argparse
import random
from utils.model import *
from distill_data import *
from vww_distill_data import *
from utils.train_utils import *
import logging
import sys
from utils.func import get_timestamp

timestamp = get_timestamp()

log_format = '%(asctime)s %(message)s'
logging.basicConfig(stream=sys.stdout,
                    level=logging.INFO,
                    format=log_format,
                    datefmt='%m/%d %I:%M:%S %p')
logger = logging.getLogger()


# settings
def arg_parse():
    parser = argparse.ArgumentParser(
        description='Experiment 1 - This repository is the PyTorch implementation for ZeroQ style Quantization framework.')

    parser.add_argument('--dataset',
                        type=str,
                        default='cifar10',
                        choices=['vww', 'cifar10', 'cifar100'],
                        help='type of dataset')
    parser.add_argument('--data_path',
                        type=str,
                        default='D:/code/data/cifar10',  # path/to/dataset
                        help='path of dataset')
    parser.add_argument('--model',
                        type=str,
                        default='resnet20',
                        choices=[
                            'resnet20','vgg11_bn''mobilenetv2_x1_0''shufflenetv2_x1_0'
                        ],
                        help='model to be quantized')

    # —— generate distilled data —— #
    parser.add_argument('--batch_size',
                        type=int,
                        default=32,
                        help='batch size of distilled data')
    parser.add_argument('--num_batch',
                        type=int,
                        default=4,
                        help='number of batches of distilled data to generate')

    # —— quantization config  —— #
    parser.add_argument('--w_bit',
                        type=int,
                        default=8)
    parser.add_argument('--a_bit',
                        type=int,
                        default=8)
    parser.add_argument('--act_q_method',
                        type=str,
                        default='mse',
                        help='minmax,ema,perc,mse')

    # —— Others —— #
    parser.add_argument('--cache_dir',
                        type=str,
                        default='D:/Appdata/torch/hub',
                        help='The store directory of pretrained model')
    parser.add_argument('--test_batch_size',
                        type=int,
                        default=512,  # cifar: 256  imagenet:32
                        help='batch size of test data')
    parser.add_argument('--save_tflite',
                        type=int,
                        default=0,
                        choices=[0, 1],
                        help='Whether to save data in TFLite format (0: no, 1: yes)')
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
    print(current_dir)

    # Load pretrained model
    model = create_model(
        arch=args.model,
        dataset=args.dataset,
        pre_trained=True,
        hub_dir=args.cache_dir
    )

    logger.info('seed: {}'.format(args.seed))
    logger.info('w_bit: ' + str(args.w_bit))
    logger.info('a_bit: ' + str(args.a_bit))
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

    dataloader = getDistilData(
        args,
        model,
        args.dataset,
        batch_size=args.batch_size,
        num_batch=args.num_batch,
        timestamp=timestamp,
        save_data=True)

    print('\n')
    logger.info('****** Distill Data loaded ******')

    quantized_model = quantize_model(model, act_q_method=args.act_q_method, w_bit=args.w_bit, a_bit=args.a_bit)

    quantized_model.eval()
    quantized_model = quantized_model.cuda()

    update(quantized_model, dataloader)
    logger.info('****** Zero Shot Quantization Finished ******')

    freeze_model(quantized_model)
    quantized_model = nn.DataParallel(quantized_model).cuda()

    Quant_results = test(quantized_model, test_loader)