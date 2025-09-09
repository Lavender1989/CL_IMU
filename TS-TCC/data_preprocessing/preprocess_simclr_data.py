"""
# -*- coding: utf-8 -*-
该文件处理过AMASS.pt/
后续所有模型采用TS-TCC的dataloader 
"""


import sys
import os
# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import torch
import numpy as np
from SimCLR.data_processing.data_pre_processing import process_dataset_with_sliding_window, process_finetune_dataset
from sklearn.model_selection import train_test_split


def convert_to_ts_tcc_format(data):
    print("samles: ", data[0].shape)
    print("labels: ", len(data[0]))
    return {
        'samples': torch.tensor(data[0], dtype=torch.float32),
        'labels': torch.tensor(data[1], dtype=torch.long)  
    }

def preprocess_to_static(config):
    # 1. 加载原始SimCLR数据
    raw_data = torch.load(config.raw_data_path)['virtual']
    
    # 2. 应用滑动窗口处理
    np_train_v, np_val_v, np_test_v = process_dataset_with_sliding_window(
        data_dict=raw_data,
        output_shape=config.output_shape,
        window_size=config.window_size,
        shift=config.window_size//2,
        normalise_dataset=True, # 归一化处理
        onehot=False,
        test_size=0.2,
        val_size=0.2
    )
    
    output_dir = config.static_data_path
    torch.save(convert_to_ts_tcc_format(np_train_v), f'{output_dir}/train.pt')
    torch.save(convert_to_ts_tcc_format(np_val_v), f'{output_dir}/val.pt')
    torch.save(convert_to_ts_tcc_format(np_test_v), f'{output_dir}/test.pt')
    
    print(f'Static data saved to {output_dir}')

def preprocess_real_to_static(config):
    raw_data = torch.load(config.raw_real_data_path)['real']
    # 1. 应用滑动窗口处理
    np_train_r, np_val_r, np_test_r = process_finetune_dataset(
        raw_data,
        label_list=config.real_label_list,
        window_size=config.window_size,
        shift=config.window_size // 2,
        method='num',
        num_samples=50,
        onehot=False,
    )
    output_dir = config.static_real_data_path
    torch.save(convert_to_ts_tcc_format(np_train_r), f'{output_dir}/train.pt')
    torch.save(convert_to_ts_tcc_format(np_val_r), f'{output_dir}/val.pt')
    torch.save(convert_to_ts_tcc_format(np_test_r), f'{output_dir}/test.pt')
    


if __name__ == '__main__':
    class Config:
        raw_data_path = 'd:\CL_IMU\SimCLR\data\AMASS2.pt'
        static_data_path = 'd:\CL_IMU\TS-TCC\data\VirtualReal\AMASS2'
        raw_real_data_path = 'SimCLR\data\spineSamplerate_real.pt'
        static_real_data_path = 'TS-TCC\data\VirtualReal\spineSamplerate_real'
        real_label_list = ['ankle', 'highKnee', 'Kneekick', 'reverseLunge', 'sidetoside']
        os.makedirs(static_data_path, exist_ok=True)
        os.makedirs(static_real_data_path, exist_ok=True)
        window_size = 480
        output_shape = 3
        
    # preprocess_to_static(Config())
    # 处理真实数据
    preprocess_real_to_static(Config())
