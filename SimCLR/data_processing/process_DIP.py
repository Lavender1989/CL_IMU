import os
import sys
import torch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from torch import tensor
from copy import deepcopy


def load_data(file_path, columns):
    df = pd.read_csv(file_path, usecols=columns)
    return df.values

def r_data(real_data_dir, labels, chose_imu):

    data_dict = {lable: [] for lable in labels}

    all_sub = os.listdir(real_data_dir)
    for sub in all_sub:
        if chose_imu not in sub: continue
        sub_path = os.path.join(real_data_dir, sub)  # s_01-head-freestyle-04
        label = sub.split('-')[2]    
        data = load_data(sub_path, columns=[0, 1, 2])
        data_dict[label].append(data)
    
    # 所有数据处理成tensor
    for label in labels:
        data_dict[label] = [torch.tensor(data, dtype=torch.float32) for data in data_dict[label]]
        data_dict[label] = torch.cat(data_dict[label])
        print(f"Label: {label}, Number of samples: {len(data_dict[label])}")
    # 保存数据
    data_dic = {'real': data_dict}
    save_path = r'data'
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    torch.save(data_dic, os.path.join(save_path, 'DIP_real.pt'))

def v_data(virtual_data_dir, labels, chose_imu):
    data_dict = {lable: [] for lable in labels}

    all_sub = os.listdir(virtual_data_dir)
    for sub in all_sub:
        if chose_imu not in sub: continue
        sub_path = os.path.join(virtual_data_dir, sub)  # s_01-head-freestyle-04
        label = sub.split('-')[2]    
        data = load_data(sub_path, columns=[0, 1, 2])
        data_dict[label].append(data)
    
    # 所有数据处理成tensor
    for label in labels:
        data_dict[label] = [torch.tensor(data, dtype=torch.float32) for data in data_dict[label]]
        data_dict[label] = torch.cat(data_dict[label])
        print(f"Label: {label}, Number of samples: {len(data_dict[label])}")
    # 保存数据
    data_dic = {'virtual': data_dict}
    save_path = r'data'
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    torch.save(data_dic, os.path.join(save_path, 'DIP_virtual.pt'))


if __name__ == "__main__":
    labels = ['upper_body', 'lower_body', 'locomotion', 'freestyle', 'interaction']
    chose_imu_r = "rankle"
    chose_imu_v = "right_lower_leg"

    # real_data_dir = r'D:\DIP_IMU_Real_CSVs'
    # r_data(real_data_dir=real_data_dir, labels=labels, chose_imu=chose_imu_r)

    v_data_dir = r'D:\DIP_IMU_Virtual_CSVs'
    v_data(virtual_data_dir=v_data_dir, labels=labels, chose_imu=chose_imu_v)
    

    