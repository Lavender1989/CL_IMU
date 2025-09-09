"""
    这个文件用于处理之前做实验存储好的.pt文件
    不再读取0219-IMU数据集中分别的real virtual data
    但是需要手动划分窗口 默认为480
"""

import os
import torch
import numpy as np
from sklearn.model_selection import train_test_split
import json

def window_process(cls_to_id, data_dict, window_size=480, axis=3):
    samples = []
    labels = []
    # 遍历每个键值（每个标签）
    for label, data in data_dict.items():
        # 先把数据展平
        if len(data.shape) >= 3:
            data = flatten_data(data)
        stride = window_size // 2  # 每次移动一半窗口大小（50%重叠）
        num_samples = (len(data) - window_size) // stride + 1
        for i in range(num_samples):
            start_idx = i * stride
            end_idx = start_idx + window_size
            sample_window = data[start_idx:end_idx]
            # 使用clone().detach()避免警告，保持与原数据的连接但不共享梯度
            sample_window_tensor = sample_window.clone().detach().reshape(axis, window_size)  # 存储要求为(dim, window_size)
            samples.append(sample_window_tensor)
            labels.append(cls_to_id[label])
    # 将列表转换为张量
    samples_tensor = torch.stack(samples)
    labels_tensor = torch.tensor(labels)
    return samples_tensor, labels_tensor

def flatten_data(data):
    """
    将 shape 为 (n, 480, 3) 的数据展平为 (n*480, 3)
    """
    n = data.shape[0]
    return data.reshape(n * data.shape[1], data.shape[2])

# 初始版本 真实数据和虚拟数据的划分相同
def split_and_store(cls_to_id, virtual_data_dict, output_dir_v, window_size=480):
    real_samples, real_labels = window_process(cls_to_id, virtual_data_dict, window_size)
    X_train, X_temp, y_train, y_temp = train_test_split(real_samples, real_labels.numpy(), test_size=0.2, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    # 保存 real_data_dict 数据
    dat_dict = {"samples": torch.tensor(X_train), "labels": torch.tensor(y_train)}
    torch.save(dat_dict, os.path.join(output_dir_v, "train.pt"))
    dat_dict = {"samples": torch.tensor(X_val), "labels": torch.tensor(y_val)}
    torch.save(dat_dict, os.path.join(output_dir_v, "val.pt"))
    dat_dict = {"samples": torch.tensor(X_test), "labels": torch.tensor(y_test)}
    torch.save(dat_dict, os.path.join(output_dir_v, "test.pt"))

    # 处理 virtual_data_dict (train = val = test)
    # virtual_samples, virtual_labels = window_process(cls_to_id, virtual_data_dict, window_size, axis=6)
    # dat_dict = {"samples": torch.tensor(virtual_samples), "labels": torch.tensor(virtual_labels.numpy())}
    # torch.save(dat_dict, os.path.join(output_dir_v, "train.pt"))
    # torch.save(dat_dict, os.path.join(output_dir_v, "val.pt"))
    # torch.save(dat_dict, os.path.join(output_dir_v, "test.pt"))

# 第二版  真实数据按照CPC方法划分　每个类别提取ｎ个样本作为train/val　其他作为test
def split_and_store2(cls_to_id, real_data_dict, output_dir_r, num, window_size=480):
    X_train_list, y_train_list = [], []
    X_val_list, y_val_list = [], []
    X_test_list, y_test_list = [], []

    for class_name, data in real_data_dict.items():
        if not class_name in cls_to_id.keys(): continue
        class_id = cls_to_id[class_name]
        # 处理当前类别的数据
        samples, labels = window_process({class_name: class_id}, {class_name: data}, window_size)
        num_samples = len(samples)

        if num_samples <= num:  
            # 如果该类别数据不足num个，全划分到训练集中
            X_train, y_train = samples, labels
            X_val, y_val = [], []
            X_test, y_test = [], []
            raise ValueError("n值过大, test无数据!")
        else:
            # 先取 num 个样本用于 train 和 val
            X_train, X_test, y_train, y_test = train_test_split(samples, labels.numpy(), test_size=(num_samples - num), random_state=42)
            # e.g. 现在num是2，则X_train shape(2,3,480), X_test shape(152,3,480)
            # val和train数据相同
            X_val, y_val = X_train, y_train,

        # 存入列表
        X_train_list.append(X_train)
        y_train_list.append(y_train)
        if len(X_val) > 0:
            X_val_list.append(X_val)
            y_val_list.append(y_val)
        X_test_list.append(X_test)
        y_test_list.append(y_test)

    # 合并所有类别数据
    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    if X_val_list:
        X_val = np.concatenate(X_val_list, axis=0)
        y_val = np.concatenate(y_val_list, axis=0)
    else:
        X_val, y_val = [], []
    X_test = np.concatenate(X_test_list, axis=0)
    y_test = np.concatenate(y_test_list, axis=0)
    # 总览数据情况
    print(f"train data: {X_train.shape}, val data: {X_val.shape}, test data: {X_test.shape} ")

    # 存储数据
    torch.save({"samples": torch.tensor(X_train), "labels": torch.tensor(y_train)}, os.path.join(output_dir_r, "train.pt"))
    torch.save({"samples": torch.tensor(X_val), "labels": torch.tensor(y_val)}, os.path.join(output_dir_r, "val.pt"))
    torch.save({"samples": torch.tensor(X_test), "labels": torch.tensor(y_test)}, os.path.join(output_dir_r, "test.pt"))

    print("Data successfully saved.")

def split_and_store3(cls_to_id, real_data_dict, output_dir_r, ratio, window_size=480):
    X_train_list, y_train_list = [], []
    X_val_list, y_val_list = [], []
    X_test_list, y_test_list = [], []

    for class_name, data in real_data_dict.items():
        class_id = cls_to_id[class_name]
        
        # 处理当前类别的数据
        samples, labels = window_process({class_name: class_id}, {class_name: data}, window_size)
        num_samples = len(samples)
        
        # 计算训练集的样本数
        train_size = int(num_samples * (ratio / 100))
        if train_size == 0:
            raise ValueError("ratio值过小, train无数据!")
        
        # 先取 train_size 个样本用于 train 和 val
        X_train, X_test, y_train, y_test = train_test_split(samples, labels.numpy(), test_size=(num_samples - train_size), random_state=42)
        
        # val和train数据相同
        X_val, y_val = X_train, y_train

        # 存入列表
        X_train_list.append(X_train)
        y_train_list.append(y_train)
        if len(X_val) > 0:
            X_val_list.append(X_val)
            y_val_list.append(y_val)
        X_test_list.append(X_test)
        y_test_list.append(y_test)

    # 合并所有类别数据
    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    if X_val_list:
        X_val = np.concatenate(X_val_list, axis=0)
        y_val = np.concatenate(y_val_list, axis=0)
    else:
        X_val, y_val = [], []
    X_test = np.concatenate(X_test_list, axis=0)
    y_test = np.concatenate(y_test_list, axis=0)

    # 存储数据
    torch.save({"samples": torch.tensor(X_train), "labels": torch.tensor(y_train)}, os.path.join(output_dir_r, "train.pt"))
    torch.save({"samples": torch.tensor(X_val), "labels": torch.tensor(y_val)}, os.path.join(output_dir_r, "val.pt"))
    torch.save({"samples": torch.tensor(X_test), "labels": torch.tensor(y_test)}, os.path.join(output_dir_r, "test.pt"))

    print("Data successfully saved.")


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.realpath(__file__))
    # data_file_path = os.path.join(current_dir, 'spineSamplerate_virtual.pt')
    # 当前使用的真实数据类别
    class_name = ('ankle', 'highKnee', 'Kneekick', 'reverseLunge', 'sidetoside')
    class_name_str = '_'.join(class_name)
    cls_to_id = dict(zip(class_name, range(len(class_name))))

    # voutput_dir = os.path.join(current_dir, '../../data/VirtualReal/window480/AMASS-GR')
    # main_output_dir = os.path.join(current_dir, f'../../data/VirtualReal/{class_name_str}-virtual')
    # os.makedirs(main_output_dir, exist_ok=True)
    # data_file_path = os.path.normpath(data_file_path) 
    # print(data_file_path)
    # real_data_dict = torch.load(data_file_path)['virtual']
    # # 存储虚拟数据所有数据为train/val/test
    # split_and_store(cls_to_id, real_data_dict, main_output_dir)

    data_file_path = os.path.join(current_dir, 'spineSamplerate_real.pt')
    routput_dir = os.path.join(current_dir, f'../../data/VirtualReal/{class_name_str}-real')
    os.makedirs(routput_dir, exist_ok=True)
    data_file_path = os.path.normpath(data_file_path) 
    print(data_file_path)
    real_data_dict = torch.load(data_file_path)['real']
    # 存储虚拟数据所有数据为train/val/test
    num_list = [1, 10, 25, 50, 100]
    for num in num_list:
        sub_output_dir = os.path.join(routput_dir, f'Real-{num}')
        os.makedirs(sub_output_dir, exist_ok=True)
        print(f"[INFO] Saving to {sub_output_dir} with num={num}")
        split_and_store2(cls_to_id, real_data_dict, sub_output_dir, num=num)




    # os.makedirs(voutput_dir, exist_ok=True)
    # class_name = ('upper body', 'lower body', 'locomotion', 'freestyle', 'interaction')
    # virtual_data_dict = data_dict['virtual']
    # split_and_store(cls_to_id, real_data_dict=None, virtual_data_dict=data_dict, output_dir_r=None, output_dir_v=voutput_dir)
    # num_list = [1, 10, 25, 50, 100]
    # 批量化处理数据
    # for num in num_list:
    #     sub_output_dir = os.path.join(main_output_dir, f'Real-{num}')
    #     os.makedirs(sub_output_dir, exist_ok=True)
    #     print(f"[INFO] Saving to {sub_output_dir} with num={num}")
    #     split_and_store2(cls_to_id, real_data_dict, sub_output_dir, num=num)
    # split_and_store3(cls_to_id, real_data_dict, routput_dir, ratio=75, window_size=480)