from sklearn.model_selection import train_test_split
import torch
import os
import numpy as np
import csv

data_dir_train = r'E:\data\Virtual-Real-IMUdataset\0219-IMUdataset\virtual-data\Modified'
data_dir_test = r'E:\data\Virtual-Real-IMUdataset\0219-IMUdataset\real-data'

# class_name = ('highKnee', 'reverseLunge', 'sidetoside')
class_name = ('ankle', 'highKnee', 'Kneekick', 'reverseLunge', 'sideCrunch', 'sidetoside', 'warm')
cls_to_id = dict(zip(class_name, range(len(class_name))))

def window_process(data_dict, window_size=480):
    samples = []
    labels = []
    # 遍历每个键值（每个标签）
    for label, data in data_dict.items():
        num_samples = len(data) // window_size
        for i in range(num_samples):
            sample_window = data[i * window_size: (i + 1) * window_size]
            sample_window_tensor = torch.tensor(sample_window).reshape(3, window_size)
            samples.append(sample_window_tensor)
            labels.append(cls_to_id[label])
    # 将列表转换为张量
    samples_tensor = torch.stack(samples)
    labels_tensor = torch.tensor(labels)
    return samples_tensor, labels_tensor

def get_data(folder_path, data_by_label):
    for subfolder in os.listdir(folder_path):
        # ankle, highKeen...
        if subfolder == 'HighKnee': subfolder = 'highknee'
        elif subfolder == 'ReverseLunge': subfolder = 'reverseLunge'
        # if subfolder in ['ankle', 'highKnee', 'Kneekick', 'reverseLunge', 'sidetoside', 'sideCrunch', 'warm']:
        if subfolder in ['highKnee', 'reverseLunge', 'sidetoside']:
            subfolder_path = os.path.join(folder_path, subfolder)
            label_data = []
            csv_files = [file for file in os.listdir(subfolder_path) if file.endswith('.csv')]

            for csv_file in csv_files:
                csv_file_path = os.path.join(subfolder_path, csv_file)

                with open(csv_file_path, 'r') as file:
                    reader = csv.reader(file)
                    for row in reader:
                        data = [float(row[8]), float(row[9]), float(row[10])]
                        label_data.append(data)
            if data_by_label[subfolder] is not None:
                data_by_label[subfolder] += label_data
            else:
                data_by_label[subfolder] = label_data

def in_train_dir(folders, test_folders_to_merge=['Effy', 'Leafy']):
    # data_by_label = {'ankle': [], 'highKnee': [], 'Kneekick': [], 'reverseLunge': [], 'sideCrunch': [],
    #                  'sidetoside': [], 'warm': []}
    data_by_label = {'highKnee': [], 'reverseLunge': [], 'sidetoside': []}
    for folder in folders:
        folder_path = os.path.join(data_dir_train, folder)
        for sub_folder in os.listdir(folder_path):
            sub_folder_path = os.path.join(folder_path, sub_folder)   # 0,1,2
            # if sub_folder == select_folder:  # chose 1 dir  # ankle, highkeen, Keenkick, ...
            get_data(sub_folder_path, data_by_label)

    # 合并一些测试集数据
    for test_folder in test_folders_to_merge:
        test_data_by_label = in_test_dir(os.listdir(data_dir_test), select_folder=test_folder)
        for label, data in test_data_by_label.items():
            data_by_label[label].extend(data)
    return data_by_label

# Nick, 'Qin', 'Tonii', 'Xu'
def in_test_dir(folders, select_folder=['Xu']):
    data_by_label = {'highKnee': [], 'reverseLunge': [], 'sidetoside': []}
    # data_by_label = {'ankle': [], 'highKnee': [], 'Kneekick': [], 'reverseLunge': [], 'sideCrunch': [],
    #                  'sidetoside': [], 'warm': []}
    for folder in folders:
        if folder in select_folder:
            folder_path = os.path.join(data_dir_test, folder)
            get_data(folder_path, data_by_label)
    return data_by_label


data_by_label = in_train_dir(os.listdir(data_dir_train))
data_by_label_test = in_test_dir(os.listdir(data_dir_test))

samples_tensor_train, lables_tensor_train = window_process(data_by_label)
samples_tensor_test, lables_tensor_test = window_process(data_by_label_test)


# 打印张量形状
# print("样本张量形状:", samples_tensor_train.shape)
print("测试样本张量形状:", samples_tensor_test.shape)

# train, val use virtue data
X_train, X_val, y_train, y_val = train_test_split(samples_tensor_train, lables_tensor_train, test_size=0.2, random_state=42)
print("训练样本张量形状：", X_train.shape)
print("验证样本张量形状：", X_val.shape)


output_dir = r'D:\graduate\IMU_test\TS-TCC\data\virtue_real'
dat_dict = dict()
dat_dict["samples"] = X_train
dat_dict["labels"] = y_train
torch.save(dat_dict, os.path.join(output_dir, "train.pt"))

dat_dict = dict()
dat_dict["samples"] = X_val
dat_dict["labels"] = y_val
torch.save(dat_dict, os.path.join(output_dir, "val.pt"))

dat_dict = dict()
dat_dict["samples"] = samples_tensor_test
dat_dict["labels"] = lables_tensor_test
torch.save(dat_dict, os.path.join(output_dir, "test.pt"))