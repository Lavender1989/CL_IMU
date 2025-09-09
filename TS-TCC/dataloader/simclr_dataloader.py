import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class SimCLRDataset(Dataset):
    def __init__(self, data_path, config, training=True):
        self.data = np.load(data_path)
        self.config = config
        self.training = training
        # 定义SimCLR变换函数列表，与原始训练配置一致
        self.transform_funcs = [
            rotation_transform_vectorized  # 使用旋转变换
        ]
        # 生成复合变换函数
        self.transform = generate_composite_transform_function_simple(self.transform_funcs)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        if self.training:
            # 应用复合变换生成两个增强视图
            aug1 = self.transform(sample)
            aug2 = self.transform(sample)
            return sample, aug1, aug2
        return sample

# 替换现有simclr_data_generator函数
def simclr_data_generator(config, shuffle=True):
    from torch.utils.data import DataLoader
    dataset = SimCLRDataset(config.data_path, config)
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=shuffle, num_workers=config.num_workers, pin_memory=True)

