import os
import torch

HAR_dir = os.path.join('data', 'HAR')
# 循环遍历每一个文件 train.pt, test.pt, val.pt
for file in os.listdir(HAR_dir):
    if file.endswith('.pt'):
        # 加载.pt文件
        data = torch.load(os.path.join(HAR_dir, file))
        # 查看数据


# 了解数据的形状和内容

# test: shape (2947, 9, 128)
