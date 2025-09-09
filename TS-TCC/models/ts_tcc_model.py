import torch
import torch.nn as nn
import os
import sys

# 获取当前文件目录
current_dir = os.path.dirname(os.path.abspath(__file__))

# 添加 models 目录到系统路径
if current_dir not in sys.path:
    sys.path.append(current_dir)

# 直接导入 model.py 中的 base_Model
from model import base_Model

class TS_TCC_Model(base_Model):
    def __init__(self, configs):
        super(TS_TCC_Model, self).__init__(configs)
        # Add any additional layers or modifications specific to TS-TCC here
        
    def forward(self, x_in):
        # You can override the forward method if needed
        logits, features = super(TS_TCC_Model, self).forward(x_in)
        return logits, features, None  # Adding None to match the expected output format