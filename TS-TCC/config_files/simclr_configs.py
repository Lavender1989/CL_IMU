# 预训练配置
import sys
import os
import importlib.util

# 获取当前文件所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录
project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))
sys.path.append(project_root)

# 使用importlib导入simclr_transformations
transformations_path = os.path.join(project_root, 'TS-TCC', 'dataloader', 'simclr_transformations.py')
transform_spec = importlib.util.spec_from_file_location('simclr_transformations', transformations_path)
simclr_transformations = importlib.util.module_from_spec(transform_spec)
transform_spec.loader.exec_module(simclr_transformations)
rotation_transform_vectorized = simclr_transformations.rotation_transform_vectorized
scaling_transform_vectorized = simclr_transformations.scaling_transform_vectorized

# 使用importlib导入simclr_utilities
utilities_path = os.path.join(project_root, 'TS-TCC', 'dataloader', 'simclr_utilities.py')
util_spec = importlib.util.spec_from_file_location('simclr_utilities', utilities_path)
simclr_utilities = importlib.util.module_from_spec(util_spec)
util_spec.loader.exec_module(simclr_utilities)
generate_composite_transform_function_simple = simclr_utilities.generate_composite_transform_function_simple
class SimCLR_Configs(object):
    def __init__(self):
        # 数据配置
        self.input_channel =  3 
        self.seq_len = 480  # 与TS-TCC窗口大小保持一致
        self.num_classes = 5 
        self.batch_size = 512  # 与原始SimCLR保持一致
        self.num_workers = 4
        self.raw_data_path = 'd:\CL_IMU\SimCLR\data\AMASS2.pt'  # 原始数据路径
        
        # 数据处理
        self.transform_funcs = [
            rotation_transform_vectorized  # 使用旋转变换
        ]
        # 生成复合变换函数
        self.transform = generate_composite_transform_function_simple(self.transform_funcs)


        # 模型配置
        self.feature_dim = 96  # CNN 进入对比空间的维度
        self.hidden_1 = 256
        self.hidden_2 = 128
        self.hidden_3 = 50
        
        # 训练配置
        # 1. SGD
        self.use_simclr = True  # 启用SimCLR增强
        self.initial_lr = 0.1  # 原始SimCLR初始学习率
        self.decay_steps = 1000  # 学习率衰减步数
        self.momentum = 0.5
        self.weight_decay = 1e-4
        # 2. Adam
        self.beta1 = 0.9
        self.beta2 = 0.99
        self.lr = 3e-4

        # SGD优化器参数
        self.epochs = 50
        self.temperature = 0.1  # 与原始SimCLR保持一致
        self.use_cosine_similarity = True
        
        # 保存配置
        self.checkpoint_interval = 20
        self.drop_last = False