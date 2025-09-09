import os
import sys

# 打印Python解释器路径
print(f"Python解释器路径: {sys.executable}")
# 打印sys.path
print("sys.path:")
for path in sys.path:
    print(f"  {path}")

# 修复路径中的转义字符问题
sys.path.append(os.path.abspath('d:\\CL_IMU'))

try:
    print("开始测试run_feature_fusion.py的导入...")
    
    # 导入run_feature_fusion.py中的主要组件
    from run_feature_fusion import load_pretrained_models, get_dataloader
    
    print("成功导入run_feature_fusion.py中的函数")
    
    # 简单测试配置
    class SimpleConfig:
        def __init__(self):
            self.input_channel = 3
            self.num_classes = 5
            self.seq_len = 100
            self.ts_tcc_weights_path = "dummy_path"
            self.simclr_weights_path = "dummy_path"
            self.device = "cpu"
            self.data_path = "dummy_path"
            self.batch_size = 32
            self.num_workers = 0
    
    # 创建配置对象
    config = SimpleConfig()
    
    # 测试加载模型函数
    print("测试加载模型函数...")
    ts_tcc_model, simclr_model = load_pretrained_models(config)
    print("成功加载模型")
    
    print("所有测试成功!")

except Exception as e:
    print(f"导入测试失败: {e}")
    import traceback
    traceback.print_exc()