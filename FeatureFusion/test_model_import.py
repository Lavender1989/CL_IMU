import sys
import os
import importlib.util
import traceback

# 获取当前工作目录
current_dir = os.getcwd()
print(f"当前工作目录: {current_dir}")

try:
    # 尝试导入TS_TCC_Model
    print("正在尝试导入TS_TCC_Model...")
    
    # 定义ts_tcc_model.py文件的路径
    model_file_path = os.path.abspath("d:\\CL_IMU\\TS-TCC\\models\\ts_tcc_model.py")
    print(f"模型文件路径: {model_file_path}")
    
    # 使用importlib导入模块
    spec = importlib.util.spec_from_file_location("ts_tcc_model", model_file_path)
    if spec is None:
        raise ImportError(f"无法从{model_file_path}创建模块规范")
    
    ts_tcc_model = importlib.util.module_from_spec(spec)
    sys.modules["ts_tcc_model"] = ts_tcc_model
    spec.loader.exec_module(ts_tcc_model)
    print("成功加载ts_tcc_model模块")
    
    # 尝试创建一个简单的配置对象
    class SimpleConfig:
        def __init__(self):
            self.input_channels = 3
            self.kernel_size = 8
            self.stride = 1
            self.dropout = 0.5
            self.final_out_channels = 128
            self.features_len = 10
            self.num_classes = 5
    
    # 创建配置对象
    config = SimpleConfig()
    print("创建配置对象成功")
    
    # 实例化TS_TCC_Model
    model = ts_tcc_model.TS_TCC_Model(config)
    print("成功实例化TS_TCC_Model")
    
    print("所有测试成功!")

except Exception as e:
    print(f"导入测试失败: {e}")
    traceback.print_exc()