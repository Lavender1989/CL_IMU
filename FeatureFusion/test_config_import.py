import sys
import os
import importlib.util

# 获取当前工作目录
current_dir = os.path.abspath('d:\\CL_IMU')
sys.path.append(current_dir)

try:
    print(f"当前工作目录: {current_dir}")

    # 导入配置文件
    config_path = os.path.join(current_dir, 'TS-TCC', 'config_files', 'simclr_configs.py')
    print(f"尝试导入配置文件: {config_path}")

    config_spec = importlib.util.spec_from_file_location('simclr_configs', config_path)
    if config_spec is None:
        print("无法创建模块规范")
    else:
        config_module = importlib.util.module_from_spec(config_spec)
        print("成功创建模块对象")
        config_spec.loader.exec_module(config_module)
        print("成功执行模块")
        config = config_module.SimCLR_Configs()
        print("成功创建配置对象")

    print("所有导入测试成功!")

except Exception as e:
    print(f"导入测试失败: {e}")
    import traceback
    traceback.print_exc()