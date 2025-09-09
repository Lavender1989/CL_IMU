import sys
import os
import importlib.util

# 获取当前工作目录
current_dir = os.path.abspath('d:\\CL_IMU')
sys.path.append(current_dir)

try:
    print(f"当前工作目录: {current_dir}")

    # 导入数据加载器
    dataloader_path = os.path.join(current_dir, 'TS-TCC', 'dataloader', 'dataloader.py')
    print(f"尝试导入数据加载器: {dataloader_path}")

    dataloader_spec = importlib.util.spec_from_file_location('dataloader_module', dataloader_path)
    if dataloader_spec is None:
        print("无法创建模块规范")
    else:
        dataloader_module = importlib.util.module_from_spec(dataloader_spec)
        print("成功创建模块对象")
        dataloader_spec.loader.exec_module(dataloader_module)
        print("成功执行模块")
        Load_Dataset = dataloader_module.Load_Dataset
        print("成功导入Load_Dataset类")

    print("所有导入测试成功!")

except Exception as e:
    print(f"导入测试失败: {e}")
    import traceback
    traceback.print_exc()