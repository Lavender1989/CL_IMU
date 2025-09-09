import sys
import os
import importlib.util

# 获取当前工作目录
current_dir = os.path.abspath('F:\CL_IMU')
sys.path.append(current_dir)

try:
    print(f"当前工作目录: {current_dir}")

    # 导入配置文件
    simclr_configs_path = os.path.join(current_dir, 'TS-TCC', 'config_files', 'simclr_configs.py')
    print(f"尝试导入配置文件: {simclr_configs_path}")
    simclr_spec = importlib.util.spec_from_file_location('simclr_configs', simclr_configs_path)
    simclr_configs = importlib.util.module_from_spec(simclr_spec)
    simclr_spec.loader.exec_module(simclr_configs)
    print("成功导入配置文件模块")

    # 导入VirtualReal_Configs
    virtualreal_configs_path = os.path.join(current_dir, 'TS-TCC', 'config_files', 'VirtualReal_Configs.py')
    print(f"尝试导入配置文件: {virtualreal_configs_path}")
    virtualreal_spec = importlib.util.spec_from_file_location('VirtualReal_Configs', virtualreal_configs_path)
    VirtualReal_Configs = importlib.util.module_from_spec(virtualreal_spec)
    virtualreal_spec.loader.exec_module(VirtualReal_Configs)
    print("成功导入配置文件模块")

    # 导入数据加载器
    dataloader_path = os.path.join(current_dir, 'TS-TCC', 'dataloader', 'dataloader.py')
    print(f"尝试导入数据加载器: {dataloader_path}")
    dataloader_spec = importlib.util.spec_from_file_location('dataloader_module', dataloader_path)
    dataloader_module = importlib.util.module_from_spec(dataloader_spec)
    dataloader_spec.loader.exec_module(dataloader_module)
    Load_Dataset = dataloader_module.Load_Dataset
    print("成功导入数据加载器模块")

    # 导入TS_TCC_Model模型
    ts_tcc_model_path = os.path.join(current_dir, 'TS-TCC', 'models', 'ts_tcc_model.py')
    print(f"尝试导入模型: {ts_tcc_model_path}")
    ts_tcc_model_spec = importlib.util.spec_from_file_location('ts_tcc_model_module', ts_tcc_model_path)
    ts_tcc_model_module = importlib.util.module_from_spec(ts_tcc_model_spec)
    ts_tcc_model_spec.loader.exec_module(ts_tcc_model_module)
    TS_TCC_Model = ts_tcc_model_module.TS_TCC_Model
    print("成功导入TS_TCC_Model模型模块")

    # 导入simclr模型
    simclr_model_path = os.path.join(current_dir, 'TS-TCC', 'models', 'simclr_model.py')
    print(f"尝试导入模型: {simclr_model_path}")
    simclr_model_spec = importlib.util.spec_from_file_location('simclr_model_module', simclr_model_path)
    simclr_model_module = importlib.util.module_from_spec(simclr_model_spec)
    simclr_model_spec.loader.exec_module(simclr_model_module)
    SimCLRBaseModel = simclr_model_module.SimCLRBaseModel
    print("成功导入模型模块")

    # 导入工具函数
    utils_path = os.path.join(current_dir, 'TS-TCC', 'utils.py')
    print(f"尝试导入工具函数: {utils_path}")
    utils_spec = importlib.util.spec_from_file_location('utils_module', utils_path)
    utils_module = importlib.util.module_from_spec(utils_spec)
    utils_spec.loader.exec_module(utils_module)
    # 使用 fix_randomness 替代 set_seed
    set_seed = utils_module.fix_randomness
    print("成功导入工具函数")

    print("所有导入测试成功!")

except Exception as e:
    print(f"导入测试失败: {e}")
    import traceback
    traceback.print_exc()