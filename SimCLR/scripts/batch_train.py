import os
import sys
import itertools
import importlib
from pathlib import Path

# 将项目根目录添加到Python路径
sys.path.append(str(Path(__file__).parent.parent))
from training.cpc_trainer_tensorflow import train_cpc

def main():
    # 加载配置模块
    config_module = importlib.import_module("configs.VRconfig")
    base_config = config_module.config
    base_exp_dir = base_config["exp_dir"]
    
    # 定义要测试的参数组合
    label_lists = [
        ['ankle', 'highKnee', 'Kneekick'],  # 3类动作
        ['ankle', 'highKnee', 'Kneekick', 'reverseLunge'],  # 4类动作
        base_config["label_list"]  # 默认5类动作
    ]
    num_vs = [100, 200, 500, 1000]
    epochs_list = [20, 50, 100, 200]
    
    # 生成所有参数组合
    # 生成所有参数组合并转换为列表以便多次访问
    param_combinations = list(itertools.product(label_lists, num_vs, epochs_list))
    
    for idx, (labels, num_v, epochs) in enumerate(param_combinations):
        # 创建实验目录
        label_count = len(labels)
        exp_subdir = f"label{label_count}_numV{num_v}_epochs{epochs}"
        exp_dir = os.path.join(base_exp_dir, "CPC_new_conv_layer", exp_subdir)
        
        # 复制基础配置并更新当前参数
        current_config = base_config.copy()
        current_config["label_list"] = labels
        current_config["num_v"] = num_v
        current_config["virtual_epochs"] = epochs
        current_config["exp_dir"] = exp_dir
        
        # 创建实验目录
        os.makedirs(exp_dir, exist_ok=True)
        
        # 打印当前训练信息
        print(f"\n=== 开始训练组合 {idx+1}/{len(param_combinations)} ===")
        print(f"类别: {labels} (共{label_count}类)")
        print(f"num_v: {num_v}, epochs: {epochs}")
        print(f"保存路径: {exp_dir}")
        
        train_cpc(current_config, seed=42)

if __name__ == "__main__":
    main()