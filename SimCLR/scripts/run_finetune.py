import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import importlib
from training.pipeline import finetune_pipeline, finetune_pipeline_cpc

if __name__ == "__main__":
    config_module = importlib.import_module("configs.VRconfig")
    config = config_module.config
    seed = 24
    test_mode = 'linear'
    type = 'cpc'  # cpc_res
    # 获取预训练权重名称
    weight_name = config.get('add_conv_pretrain')['CPC']
    # 创建保存结果的文件夹路径
    # 从weight_name中提取目录路径并移除文件名
    result_folder = os.path.dirname(weight_name)
    os.makedirs(result_folder, exist_ok=True)
    result_folder = config['exp_dir']
    
    # 定义要测试的num值列表
    num_values = [1, 10, 25, 50, 100]
    result_file = os.path.join(result_folder, f'finetune_{type}.txt')
    with open(result_file, 'w') as f:
        for num in num_values:
            # 更新配置中的num参数
            config['num'] = num
            # 运行微调
            model, result, history = finetune_pipeline_cpc(config, type=type, seed=seed)
            # model, result, history = finetune_pipeline(config, test_mode, seed=seed)
            # 写入结果
            f.write(f"num={num}\n")
            f.write(f"{result}\n")
    
    print("所有微调实验已完成并保存结果至：", result_file)
    
