"""
测试Virtual data和Real data的对应关系：
    利用base_model相同的结构和单层分类器测试
    1. 虚拟数据训练base_model + 分类层
    2. 虚拟数据训练base_model + 真实数据微调分类层 [1~100]
"""

import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import importlib
import torch
from datetime import datetime
from training.finetune import virtual_pretrain_evaluation, virtual_combine_real_evaluation
from data_processing.data_pre_processing import process_finetune_dataset, process_dataset_with_sliding_window


if __name__ == "__main__":
    config_module = importlib.import_module("configs.VRconfig")
    config = config_module.config
    seed = 42
    real_data_path = config['dataset']['finetune']['real']
    data_dict_r = torch.load(real_data_path)['real']
    virtual_data_path = config['dataset']['finetune']['virtual']
    data_dict_v = torch.load(virtual_data_path)['virtual']
    np_train_r, np_val_r, np_test_r = process_finetune_dataset(
        data_dict=data_dict_r,
        label_list=config['label_list'],
        window_size=int(config['window_size']), shift=int(config['window_size']/2),
        method='ratio', ratio=[0.6,0.2,0.2], normalise_dataset=True, seed=seed
    )
    np_train_v, np_val_v, np_test_v = process_finetune_dataset(
        data_dict=data_dict_v,
        label_list=config['label_list'],
        window_size=int(config['window_size']), shift=int(config['window_size']/2),
        method='ratio', ratio=[0.8,0.2,0], normalise_dataset=True, seed=seed
    )
    run_time = datetime.now().strftime("%Y%m%d")
    # results_dic = virtual_pretrain_evaluation(config, np_train_v, np_val_v, np_train_r, np_val_r, np_test_r, config['exp_dir'], run_time)
    # print(f"no_finetune_result: {results_dic['no_finetune_result']}")
    # print(f"finetune_result: {results_dic['finetune_result']}")

    # 混合训练
    res = virtual_combine_real_evaluation(config, np_train_v, np_val_v, np_train_r, np_val_r, np_test_r, config['exp_dir'], run_time)
    print("虚拟100%+真实60%")
    print(res[0])
    print("真实60%")
    print(res[1])


