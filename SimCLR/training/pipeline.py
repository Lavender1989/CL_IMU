import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from training.finetune import linear_evaluation, full_evaluation, cpc_linear_evaluation
from training.pretrain import *
from data_processing.data_pre_processing import process_finetune_dataset, process_dataset_with_sliding_window
from data_processing.transformations import *
import models.simclr_utilities as simclr_utilities
import models.simclr_models as simclr_models

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from datetime import datetime
from pathlib import Path
import numpy as np
import seaborn as sns

def pretrain_pipeline(config, data_type, modes='SimCLR'):
    seed = config['pretrain_seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    sns.set_context('poster')
    working_directory = config['exp_dir']
    if modes == 'SimCLR':
        data_dict = torch.load(config['dataset']['pretrain'][modes])[data_type]
    elif modes == 'CVAE':
        data_dict = torch.load(config['dataset']['pretrain'][modes])
    window_size= config['window_size']
    input_shape = config['input_shape']
    output_shape = len(config['label_list_v'])

    np_train_v, np_val_v, np_test_v = process_dataset_with_sliding_window(
        data_dict=data_dict,
        output_shape=output_shape,
        window_size=window_size,
        shift=window_size//2,
        normalise_dataset=True,
        test_size=0.2,
        val_size=0.2)
    
    batch_size, pretrain_epochs, temperature, decay_steps = config['batch_size'], config['pretrain_epochs'], config['temperature'], config['decay_steps']
    base_model = simclr_models.create_base_model(input_shape, model_name="base_model")
    simclr_model = simclr_models.attach_simclr_head(base_model)
    print(simclr_model)
    
    start_time = datetime.now()
    start_time_str = start_time.strftime("%Y%m%d-%H%M%S")
    torch.set_default_dtype(torch.float32)
    optimizer = optim.SGD(simclr_model.parameters(), lr=0.1, momentum=0.9)
    scheduler = CosineAnnealingLR(optimizer, T_max=decay_steps, eta_min=0)

    if modes =='SimCLR':
        transformation_multiple = 1
        transform_funcs = [
            # scaling_transform_vectorized, # Use Scaling trasnformation
            rotation_transform_vectorized # Use rotation trasnformation
        ]  # 对数据进行的变换
        transformation_function = simclr_utilities.generate_composite_transform_function_simple(transform_funcs)
        simclr_model_save_path = pretrain_simclr_model(simclr_model, np_train_v, optimizer, batch_size, transformation_function, 
            temperature, pretrain_epochs, working_directory, start_time_str)
    elif modes == 'CVAE':
        # 拆分数据
        np_train_v1 = (np_train_v[0][:, :, :3], np_train_v[1])
        np_train_v2 = (np_train_v[0][:, :, 3:], np_train_v[1])
        np_val_v1 = (np_val_v[0][:, :, :3], np_val_v[1])
        np_val_v2 = (np_val_v[0][:, :, 3:], np_val_v[1])
        np_test_v1 = (np_test_v[0][:, :, :3], np_test_v[1])
        np_test_v2 = (np_test_v[0][:, :, 3:], np_test_v[1])
        simclr_model_save_path = pretrain_cvae_model(simclr_model, np_train_v1, np_train_v2, optimizer, batch_size, 
                          temperature, pretrain_epochs, working_directory, start_time_str)
    return simclr_model_save_path


def finetune_pipeline(config, modes='linear', seed=42):
    real_data_path = config['dataset']['finetune']['real']
    virtual_data_path = config['dataset']['finetune']['virtual']
    data_dict_r = torch.load(real_data_path)['real']
    data_dict_v = torch.load(virtual_data_path)['virtual']

    np_train_r, np_val_r, np_test_r = process_finetune_dataset(
        data_dict=data_dict_r,
        label_list=config['label_list'],
        window_size=config['window_size'], shift=int(config['window_size']/2),
        method='num', num_samples=config['num'], normalise_dataset=True, seed=seed
    )
    np_train_v, np_val_v, np_test_v = process_finetune_dataset(
        data_dict=data_dict_v,
        label_list=config['label_list'],
        window_size=config['window_size'], shift=int(config['window_size']/2),
        method='num', num_samples=100, normalise_dataset=True, seed=seed
    )

    if config['base_encoder'] == "SimCLR":
        base_model = torch.load(config['pretrained_paths']['SimCLR'])
    elif config['base_encoder'] == "CVAE":
        base_model = torch.load(config['pretrained_paths']['CVAE'])
    else:
        raise ValueError("Unsupported base encoder type")
    
    run_time = datetime.now().strftime("%Y%m%d")

    # 不同微调流程
    if modes == 'full':
        save_dir = Path(f"{config['exp_dir']}/{config['base_encoder']}_num_{config['num']}_{run_time}_{config['real_finetune_strategy']}")
        os.makedirs(save_dir, exist_ok=True)
        model, result, history = full_evaluation(config, base_model, save_dir, np_train_r, np_val_r, np_test_r,
                                            np_train_v, np_val_v, np_test_v, seed)
    elif modes == 'linear':
        working_directory = config['exp_dir']
        model, result, history, _ = linear_evaluation(config, base_model, np_train_r, np_val_r, np_test_r, working_directory=working_directory,
                      start_time_str=run_time)
    else:
        raise ValueError(f"Unknown mode: {modes}")
        
    return model, result, history


def finetune_pipeline_cpc(config, type, seed=42):
    real_data_path = config['dataset']['finetune']['real']
    data_dict_r = torch.load(real_data_path)['real']
    mode = config['conv_layer_mode']

    np_train_r, np_val_r, np_test_r = process_finetune_dataset(
        data_dict=data_dict_r,
        label_list=config['label_list'],
        window_size=int(config['window_size']), shift=int(config['window_size']/2),
        method='num', num_samples=config['num'], normalise_dataset=True, seed=seed
    )
    run_time = datetime.now().strftime("%Y%m%d")
    model, result, history, _ = cpc_linear_evaluation(config, np_train_r, np_val_r, np_test_r, start_time_str=run_time,
                      type=type, mode=mode)
    return model, result, history