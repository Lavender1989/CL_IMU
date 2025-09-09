import torch
import os
import numpy as np
from datetime import datetime
from config_files.simclr_configs import SimCLR_Configs
from dataloader.simclr_dataloader import simclr_data_generator
from dataloader.dataloader import data_generator
from models.simclr_model import *
from trainer.simclr_trainer import SimCLRTrainer, model_evaluate
from utils import _logger, set_requires_grad, _calc_metrics
import argparse

home_dir = os.getcwd()
def get_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument('--experiment_description', default='simclr_pretrain', type=str,
                        help='Experiment Description')
    parser.add_argument('--run_description', default='', type=str,
                        help='Experiment Description')
    parser.add_argument('--seed', default=3, type=int,
                        help='seed value')
    parser.add_argument('--training_mode', default='fine_tune', type=str,
                    help='Modes of choice: random_init, supervised, self_supervised, self_supervisedGR, fine_tune, train_linear' \
                    'train_linear_simclr是指将在原来的代码中训练好的权重转成torch格式直接测试 不再训练')
    parser.add_argument('--selected_dataset', default='TS-TCC\data\VirtualReal\AMASS2', type=str,
                        help='Dataset of choice: sleepEDF, HAR, Epilepsy, pFD, VirtualReal')
    parser.add_argument('--test_dataset', default=r'TS-TCC\data\VirtualReal\20250828\num1', type=str,
                        help='Dataset of choice: spine, DIP')
    parser.add_argument('--logs_save_dir', default='experiments_logs', type=str,
                        help='saving directory')
    parser.add_argument('--device', default='cpu', type=str,
                        help='cpu or cuda')
    parser.add_argument('--home_path', default=home_dir, type=str,
                        help='Project home directory')
    parser.add_argument('--pretrained_model_path', default='ckp_last.pt', type=str,
                        help='pretrained model path')
    return parser
    

def main():
    start_time = datetime.now()
    # 初始化配置
    config = SimCLR_Configs()
    parser = get_parser()
    args = parser.parse_args()
    device = torch.device(args.device)
    training_mode = args.training_mode
    dataset_name = os.path.basename(os.path.normpath(args.selected_dataset))

    SEED = args.seed
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    np.random.seed(SEED)
    
    # 创建实验日志目录
    experiment_description = args.experiment_description
    experiment_dir = os.path.abspath(os.path.join(home_dir, 'experiments_logs', 
                                                  experiment_description, 
                                                  dataset_name))
    experiment_log_dir = os.path.join(experiment_dir, training_mode + f"_seed_{SEED}")
    os.makedirs(experiment_log_dir, exist_ok=True)
    data_path = os.path.abspath(args.selected_dataset)
    real_data_path = os.path.abspath(args.test_dataset)
    # 初始化日志
    logger = _logger(os.path.join(experiment_log_dir, f'logs_{datetime.now().strftime("%d_%m_%Y_%H_%M_%S")}.log'))
    logger.debug("=" * 45)
    if training_mode == "fine_tune" or "tl" or "train_linear":
        logger.debug(f'Dataset: {args.test_dataset}')
    else:
        logger.debug(f'Dataset: {args.selected_dataset}')
    logger.debug('Method: SimCLR')
    logger.debug(f'Mode: {args.training_mode}')

    logger.debug("=" * 45)
    # 加载数据
    logger.debug("Data loaded ...")
    
    if training_mode == "fine_tune" or "tl" or "train_linear" or "supervised":
        train_dl, valid_dl, test_dl = data_generator(real_data_path, config, args.training_mode)
    else:
        train_dl, valid_dl, test_dl = data_generator(data_path, config, args.training_mode)

    # 构建模型
    model = SimCLRBaseModel(config).to(device)
    simclr_model = SimCLRHead(config).to(device)

    # 直接测试之前训练好的模型
    if training_mode == "train_linear_simclr":
        # 加载之前训练好的模型
        checkpoint = torch.load('t5_torch/converted_simclr_cvae_linear_layers.pt', map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        outs = model_evaluate(model, simclr_model, test_dl, device, training_mode)
        total_loss, total_acc, pred_labels, true_labels = outs
        _calc_metrics(pred_labels, true_labels, experiment_log_dir, args.home_path)
        logger.debug('\nEvaluate on the Test set:')
        logger.debug(f'Test loss      :{total_loss:0.4f}\t | Test Accuracy      : {total_acc:0.4f}')
        logger.debug(f"Testing time is : {datetime.now()-start_time}")
        return


    if training_mode == "fine_tune": 
        """
            TS-TCC 的 fine-tune 好像是半监督训练 没有冻结原始的CNN特征
        """
        # 需要注意的是这里的测试数据集是真实数据 名称和虚拟数据不一致 但是需要提取虚拟数据的预训练结果
        load_from = os.path.join(os.path.join(experiment_dir, f"self_supervised_seed_{SEED}", "saved_models"))
        # chkpoint = torch.load(os.path.join(load_from, "ckp_last.pt"), map_location=device)
        chkpoint = torch.load(os.path.join(load_from, "converted_simclr_conv_layers.pt"), map_location=device)

        pretrained_dict = chkpoint["model_state_dict"]
        model_dict = model.state_dict()
        del_list = ['logits']  # 删除分类头的权重
        pretrained_dict_copy = pretrained_dict.copy()
        for i in pretrained_dict_copy.keys():
            for j in del_list:
                if j in i:
                    del pretrained_dict[i]
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
    if training_mode in ["train_linear", "tl"]:
        # 按照TS-TCC的方式训练
        load_from = os.path.join(os.path.join(experiment_dir, f"self_supervised_seed_{SEED}", "saved_models"))
        # chkpoint = torch.load(os.path.join(load_from, "ckp_last.pt"), map_location=device)
        chkpoint = torch.load(os.path.join(load_from, "converted_simclr_conv_layers.pt"), map_location=device)
        pretrained_dict = chkpoint["model_state_dict"]
        model_dict = model.state_dict()

        # 1. filter out unnecessary keys
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}

        # delete these parameters (Ex: the linear layer at the end)
        del_list = ['classifier']
        pretrained_dict_copy = pretrained_dict.copy()
        for i in pretrained_dict_copy.keys():
            for j in del_list:
                if j in i:
                    del pretrained_dict[i]

        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        set_requires_grad(model, pretrained_dict, requires_grad=False)  # Freeze everything except last layer.


    
    # 1. 使用SGD优化器和余弦退火学习率调度器，匹配原始SimCLR配置
    model_optimizer = torch.optim.SGD(model.parameters(), lr=config.initial_lr, 
                                weight_decay=config.weight_decay)
    simclr_model_optimizer = torch.optim.SGD(simclr_model.parameters(), lr=config.initial_lr, 
                                momentum=config.momentum, weight_decay=config.weight_decay)
    # 2. 使用和TS-TCC相同的学习率调度器
    # model_optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, betas=(config.beta1, config.beta2), weight_decay=3e-4)
    # simclr_model_optimizer = torch.optim.Adam(simclr_model.parameters(), lr=config.lr, betas=(config.beta1, config.beta2), weight_decay=3e-4)
    SimCLRTrainer(model, simclr_model, model_optimizer, simclr_model_optimizer,
                  train_dl, valid_dl, test_dl, device, logger, config, experiment_log_dir, training_mode)
    
    if training_mode != "self_supervised":
        outs = model_evaluate(model, simclr_model, test_dl, device, training_mode)
        total_loss, total_acc, pred_labels, true_labels = outs
        _calc_metrics(pred_labels, true_labels, experiment_log_dir, args.home_path)



    logger.debug(f"Training time is : {datetime.now()-start_time}")
    
    
if __name__ == '__main__':
    main()