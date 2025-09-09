import torch
import pdb  # debug
import os
import numpy as np
from datetime import datetime
import argparse
from utils import _logger, set_requires_grad
from dataloader.dataloader import data_generator
from trainer.trainer import Trainer, model_evaluate
from models.TC import TC
from utils import _calc_metrics, copy_Files
from models.model import base_Model
# Args selections
start_time = datetime.now()


parser = argparse.ArgumentParser()

######################## Model parameters ########################
home_dir = os.getcwd()
parser.add_argument('--experiment_description', default='VR', type=str,
                    help='Experiment Description')
parser.add_argument('--run_description', default='Spine_VR', type=str,
                    help='Experiment Description')
parser.add_argument('--seed', default=3, type=int,
                    help='seed value')
parser.add_argument('--training_mode', default='tl', type=str,
                    help='Modes of choice: random_init, supervised, self_supervised, self_supervisedGR, fine_tune, train_linear')
# 预训练数据集
parser.add_argument('--selected_dataset', default='TS-TCC/data/VirtualReal/ankle_highKnee_Kneekick_reverseLunge_sidetoside', type=str,
                    help='Dataset of choice: sleepEDF, HAR, Epilepsy, pFD, VirtualReal')
# 测试数据集
parser.add_argument('--test_dataset', default='TS-TCC/data/VirtualReal/spineSamplerate_real', type=str,
                        help='Dataset of choice: spine, DIP')
parser.add_argument('--logs_save_dir', default='TS-TCC/experiments_logs', type=str,
                    help='saving directory')
parser.add_argument('--device', default='cpu', type=str,
                    help='cpu or cuda')
parser.add_argument('--home_path', default=home_dir, type=str,
                    help='Project home directory')
parser.add_argument('--pretrained_model_path', default='ckp_last.pt', type=str,
                    help='pretrained model path')
# parser.add_argument('--sub_data_dir', default='window480\Real-10', type=str,
#                     help='Sub-directory inside VirtualReal containing train/val/test.pt')
# window480\AMASS2
# parser.add_argument('--sub_data_dir', default=None, type=str,
#                     help='Sub-directory inside VirtualReal containing train/val/test.pt')

args = parser.parse_args()



device = torch.device(args.device)
experiment_description = args.experiment_description
experiment_description = os.path.normpath(experiment_description)
data_type = args.selected_dataset
# sub_data_dir = os.path.normpath(args.sub_data_dir)
method = 'TS-TCC'
training_mode = args.training_mode
# fine_tune获取num
# if training_mode == "fine_tune":
#     num = int(args.sub_data_dir.split('\\')[1].split('-')[1]) if args.sub_data_dir.split('\\')[1].split('-')[0] == 'Real' else None
# else:
#     num = None
run_description = args.run_description

logs_save_dir = args.logs_save_dir
os.makedirs(logs_save_dir, exist_ok=True)
checkpoint_path = args.pretrained_model_path

# data_type_ = os.path.basename(data_type)
data_type_ = "VirtualReal"
exec(f'from config_files.{data_type_}_Configs import Config as Configs')
configs = Configs()

# ##### fix random seeds for reproducibility ########
SEED = args.seed
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False
np.random.seed(SEED)
#####################################################

experiment_log_dir = os.path.join(logs_save_dir, experiment_description, run_description, training_mode + f"_seed_{SEED}")
os.makedirs(experiment_log_dir, exist_ok=True)

# loop through domains
counter = 0
src_counter = 0


# Logging
log_file_name = os.path.join(experiment_log_dir, f"logs_{datetime.now().strftime('%d_%m_%Y_%H_%M_%S')}.log")
logger = _logger(log_file_name)
logger.debug("=" * 45)
# logger.debug(f'Dataset: {data_type}/{sub_data_dir}')
if training_mode == "train_linear" or "tl" or "fine_tune" or "supervised":
    logger.debug(f'Dataset: {args.test_dataset}')
else:
    logger.debug(f'Dataset: {args.selected_dataset}')
logger.debug(f'Method:  {method}')
logger.debug(f'Mode:    {training_mode}')
logger.debug("=" * 45)
logger.debug('TS-TCC Pre-training Started')
# Load datasets
# data_path = f"./data/{data_type}/{sub_data_dir}"
# data_path = os.path.join(data_type, sub_data_dir)
data_path = os.path.abspath(args.selected_dataset)
real_data_path = os.path.abspath(args.test_dataset)
if training_mode in ["fine_tune", "tl", "train_linear", "supervised"]:
    data_path = real_data_path
train_dl, valid_dl, test_dl = data_generator(data_path, configs, training_mode)
logger.debug("Data loaded ...")

# Load Model
model = base_Model(configs).to(device)
temporal_contr_model = TC(configs, device).to(device)

# pdb.set_trace()

if training_mode == "fine_tune":
    # load saved model of this experiment
    load_from_1 = os.path.join(logs_save_dir, experiment_description, run_description, f"self_supervised_seed_{SEED}", "saved_models", checkpoint_path)
    load_from_2 = os.path.join(logs_save_dir, experiment_description, run_description, f"self_supervisedGR_seed_{SEED}", "saved_models", checkpoint_path)
    if os.path.exists(load_from_1):
        load_from = load_from_1
    elif os.path.exists(load_from_2):
        load_from = load_from_2
    else:
        raise FileNotFoundError(f"Neither checkpoint found at:\n  {load_from_1}\n  {load_from_2}")
    # chkpoint = torch.load(os.path.join(load_from, "ckp_last.pt"), map_location=device)
    chkpoint = torch.load(load_from)

    pretrained_dict = chkpoint["model_state_dict"]
    model_dict = model.state_dict()
    del_list = ['logits']
    pretrained_dict_copy = pretrained_dict.copy()
    for i in pretrained_dict_copy.keys():
        for j in del_list:
            if j in i:
                del pretrained_dict[i]
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)

if training_mode == "train_linear" or "tl" in training_mode:
    load_from_1 = os.path.join(logs_save_dir, experiment_description, run_description, f"self_supervised_seed_{SEED}", "saved_models", checkpoint_path)
    load_from_2 = os.path.join(logs_save_dir, experiment_description, run_description, f"self_supervisedGR_seed_{SEED}", "saved_models", checkpoint_path)
    if os.path.exists(load_from_1):
        load_from = load_from_1
    elif os.path.exists(load_from_2):
        load_from = load_from_2
    else:
        raise FileNotFoundError(f"Neither checkpoint found at:\n  {load_from_1}\n  {load_from_2}")
    chkpoint = torch.load(load_from)
    pretrained_dict = chkpoint["model_state_dict"]
    model_dict = model.state_dict()

    # 1. filter out unnecessary keys
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}

    # delete these parameters (Ex: the linear layer at the end)
    del_list = ['logits']
    pretrained_dict_copy = pretrained_dict.copy()
    for i in pretrained_dict_copy.keys():
        for j in del_list:
            if j in i:
                del pretrained_dict[i]

    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    set_requires_grad(model, pretrained_dict, requires_grad=False)  # Freeze everything except last layer.

if training_mode == "random_init":
    model_dict = model.state_dict()

    # delete all the parameters except for logits
    del_list = ['logits']
    pretrained_dict_copy = model_dict.copy()
    for i in pretrained_dict_copy.keys():
        for j in del_list:
            if j in i:
                del model_dict[i]
    set_requires_grad(model, model_dict, requires_grad=False)  # Freeze everything except last layer.



model_optimizer = torch.optim.Adam(model.parameters(), lr=configs.lr, betas=(configs.beta1, configs.beta2), weight_decay=3e-4)
temporal_contr_optimizer = torch.optim.Adam(temporal_contr_model.parameters(), lr=configs.lr, betas=(configs.beta1, configs.beta2), weight_decay=3e-4)

# if training_mode == "self_supervised":  # to do it only once
    # copy_Files(os.path.join(logs_save_dir, experiment_description, run_description), data_type)

# Trainer
# pdb.set_trace()
Trainer(model, temporal_contr_model, model_optimizer, temporal_contr_optimizer, train_dl, valid_dl, test_dl, device, logger, configs, experiment_log_dir, training_mode)

if training_mode != "self_supervised":
    # Testing
    num = None
    outs = model_evaluate(model, temporal_contr_model, test_dl, device, training_mode)
    total_loss, total_acc, pred_labels, true_labels = outs
    _calc_metrics(pred_labels, true_labels, experiment_log_dir, args.home_path, num)

logger.debug(f"Training time is : {datetime.now()-start_time}")
