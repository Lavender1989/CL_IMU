"""
模型的权重从.hdf5迁移到.pt
"""
import tensorflow as tf
import numpy as np
import torch
import copy

# 读取.hdf5文件
# 读取.pt文件
def check_layers_name(model_tf, model_pt):
    print(model_tf.summary())  # TF层名
    print(model_pt['model_state_dict'].keys()) 

def load_weights(model):
    weights = {}
    for layer in model.layers:
        for w in layer.weights:
            weights[w.name] = w.numpy()
    return weights

def CNN_trans(weights):
    converted = {}
    # conv1d (Conv1D) — TF: (kernel_size, in_channels, out_channels)
    converted['conv1.weight'] = torch.tensor(weights['conv1d/kernel:0']).permute(2, 1, 0)  # → PT: (out, in, k)
    converted['conv1.bias']   = torch.tensor(weights['conv1d/bias:0'])

    # conv1d_1
    converted['conv2.weight'] = torch.tensor(weights['conv1d_1/kernel:0']).permute(2, 1, 0)
    converted['conv2.bias']   = torch.tensor(weights['conv1d_1/bias:0'])

    # conv1d_2
    converted['conv3.weight'] = torch.tensor(weights['conv1d_2/kernel:0']).permute(2, 1, 0)
    converted['conv3.bias']   = torch.tensor(weights['conv1d_2/bias:0'])
    return converted

def CNN_linear_trans(weights):
    converted = CNN_trans(weights)
    converted['classifier.weight'] = torch.tensor(weights['dense_3/kernel:0']).permute(1,0)
    converted['classifier.bias'] = torch.tensor(weights['dense_3/bias:0'])
    return converted


def save_torch(pretrained_dict, converted):
    pretrained_dict['conv1.weight'] = converted['conv1.weight']
    pretrained_dict['conv1.bias'] = converted['conv1.bias']
    pretrained_dict['conv2.weight'] = converted['conv2.weight']
    pretrained_dict['conv2.bias'] = converted['conv2.bias']
    pretrained_dict['conv3.weight'] = converted['conv3.weight']
    pretrained_dict['conv3.bias'] = converted['conv3.bias']
    return pretrained_dict

def save_linear_torch(pretrained_dict, converted):
    pretrained_dict = save_torch(pretrained_dict, converted)
    pretrained_dict['classifier.weight'] = converted['classifier.weight']
    pretrained_dict['classifier.bias'] = converted['classifier.bias']
    return pretrained_dict

def change_CNN_process(model_tf, model_pt):
    """
    将CNN层的权重从TensorFlow转换为PyTorch格式
    """
    weights = load_weights(model_tf)
    converted = CNN_trans(weights) 
    pretrained_dict = model_pt['model_state_dict']
    pretrained_dict = save_torch(pretrained_dict, converted)
    return model_pt

def change_CNN_and_Linear(model_tf, model_pt):
    """
    将CNN层和Linear层的权重从TensorFlow转换为PyTorch格式
    """
    weights = load_weights(model_tf)
    converted = CNN_linear_trans(weights)
    pretrained_dict = model_pt['model_state_dict']
    pretrained_dict = save_linear_torch(pretrained_dict, converted)
    return model_pt



if __name__ == "__main__":
    # simclr原始权重
    model1_tf = tf.keras.models.load_model(r't5_torch\20250416-100833_simclr.hdf5', compile=False)
    # 引入cvae后权重
    model2_tf = tf.keras.models.load_model(r't5_torch\20250426-162317_simclr.hdf5', compile=False)
    # 预训练结构
    model1_pt = torch.load(r'experiments_logs\simclr_pretrain\AMASS2\self_supervised_seed_3\saved_models\ckp_last.pt',
                           map_location=torch.device('cpu'))
    model2_pt = copy.deepcopy(model1_pt)
    # 微调结构
    model2_tf_linear = tf.keras.models.load_model(r't5_torch\20250804-134044_simclr_linear_eval.keras', compile=False)
    model2_pt_linear = torch.load(r'experiments_logs\simclr_pretrain\AMASS2\train_linear_seed_3\saved_models\ckp_last.pt',
                            map_location=torch.device('cpu'))
    
    # 保存SimCLR和CVAE CNN  
    # model1_pt = change_CNN_process(model1_tf, model1_pt)
    # model2_pt = change_CNN_process(model2_tf, model2_pt)

    # 保存SimCLR和CVAE 微调权重
    model2_pt_linear = change_CNN_and_Linear(model2_tf_linear, model2_pt_linear)
    torch.save(model2_pt_linear, r't5_torch\converted_simclr_cvae_linear_layers.pt')


