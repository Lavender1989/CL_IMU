import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim

__author__ = "C. I. Tang"
__copyright__ = "Copyright (C) 2020 C. I. Tang"

"""
Based on work of Tang et al.: https://arxiv.org/abs/2011.11542
Contact: cit27@cl.cam.ac.uk
License: GNU General Public License v3.0

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

class BaseModel(nn.Module):
    def __init__(self, input_shape, pool=True, model_name="base_model", weights_path=None):
        super(BaseModel, self).__init__()
        self.pool = pool
        self.model_name = model_name
        self.input_shape = input_shape  # 保存输入形状为类属性
        
        # 输入形状为 (window_size, num_channels)，PyTorch需要 (num_channels, window_size)
        num_channels = input_shape[1]
        
        # 卷积层定义
        self.conv1 = nn.Conv1d(
            in_channels=num_channels,
            out_channels=32,
            kernel_size=24,
            padding='valid'
        )
        self.dropout1 = nn.Dropout(0.1)
        
        self.conv2 = nn.Conv1d(
            in_channels=32,
            out_channels=64,
            kernel_size=16,
            padding='valid'
        )
        self.dropout2 = nn.Dropout(0.1)
        
        self.conv3 = nn.Conv1d(
            in_channels=64,
            out_channels=96,
            kernel_size=8,
            padding='valid'
        )
        self.dropout3 = nn.Dropout(0.1)
        
        # 全局最大池化层
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)
        
        # 加载权重（如有）
        if weights_path:
            self.load_weights(weights_path)

    def forward(self, x):
        # 输入形状转换: (batch, window_size, num_channels) -> (batch, num_channels, window_size)
        # 删除调试打印语句
        # print(x.shape)
        x = x.permute(0, 2, 1)
        # print(x.shape)
        # 卷积块1
        x = F.relu(self.conv1(x))
        x = self.dropout1(x)
        
        # 卷积块2
        x = F.relu(self.conv2(x))
        x = self.dropout2(x)
        
        # 卷积块3
        x = F.relu(self.conv3(x))
        x = self.dropout3(x)
        
        # 全局池化
        if self.pool:
            x = self.global_max_pool(x)
            x = x.squeeze(2)  # 移除最后一个维度
        
        return x

    def load_weights(self, weights_path):
        # 权重加载逻辑（如需从TensorFlow权重迁移可在此实现）
        pass

# 保持原有函数接口以便兼容其他代码
def create_base_model(input_shape, pool=True, model_name="base_model", weights_path=None):
    return BaseModel(input_shape, pool, model_name, weights_path)

class SimCLRHead(nn.Module):
    def __init__(self, base_model, hidden_1=256, hidden_2=128, hidden_3=50):
        super(SimCLRHead, self).__init__()
        self.base_model = base_model
        
        # 获取基础模型输出特征维度
        with torch.no_grad():
            # 使用base_model的input_shape属性
            dummy_input = torch.randn(1, *base_model.input_shape)
            # 调整输入形状以匹配PyTorch的通道优先格式
            # dummy_input = dummy_input.permute(0, 2, 1)
            output = base_model(dummy_input)
            feature_dim = output.shape[1]
        
        # 投影头定义
        self.projection_1 = nn.Linear(feature_dim, hidden_1)
        self.projection_2 = nn.Linear(hidden_1, hidden_2)
        self.projection_3 = nn.Linear(hidden_2, hidden_3)
        self.relu = nn.ReLU()
        
        # 设置模型名称
        self._name = f"{base_model.model_name}_simclr"

    def forward(self, x):
        # 通过基础模型获取特征
        x = self.base_model(x)
        
        # 投影头前向传播
        x = self.projection_1(x)
        x = self.relu(x)
        x = self.projection_2(x)
        x = self.relu(x)
        x = self.projection_3(x)
        
        return x

def attach_simclr_head(base_model, hidden_1=256, hidden_2=128, hidden_3=50):
    """
    Attach a 3-layer fully-connected encoding head

    Architecture:
        base_model
        -> Linear: hidden_1 units
        -> ReLU
        -> Linear: hidden_2 units
        -> ReLU
        -> Linear: hidden_3 units
    构建对比学习空间
    """
    return SimCLRHead(base_model, hidden_1, hidden_2, hidden_3)

    # Existing implementation remains unchanged
    

class LinearModelFromBaseCPC(nn.Module):
    def __init__(self, base_model, output_shape, intermediate_layer=6, mode='b_nc'):
        super(LinearModelFromBaseCPC, self).__init__()
        self.base_model = base_model
        self.mode = mode
        self.intermediate_layer = intermediate_layer
        self.output_shape = output_shape
        
        # 冻结基础模型参数
        for param in self.base_model.parameters():
            param.requires_grad = False
        
        # 根据模式确定特征提取路径
        if mode == 'b_nc':
            self.nested_base_model = base_model
            # 获取中间层输出特征维度
            with torch.no_grad():
                dummy_input = torch.randn(1, *base_model.input_shape)
                dummy_input = dummy_input.permute(0, 2, 1)  # (batch, channels, seq_len)
                x = dummy_input
                for layer in self.nested_base_model.layers[1:]:
                    x = layer(x)
                self.feature_dim = x.shape[-1]
        elif mode in ['nc_b', 'nc_b_nc']:
            self.nested_model_index = 2
            self.nested_base_model = base_model.layers[self.nested_model_index]
            # 获取中间层输出特征维度
            with torch.no_grad():
                dummy_input = torch.randn(1, *base_model.input_shape)
                dummy_input = dummy_input.permute(0, 2, 1)
                x = dummy_input
                # 新增卷积层路径
                for layer in base_model.layers[1:self.nested_model_index]:
                    x = layer(x)
                # 原base_model中间层路径
                for layer in self.nested_base_model.layers[1:intermediate_layer+1]:
                    x = layer(x)
                self.feature_dim = x.shape[-1]
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        
        # 分类头定义
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Linear(self.feature_dim, output_shape)
        # SGD优化器 (在训练代码中单独设置)
        self.optimizer = optim.SGD(self.parameters(), lr=0.03)
        # 损失函数 (在训练代码中单独使用)
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, x):
        # 输入形状转换: (batch, window_size, num_channels) -> (batch, num_channels, window_size)
        x = x.permute(0, 2, 1)
        
        # 根据模式提取特征
        if self.mode == 'b_nc':
            for layer in self.nested_base_model.layers[1:]:
                x = layer(x)
        elif self.mode in ['nc_b', 'nc_b_nc']:
            # 新增卷积层路径
            for layer in self.base_model.layers[1:self.nested_model_index]:
                x = layer(x)
            # 原base_model中间层路径
            for layer in self.nested_base_model.layers[1:self.intermediate_layer+1]:
                x = layer(x)
        
        # 全局池化和分类
        x = self.global_max_pool(x)
        x = x.squeeze(2)  # 移除池化后的维度
        x = self.fc(x)
        x = F.softmax(x, dim=1)
        
        return x

def create_linear_model_from_base_cpc_model(base_model, output_shape, intermediate_layer=6, mode='b_nc'):
    """Create linear classification model from base CPC model with global pooling and dense layer"""
    return LinearModelFromBaseCPC(base_model, output_shape, intermediate_layer, mode)

class LinearModelFromBaseCPCAddRes(nn.Module):
    def __init__(self, base_model, cpc_encoder, output_shape, intermediate_layer=6):
        super(LinearModelFromBaseCPCAddRes, self).__init__()
        self.base_model = base_model
        self.cpc_encoder = cpc_encoder
        self.intermediate_layer = intermediate_layer
        
        # 冻结基础模型和CPC编码器参数
        for param in self.base_model.parameters():
            param.requires_grad = False
        for param in self.cpc_encoder.parameters():
            param.requires_grad = False
        
        # 获取CPC编码器输出通道数
        with torch.no_grad():
            dummy_input = torch.randn(1, *base_model.input_shape)
            dummy_input = dummy_input.permute(0, 2, 1)
            cpc_output = cpc_encoder(dummy_input)
            self.cpc_output_channels = cpc_output.shape[1]  # (batch, channels, seq_len)
        
        # 残差调整卷积层
        self.residual_adjust = nn.Conv1d(
            in_channels=base_model.layers[intermediate_layer].out_channels,
            out_channels=self.cpc_output_channels,
            kernel_size=1,
            padding='same'
        )
        
        # 分类头
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Linear(self.cpc_output_channels, output_shape)
        self.relu = nn.ReLU()
        
        # 优化器
        self.optimizer = optim.SGD(self.parameters(), lr=0.03)
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, x):
        # 输入形状转换: (batch, window_size, num_channels) -> (batch, num_channels, window_size)
        x = x.permute(0, 2, 1)
        
        # 获取基础模型中间层输出
        base_features = x
        for layer in self.base_model.layers[:self.intermediate_layer+1]:
            base_features = layer(base_features)
        
        # 获取CPC编码器输出
        cpc_features = self.cpc_encoder(x)
        
        # 调整基础模型特征通道数以匹配CPC输出
        adjusted_base = self.residual_adjust(base_features)
        
        # 残差连接
        x = adjusted_base + cpc_features
        x = self.relu(x)
        
        # 全局池化和分类
        x = self.global_max_pool(x)
        x = x.squeeze(2)
        x = self.fc(x)
        x = F.softmax(x, dim=1)
        
        return x

def create_linear_model_from_base_cpc_add_res_model(base_model, cpc_encoder, output_shape, intermediate_layer=6):
    """Create linear classification model with residual connection from base model to CPC encoder output"""
    return LinearModelFromBaseCPCAddRes(base_model, cpc_encoder, output_shape, intermediate_layer)

class LinearModelFromBase(nn.Module):
    def __init__(self, base_model, output_shape, intermediate_layer=7):
        super(LinearModelFromBase, self).__init__()
        self.base_model = base_model
        self.intermediate_layer = intermediate_layer
        
        # 冻结基础模型参数
        for param in self.base_model.parameters():
            param.requires_grad = False
        
        # 获取中间层输出特征维度
        with torch.no_grad():
            dummy_input = torch.randn(1, *base_model.input_shape)
            dummy_input = dummy_input.permute(0, 2, 1)
            x = dummy_input
            for layer in base_model.layers[:intermediate_layer+1]:
                x = layer(x)
            # 如果是卷积层输出，需要全局池化
            if len(x.shape) == 3:  # (batch, channels, seq_len)
                self.global_pool = nn.AdaptiveMaxPool1d(1)
                x = self.global_pool(x)
                x = x.squeeze(2)
            self.feature_dim = x.shape[-1]
        
        # 分类头
        self.fc = nn.Linear(self.feature_dim, output_shape)
        
        # 优化器
        self.optimizer = optim.SGD(self.parameters(), lr=0.03)
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, x):
        # 输入形状转换
        x = x.permute(0, 2, 1)
        
        # 获取中间层特征
        for layer in self.base_model.layers[:self.intermediate_layer+1]:
            x = layer(x)
        
        # 全局池化（如果需要）
        if hasattr(self, 'global_pool'):
            x = self.global_pool(x)
            x = x.squeeze(2)
        
        # 分类
        x = self.fc(x)
        x = F.softmax(x, dim=1)
        
        return x

def create_linear_model_from_base_model(base_model, output_shape, intermediate_layer=7):
    """
    Create a linear classification model from the base mode, using activitations from an intermediate layer

    Architecture:
        base_model-intermediate_layer
        -> Linear: output_shape units
        -> Softmax
    
    Optimizer: SGD
    Loss: CrossEntropyLoss

    Parameters:
        base_model
            the base model from which the activations are extracted
        
        output_shape
            number of output classifiction categories

        intermediate_layer
            the index of the intermediate layer from which the activations are extracted
    
    Returns:
        trainable_model (nn.Module)
    """
    return LinearModelFromBase(base_model, output_shape, intermediate_layer)


class FullClassificationModelFromBase(nn.Module):
    def __init__(self, base_model, output_shape, model_name="TPN", intermediate_layer=7, last_freeze_layer=4):
        super(FullClassificationModelFromBase, self).__init__()
        self.base_model = base_model
        self.intermediate_layer = intermediate_layer
        self.model_name = model_name
        
        # 设置基础模型层的冻结状态
        for i, layer in enumerate(base_model.layers):
            layer.trainable = (i > last_freeze_layer)
        
        # 获取中间层输出特征维度
        with torch.no_grad():
            dummy_input = torch.randn(1, *base_model.input_shape)
            dummy_input = dummy_input.permute(0, 2, 1)
            x = dummy_input
            for layer in base_model.layers[:intermediate_layer+1]:
                x = layer(x)
            # 如果是卷积层输出，需要全局池化
            if len(x.shape) == 3:  # (batch, channels, seq_len)
                self.global_pool = nn.AdaptiveMaxPool1d(1)
                x = self.global_pool(x)
                x = x.squeeze(2)
            self.feature_dim = x.shape[-1]
        
        # 分类头 (2层全连接)
        self.fc1 = nn.Linear(self.feature_dim, 1024)
        self.fc2 = nn.Linear(1024, output_shape)
        self.relu = nn.ReLU()
        
        # 优化器
        self.optimizer = optim.Adam(self.parameters(), lr=0.001)
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, x):
        # 输入形状转换
        x = x.permute(0, 2, 1)
        
        # 获取中间层特征
        for layer in self.base_model.layers[:self.intermediate_layer+1]:
            x = layer(x)
        
        # 全局池化（如果需要）
        if hasattr(self, 'global_pool'):
            x = self.global_pool(x)
            x = x.squeeze(2)
        
        # 分类头前向传播
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = F.softmax(x, dim=1)
        
        return x

def create_full_classification_model_from_base_model(base_model, output_shape, model_name="TPN", intermediate_layer=7, last_freeze_layer=4):
    """
    Create a full 2-layer classification model from the base mode, using activitations from an intermediate layer with partial freezing

    Architecture:
        base_model-intermediate_layer
        -> Linear: 1024 units
        -> ReLU
        -> Linear: output_shape units
        -> Softmax
    
    Optimizer: Adam
    Loss: CrossEntropyLoss

    Parameters:
        base_model
            the base model from which the activations are extracted
        
        output_shape
            number of output classifiction categories

        model_name
            name of the output model

        intermediate_layer
            the index of the intermediate layer from which the activations are extracted

        last_freeze_layer
            the index of the last layer to be frozen for fine-tuning (including the layer with the index)
    
    Returns:
        trainable_model (nn.Module)
    """
    return FullClassificationModelFromBase(base_model, output_shape, model_name, intermediate_layer, last_freeze_layer)


class IntermediateModelFromBase(nn.Module):
    def __init__(self, base_model, intermediate_layer=7):
        super(IntermediateModelFromBase, self).__init__()
        self.base_model = base_model
        self.intermediate_layer = intermediate_layer
        
        # 冻结基础模型参数
        for param in base_model.parameters():
            param.requires_grad = False
        
        # 存储中间层
        self.intermediate_layers = nn.Sequential(*base_model.layers[:intermediate_layer+1])

    def forward(self, x):
        # 输入形状转换
        x = x.permute(0, 2, 1)
        
        # 获取中间层输出
        x = self.intermediate_layers(x)
        
        return x

def extract_intermediate_model_from_base_model(base_model, intermediate_layer=7):
    """
    Create an intermediate model from base mode, which outputs embeddings of the intermediate layer

    Parameters:
        base_model
            the base model from which the intermediate model is built
        
        intermediate_layer
            the index of the intermediate layer from which the activations are extracted

    Returns:
        model (nn.Module)
    """
    return IntermediateModelFromBase(base_model, intermediate_layer)


class AddNewConvLayer(nn.Module):
    def __init__(self, base_model, filters=64, kernel_size=3, mode='b_nc'):
        super(AddNewConvLayer, self).__init__()
        self.base_model = base_model
        self.mode = mode
        
        # 冻结基础模型参数
        for param in base_model.parameters():
            param.requires_grad = False
        
        # 根据模式添加新卷积层
        if mode == 'b_nc':
            # 在base_model后面添加卷积层
            self.new_conv_after = nn.Conv1d(
                in_channels=base_model.layers[-1].out_channels if base_model.pool else base_model.layers[-1].out_channels,
                out_channels=filters,
                kernel_size=kernel_size,
                padding='same'
            )
            self.relu = nn.ReLU()
        elif mode == 'nc_b':
            # 在base_model前面添加卷积层
            self.new_conv_before = nn.Conv1d(
                in_channels=base_model.input_shape[1],
                out_channels=base_model.input_shape[1],  # 保持通道数不变
                kernel_size=kernel_size,
                padding='same'
            )
            self.relu = nn.ReLU()
        elif mode == 'nc_b_nc':
            # 在base_model前后都添加卷积层
            self.new_conv_before = nn.Conv1d(
                in_channels=base_model.input_shape[1],
                out_channels=base_model.input_shape[1],  # 保持通道数不变
                kernel_size=kernel_size,
                padding='same'
            )
            self.new_conv_after = nn.Conv1d(
                in_channels=base_model.layers[-1].out_channels if base_model.pool else base_model.layers[-1].out_channels,
                out_channels=filters,
                kernel_size=kernel_size,
                padding='same'
            )
            self.relu = nn.ReLU()
        else:
            raise ValueError(f"Unsupported mode: {mode}")

    def forward(self, x):
        # 输入形状转换: (batch, window_size, num_channels) -> (batch, num_channels, window_size)
        x = x.permute(0, 2, 1)
        
        if self.mode == 'b_nc':
            # 基础模型前向传播
            x = self.base_model(x)
            # 添加后面的卷积层
            x = self.new_conv_after(x)
            x = self.relu(x)
        elif self.mode == 'nc_b':
            # 添加前面的卷积层
            x = self.new_conv_before(x)
            x = self.relu(x)
            # 基础模型前向传播
            x = self.base_model(x)
        elif self.mode == 'nc_b_nc':
            # 添加前面的卷积层
            x = self.new_conv_before(x)
            x = self.relu(x)
            # 基础模型前向传播
            x = self.base_model(x)
            # 添加后面的卷积层
            x = self.new_conv_after(x)
            x = self.relu(x)
        
        return x

def add_new_conv_layer(base_model, filters=64, kernel_size=3, mode='b_nc'):
    """
    Add new convolutional layers to the base model in different configurations.
    
    Modes:
    - 'b_nc': Add convolution layer after the base model
    - 'nc_b': Add convolution layer before the base model
    - 'nc_b_nc': Add convolution layers both before and after
    """
    return AddNewConvLayer(base_model, filters, kernel_size, mode)
    

