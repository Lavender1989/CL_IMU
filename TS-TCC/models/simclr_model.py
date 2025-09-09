import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torchsummary import summary

class SimCLRBaseModel(nn.Module):
    """
        input shape [batch, seq_len, input_channel]
    """
    def __init__(self, config, model_name="simclr_base_model", weights_path=None):
        super(SimCLRBaseModel, self).__init__()

        self.model_name = model_name
        
        self.conv1 = nn.Conv1d(
            in_channels=config.input_channel,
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
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)
        self.classifier = nn.Linear(96, config.num_classes)
        
        if weights_path:
            self.load_weights(weights_path)

    def forward(self, x):
        # Conv1d输入格式与tensorflow不同 现在需要改成[B, C, T]
        # 判断一下dim是不是在中间
        if x.dim() == 3:
            sizes = x.shape[1:]
            min_idx = sizes.index(min(sizes)) + 1
            if min_idx != 1:
                # 交换中间和最后的维度
                x = x.permute(0, 2, 1)
        # x = x.permute(0, 2, 1) 
        x = F.relu(self.conv1(x))
        x = self.dropout1(x)
        
        x = F.relu(self.conv2(x))
        x = self.dropout2(x)
        
        x = F.relu(self.conv3(x))
        x = self.dropout3(x)
        
        x_pool = self.global_max_pool(x).squeeze(2)
        logits = self.classifier(x_pool)
        
        return x, x_pool, logits

    def load_weights(self, weights_path):
        pass

# 对比空间
class SimCLRHead(nn.Module):
    def __init__(self, configs):
        super(SimCLRHead, self).__init__()

        self.feature_dim = configs.feature_dim
        self.hidden_1 = configs.hidden_1
        self.hidden_2 = configs.hidden_2
        self.hidden_3 = configs.hidden_3
        
        
        self.projection_1 = nn.Linear(self.feature_dim, self.hidden_1)
        self.projection_2 = nn.Linear(self.hidden_1, self.hidden_2)
        self.projection_3 = nn.Linear(self.hidden_2, self.hidden_3)
        self.relu = nn.ReLU()
        
        self._name = f"_simclr"

    def forward(self, x_pool):
        x = self.projection_1(x_pool)
        x = self.relu(x)
        x = self.projection_2(x)
        x = self.relu(x)
        x = self.projection_3(x)
        
        return x


if __name__ == "__main__":
    # --------- 模拟 config 类 ---------
    class Config:
        def __init__(self):
            self.input_channel = 3       
            self.num_classes = 5          
            self.seq_len = 480           
            self.batch_size = 2
            self.feature_dim = 96  # CNN 进入对比空间的维度
            self.hidden_1 = 256
            self.hidden_2 = 128
            self.hidden_3 = 50

        @property
        def input_shape(self):
            return (self.seq_len, self.input_channel)
    config = Config()
    base_model = SimCLRBaseModel(config).to('cuda')
    simclr_model = SimCLRHead(config).to('cuda')

    

    x = torch.randn(config.batch_size, config.seq_len, config.input_channel)

    summary(model=base_model, input_size=(480,3), device='cuda')
    
    with torch.no_grad():
        conv_out, x_pool, logits = base_model(x)
        print(f"Conv Output Shape: {conv_out.shape}")
        simclr_out = simclr_model(x_pool)

    print(x.shape)
    print(x_pool.shape)
    print(logits.shape)
    print(simclr_out.shape)