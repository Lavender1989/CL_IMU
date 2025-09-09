import torch
import torch.nn as nn
import torch.nn.functional as F

class FeatureFusionModel(nn.Module):
    def __init__(self, config, fusion_method='concat', transformer_dims=128, cross_attn_dims=128):
        super(FeatureFusionModel, self).__init__()
        self.config = config
        self.fusion_method = fusion_method
        
        # 特征投影层 - 将不同模型的特征映射到相同维度
        self.ts_tcc_proj = nn.Linear(config.ts_tcc_feature_dim, config.common_feature_dim)
        self.simclr_proj = nn.Linear(config.simclr_feature_dim, config.common_feature_dim)
        
        # 融合方式相关层
        if fusion_method == 'concat':
            # 拼接特征后的分类器
            self.classifier = nn.Linear(2 * config.common_feature_dim, config.num_classes)
        elif fusion_method == 'weighted':
            # 加权融合的权重参数
            self.weight = nn.Parameter(torch.tensor([0.5, 0.5]))
            self.classifier = nn.Linear(config.common_feature_dim, config.num_classes)
        elif fusion_method == 'transformer':
            # Transformer编码器
            encoder_layer = nn.TransformerEncoderLayer(d_model=config.common_feature_dim, nhead=4)
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
            self.classifier = nn.Linear(config.common_feature_dim, config.num_classes)
        elif fusion_method == 'cross_attn':
            # 交叉注意力
            self.cross_attn = nn.MultiheadAttention(embed_dim=cross_attn_dims, num_heads=4)
            self.classifier = nn.Linear(cross_attn_dims, config.num_classes)
            # 确保common_feature_dim等于cross_attn_dims
            assert config.common_feature_dim == cross_attn_dims, "For cross attention, common_feature_dim must equal cross_attn_dims"
        else:
            raise ValueError(f"Unsupported fusion method: {fusion_method}")
        
    def forward(self, ts_tcc_features, simclr_features):
        # 投影到相同维度
        ts_tcc_proj = self.ts_tcc_proj(ts_tcc_features) # torch.Size([50, 128])
        simclr_proj = self.simclr_proj(simclr_features) # torch.Size([50, 128])
        
        # 特征融合
        if self.fusion_method == 'concat':
            fused_features = torch.cat([ts_tcc_proj, simclr_proj], dim=1)
        elif self.fusion_method == 'weighted':
            weights = F.softmax(self.weight, dim=0)
            fused_features = weights[0] * ts_tcc_proj + weights[1] * simclr_proj
        elif self.fusion_method == 'transformer':
            # 堆叠特征并添加序列维度
            f_cat_seq = torch.stack([ts_tcc_proj, simclr_proj], dim=1)  # [B, 2, d_common]
            # Transformer期望的输入形状是 [seq_len, batch, features]
            f_cat_seq = f_cat_seq.permute(1, 0, 2)  # [2, B, d_common]
            # 使用Transformer编码
            transformer_output = self.transformer_encoder(f_cat_seq)
            # 取第一个位置的输出作为融合特征 (类似CLS token)
            fused_features = transformer_output[0, :, :]  # [B, d_common]
        elif self.fusion_method == 'cross_attn':
            # 以SimCLR特征作为query，TS-TCC特征作为key/value
            if self.config.attn_query_source == 'simclr':
                query = simclr_proj.unsqueeze(1)  # [B, 1, d]
                key = value = ts_tcc_proj.unsqueeze(1)  # [B, 1, d]
            else:
                # 以TS-TCC特征作为query，SimCLR特征作为key/value
                query = ts_tcc_proj.unsqueeze(1)  # [B, 1, d]
                key = value = simclr_proj.unsqueeze(1)  # [B, 1, d]
            
            # 交叉注意力
            attn_output, _ = self.cross_attn(query, key, value)
            fused_features = attn_output.squeeze(1)  # [B, d]
        
        # 分类
        logits = self.classifier(fused_features)
        return logits, fused_features


def ts_tcc_feature_extractor(model, x):
    # TS-TCC模型特征提取
    output = model(x)
    # 获取特征 (output[1]是形状为[B, 128, 62]的特征)
    feature = output[1]
    # 对时间维度进行全局平均池化，将[B, 128, 62]池化为[B, 128]
    global_avg_pool = feature.mean(dim=2)
    return None, global_avg_pool, None


def simclr_feature_extractor(model, x):
    # SimCLR模型特征提取 - 仅使用卷积层输出
    conv_output, conv_pool, _ = model(x)
    return None, conv_pool, None