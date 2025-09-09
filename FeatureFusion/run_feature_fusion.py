import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from datetime import datetime
import argparse
from torch.utils.data import DataLoader

# 添加项目根目录到Python路径
# sys.path.append(os.path.abspath('/Volumes/ZX2 512G/CL_IMU'))
sys.path.append(os.path.abspath('F:\CL_IMU'))

# 导入项目中的模块
import importlib


simclr_configs = importlib.import_module('TS-TCC.config_files.simclr_configs')
VirtualReal_Configs = importlib.import_module('TS-TCC.config_files.VirtualReal_Configs')
featureFusion_Configs = importlib.import_module('TS-TCC.config_files.featureFusion_Configs')
data_generator = importlib.import_module('TS-TCC.dataloader.dataloader').data_generator
# 从正确的文件中导入TS_TCC_Model
TS_TCC_Model = importlib.import_module('TS-TCC.models.ts_tcc_model').TS_TCC_Model
SimCLRBaseModel = importlib.import_module('TS-TCC.models.simclr_model').SimCLRBaseModel
# 使用正确的函数名称fix_randomness
set_seed = importlib.import_module('TS-TCC.utils').fix_randomness

# 导入融合模块
from feature_fusion_module import FeatureFusionModel, ts_tcc_feature_extractor, simclr_feature_extractor

# 设置中文显示
import matplotlib.pyplot as plt
from matplotlib import font_manager
# 尝试使用系统中可用的中文字体
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei", "KaiTi", "FangSong", "STSong"]
plt.rcParams['axes.unicode_minus'] = False

# 添加评估指标所需的库
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, cohen_kappa_score
import seaborn as sns

# 测试所有可用字体
def test_chinese_font():
    # 列出所有系统字体
    fonts = [f.name for f in font_manager.fontManager.ttflist]
    print("系统所有可用字体：", fonts)
    # 常见中文字体列表
    target_fonts = ['SimHei', 'Microsoft YaHei', 'KaiTi', 'FangSong',
                    'STSong', 'NSimSun', 'SimSun', 'SimKai']

    # 选择系统里存在的第一个
    available = None
    for f in target_fonts:
        if f in fonts:
            available = f
            break

    if available is None:
        print("未找到常见中文字体，请手动指定路径")
        return

    print("使用字体:", available)

    # 配置 matplotlib
    plt.rcParams['font.sans-serif'] = [available]
    plt.rcParams['axes.unicode_minus'] = False

    # 测试绘图
    plt.title("中文字体测试", fontsize=16)
    plt.plot([1, 2, 3], [1, 4, 9], label="测试曲线")
    plt.legend()
    plt.show()

def load_pretrained_models(config):
    # 加载TS-TCC模型
    ts_tcc_config = VirtualReal_Configs.Config()
    ts_tcc_config.input_channel = config.input_channel
    ts_tcc_config.num_classes = config.num_classes
    ts_tcc_config.seq_len = config.seq_len
    
    ts_tcc_model = TS_TCC_Model(ts_tcc_config)
    if os.path.exists(config.ts_tcc_weights_path):
        ts_tcc_model.load_state_dict(torch.load(config.ts_tcc_weights_path, map_location=config.device)['model_state_dict'])
        print(f"加载TS-TCC预训练权重: {config.ts_tcc_weights_path}")
    else:
        print(f"警告: 未找到TS-TCC权重文件: {config.ts_tcc_weights_path}")
    
    # 加载SimCLR模型（仅卷积层）
    simclr_config = simclr_configs.SimCLR_Configs()
    simclr_config.input_channel = config.input_channel
    simclr_config.num_classes = config.num_classes
    
    simclr_model = SimCLRBaseModel(simclr_config)
    if os.path.exists(config.simclr_weights_path):
        # 加载权重文件
        checkpoint = torch.load(config.simclr_weights_path, map_location=config.device)
        state_dict = checkpoint['model_state_dict']
        
        # 只保留卷积层的权重，移除分类器相关权重
        conv_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('classifier')}
        
        # 加载卷积层权重
        simclr_model.load_state_dict(conv_state_dict, strict=False)
        print(f"加载SimCLR预训练权重 (仅卷积层): {config.simclr_weights_path}")
    else:
        print(f"警告: 未找到SimCLR权重文件: {config.simclr_weights_path}")
    
    # 设置为评估模式
    ts_tcc_model.eval()
    simclr_model.eval()
    
    return ts_tcc_model, simclr_model


def extract_features(model, dataloader, feature_extractor, device):
    features = []
    labels = []
    
    with torch.no_grad():
        for data in dataloader:
            x, y = data
            x = x.to(device)
            
            # 提取特征
            _, feature, _ = feature_extractor(model, x)
            
            features.append(feature.cpu().numpy())
            labels.append(y.numpy())
    
    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)
    
    return features, labels


def train_fusion_model(config, fusion_model, train_loader, test_loader, ts_tcc_model, simclr_model):
    if hasattr(config, 'training_mode') and config.training_mode == 'train_linear':
        # 冻结TS-TCC模型权重
        for param in ts_tcc_model.parameters():
            param.requires_grad = False
        # 冻结SimCLR模型权重
        for param in simclr_model.parameters():
            param.requires_grad = False
        print("已冻结预训练模型的权重（train_linear模式）")
    else:
        print("未冻结预训练模型的权重（fine_tune模式）")
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(fusion_model.parameters(), lr=config.learning_rate)
    
    # 记录最佳准确率
    best_acc = 0.0
    best_metrics = {}  # 初始化为空字典而不是None

    # 训练循环
    for epoch in range(config.epochs):
        fusion_model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, labels, aug1, aug2) in enumerate(train_loader):
            data, labels = data.to(config.device), labels.to(config.device)
            
            # 提取特征
            with torch.no_grad():
                _, ts_tcc_feat, _ = ts_tcc_feature_extractor(ts_tcc_model, data) # 池化后变为 [B, 128]
                _, simclr_feat, _ = simclr_feature_extractor(simclr_model, data) # [B, 96]
            
            # 前向传播
            optimizer.zero_grad()
            logits, _ = fusion_model(ts_tcc_feat, simclr_feat)
            loss = criterion(logits, labels)
            
            # 反向传播和优化
            loss.backward()
            optimizer.step()
            
            # 统计
            train_loss += loss.item()
            _, predicted = logits.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            # 打印批次信息
            if (batch_idx + 1) % config.log_interval == 0:
                print(f'Epoch: {epoch+1}/{config.epochs}, Batch: {batch_idx+1}/{len(train_loader)}, '\
                      f'Train Loss: {train_loss/(batch_idx+1):.4f}, Train Acc: {100*train_correct/train_total:.2f}%')
        
        # 测试
        fusion_model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch_idx, (data, labels, aug1, aug2) in enumerate(test_loader):
                data, labels = data.to(config.device), labels.to(config.device)
                
                # 提取特征
                _, ts_tcc_feat, _ = ts_tcc_feature_extractor(ts_tcc_model, data)
                _, simclr_feat, _ = simclr_feature_extractor(simclr_model, data)
                
                # 前向传播
                logits, _ = fusion_model(ts_tcc_feat, simclr_feat)
                loss = criterion(logits, labels)
                
                # 统计
                test_loss += loss.item()
                _, predicted = logits.max(1)
                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()
                
                # 收集预测和标签
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # 计算评估指标
        test_metrics = evaluate_model(
            np.array(all_predictions), 
            np.array(all_labels), 
            config.save_dir, 
            config.fusion_method, 
            epoch+1
        )
        
        test_acc = test_metrics['accuracy']
        if test_acc > best_acc:
            best_acc = test_acc
            # 重新计算评估指标并保存混淆矩阵
            best_metrics = evaluate_model(
                np.array(all_predictions), 
                np.array(all_labels), 
                config.save_dir, 
                config.fusion_method, 
                epoch+1, 
                save_cm=True  # 保存最佳模型的混淆矩阵
            )

        print(f'Epoch: {epoch+1}/{config.epochs}, Test Loss: {test_loss/len(test_loader):.4f}, '
              f'Test Acc: {test_acc:.2f}%, Precision: {test_metrics["Precision"]:.4f}, '
              f'Recall: {test_metrics["Recall"]:.4f}, F1 Macro: {test_metrics["F1 Macro"]:.4f}, '
              f'F1 Micro: {test_metrics["F1 Micro"]:.4f}, F1 Weighted: {test_metrics["F1 Weighted"]:.4f}, '
              f'Kappa: {test_metrics["Kappa"]:.4f}')
        
    print(f'最佳测试准确率: {best_acc:.2f}%')
    print(f'最佳模型指标: 精确率: {best_metrics["Precision"]:.4f}, 召回率: {best_metrics["Recall"]:.4f}, '\
            f'F1 Macro: {best_metrics["F1 Macro"]:.4f}, F1 Micro: {best_metrics["F1 Micro"]:.4f}, '\
            f'F1 Weighted: {best_metrics["F1 Weighted"]:.4f}, Kappa: {best_metrics["Kappa"]:.4f}')
    return best_acc, best_metrics


def parse_args():
    parser = argparse.ArgumentParser(description='特征融合脚本')
    
    # 数据配置
    parser.add_argument('--data_path', type=str, default=r'TS-TCC\data\VirtualReal\20250828\num100', help='数据集路径')
    # parser.add_argument('--data_path', type=str, default='TS-TCC/data/VirtualReal/spineSamplerate_real', help='数据集路径')
    parser.add_argument('--input_channel', type=int, default=3, help='输入通道数')
    parser.add_argument('--num_classes', type=int, default=5, help='类别数')
    parser.add_argument('--seq_len', type=int, default=480, help='序列长度')
    parser.add_argument('--batch_size', type=int, default=64, help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载线程数')
    
    # 模型配置
    parser.add_argument('--ts_tcc_weights_path', type=str, default='TS-TCC/experiments_logs/VR/Spine_VR/self_supervised_seed_3/saved_models/ckp_last.pt', help='TS-TCC模型权重路径')
    parser.add_argument('--simclr_weights_path', type=str, default='experiments_logs/simclr_pretrain/AMASS2/self_supervised_seed_5/saved_models/converted_simclr_cvae_conv_layers.pt', help='SimCLR模型权重路径')
    parser.add_argument('--ts_tcc_feature_dim', type=int, default=128, help='TS-TCC特征维度 (池化后)')
    parser.add_argument('--simclr_feature_dim', type=int, default=96, help='SimCLR特征维度')
    parser.add_argument('--common_feature_dim', type=int, default=128, help='投影后的公共特征维度 (统一为128维)')
    
    # 融合配置
    parser.add_argument('--fusion_method', type=str, default='concat', choices=['concat', 'weighted', 'transformer', 'cross_attn'], help='特征融合方式')
    parser.add_argument('--transformer_dims', type=int, default=128, help='Transformer特征维度')
    parser.add_argument('--cross_attn_dims', type=int, default=128, help='交叉注意力特征维度')
    parser.add_argument('--attn_query_source', type=str, default='simclr', choices=['simclr', 'ts_tcc'], help='交叉注意力查询源')
    
    # 训练配置
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='学习率')
    parser.add_argument('--log_interval', type=int, default=10, help='打印间隔')
    parser.add_argument('--save_dir', type=str, default='./experiments_logs/fusion', help='模型保存目录')
    parser.add_argument('--training_mode', type=str, default='fine_tune', choices=['fine_tune', 'train_linear'], help='训练模式：fine_tune不冻结权重，train_linear冻结预训练权重')
    # 其他配置
    parser.add_argument('--device', type=str, default='cpu' if torch.cuda.is_available() else 'cpu', help='设备')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    
    return parser.parse_args()


def main():
    # 解析参数
    args = parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 打印配置信息
    print("=== 配置信息 ===")
    for k, v in vars(args).items():
        print(f'{k}: {v}')
    print("=============")
    
    # 加载预训练模型
    ts_tcc_model, simclr_model = load_pretrained_models(args)
    ts_tcc_model = ts_tcc_model.to(args.device)
    simclr_model = simclr_model.to(args.device)
    
    # 创建数据加载器
    data_path = args.data_path
    # 创建featureFusion_Configs配置类实例
    configs = featureFusion_Configs.FeatureFusion_Configs()
    # 更新配置参数
    configs.batch_size = args.batch_size
    configs.num_workers = args.num_workers
    training_mode = args.training_mode 
    train_dl, valid_dl, test_dl = data_generator(data_path, configs, training_mode)
    
    # 创建特征融合模型
    fusion_model = FeatureFusionModel(args, fusion_method=args.fusion_method)
    fusion_model = fusion_model.to(args.device)
    
    # 训练融合模型
    print("开始训练特征融合模型...")
    best_acc, best_metrics = train_fusion_model(args, fusion_model, train_dl, test_dl, ts_tcc_model, simclr_model)
    
    # 保存混淆矩阵图像
    cm = best_metrics['Confusion Matrix']
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title(f'混淆矩阵 - {args.fusion_method}')
    
    # 确保目录存在
    cm_dir = os.path.join(args.save_dir, 'confusion_matrices')
    os.makedirs(cm_dir, exist_ok=True)
    
    # 保存图像
    cm_path = os.path.join(cm_dir, f'cm_{args.fusion_method}_best.png')
    plt.savefig(cm_path)
    plt.close()
    print(f'最佳模型混淆矩阵已保存至: {cm_path}')
    
    # 记录结果
    result_path = os.path.join(args.save_dir, 'results.txt')
    # 保存混淆矩阵和实验结果
    with open(result_path, 'a') as f:
        f.write(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - Fusion Method: {args.fusion_method}, Training Mode: {args.training_mode}, '\
                f'Best Acc: {best_acc:.2f}%, Precision: {best_metrics["Precision"]:.4f}, '\
                f'Recall: {best_metrics["Recall"]:.4f}, F1 Macro: {best_metrics["F1 Macro"]:.4f}, '\
                f'F1 Micro: {best_metrics["F1 Micro"]:.4f}, F1 Weighted: {best_metrics["F1 Weighted"]:.4f}, '\
                f'Kappa: {best_metrics["Kappa"]:.4f}\n')
    
    print("特征融合实验完成!")


def evaluate_model(predictions, labels, save_dir, fusion_method, epoch=None, save_cm=True):
    """计算评估指标并保存混淆矩阵
    
    Args:
        predictions: 模型预测结果
        labels: 真实标签
        save_dir: 保存结果的目录
        fusion_method: 融合方法
        epoch: 当前轮次，用于文件名
    
    Returns:
        字典形式的评估指标
    """
    # 计算准确率
    acc = 100 * np.sum(predictions == labels) / len(labels)
    
    # 计算精确率、召回率、F1分数，添加zero_division参数避免警告
    precision = precision_score(labels, predictions, average='macro', zero_division=0)
    recall = recall_score(labels, predictions, average='macro', zero_division=0)
    f1_macro = f1_score(labels, predictions, average='macro')
    f1_micro = f1_score(labels, predictions, average='micro')
    f1_weighted = f1_score(labels, predictions, average='weighted')
    
    # 计算Kappa系数
    kappa = cohen_kappa_score(labels, predictions)
    
    # 计算混淆矩阵
    cm = confusion_matrix(labels, predictions)
    
    # 移除保存混淆矩阵图像的代码
    
    # 返回所有指标，包括准确率和混淆矩阵
    metrics = {
        'accuracy': acc,
        'Confusion Matrix': cm,
        'F1 Macro': f1_macro,
        'F1 Micro': f1_micro,
        'F1 Weighted': f1_weighted,
        'Precision': precision,
        'Recall': recall,
        'Kappa': kappa
    }
    
    return metrics

if __name__ == '__main__':
    main()
    # test_chinese_font()