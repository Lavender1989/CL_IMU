"""
    把Mobiact数据集处理成SimCLR格式
"""
import torch

def r_data(real_data_dict, labels):
    data_dictt = {}
    data_dict = {label: [] for label in labels}

    for sub, sub_dic in real_data_dict.items():
        for act, act_dic in sub_dic.items():
            if act in labels:
                data_dict[act].append(act_dic)
    for label in labels:
        data_dict[label] = torch.cat(data_dict[label], dim=0)
    data_dictt['real'] = data_dict
    torch.save(data_dictt, 'SimCLR\data\Mobiact_real.pt')

# 不在乎划分窗口 进预训练再划分
data_path = r'SimCLR\data\Mobiact.pt'
data_dict = torch.load(data_path)
labels = ['CSI', 'CSO', 'JOG', 'JUM', 'SCH', 'STD', 'STN','STU', 'WAL']
r_data(data_dict, labels)