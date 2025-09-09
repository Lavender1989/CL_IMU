# 将VAE生成的虚拟数据和原始虚拟数据配对
save_path = r'F:\IMU_test\ContrastiveLearningHAR-main\test_run4\data_dict.pt'
dir_path = r'D:\study\ACTOR-master\exps\cvae_transformer_rc_kl_AMASS_numlayers_4_numframes_60_numframes_60_kl_1e-05_gelu_bs_32_ldim_256\evaluation_0'
import os
import numpy as np
import torch
action_names = ['upper body', 'lower body', 'interaction', 'locomotion', 'freestyle']

# 通过action_names创建一个字典
gen_data = {action_name: [] for action_name in action_names}
gt_data = {action_name: [] for action_name in action_names}

for action_dir in os.listdir(dir_path):
    action_dir_path = os.path.join(dir_path, action_dir)  # upper body
    action_name = action_dir
    if os.path.isdir(action_dir_path):
        for subject_dir in os.listdir(action_dir_path):
            if subject_dir == 'gen':
                subject_dir_path = os.path.join(action_dir_path, subject_dir)
                # 将每个sample.csv文件拼接起来
                if os.path.isdir(subject_dir_path):
                    for seq_file in os.listdir(subject_dir_path):
                        seq_file_path = os.path.join(subject_dir_path, seq_file)
                        if os.path.isfile(seq_file_path) and seq_file.endswith('.csv'):
                            # 读取csv数据, header='x,y,z' 代表三列数据
                            data = np.loadtxt(seq_file_path, delimiter=',', skiprows=1)
                            gen_data[action_name].extend(data)
            if subject_dir == 'gt':
                subject_dir_path = os.path.join(action_dir_path, subject_dir)
                # 将每个sample.csv文件拼接起来
                if os.path.isdir(subject_dir_path):
                    for seq_file in os.listdir(subject_dir_path):
                        seq_file_path = os.path.join(subject_dir_path, seq_file)
                        if os.path.isfile(seq_file_path) and seq_file.endswith('.csv'):
                            # 读取csv数据, header='x,y,z' 代表三列数据
                            data = np.loadtxt(seq_file_path, delimiter=',', skiprows=1)
                            gt_data[action_name].extend(data)

# 将gen_data和gt_data按照名称和列拼接在一起，转化为tensor 保存在data_dcit种
data_dict = {}
for action_name in action_names:
    # 将gen_data和gt_data按照名称和列拼接在一起，转化为tensor
    gen_data_tensor = torch.tensor(gen_data[action_name], dtype=torch.float32)
    gt_data_tensor = torch.tensor(gt_data[action_name], dtype=torch.float32)
    # 将gen_data和gt_data拼接在一起
    data = torch.cat((gen_data_tensor, gt_data_tensor), dim=1)  # shape(n, 6)
    # 将data保存在data_dict种
    data_dict[action_name] = data

torch.save(data_dict, save_path)