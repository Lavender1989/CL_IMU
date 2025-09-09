import numpy as np
import os
import pandas as pd

def is_valid_data(joint_data):
    if np.isnan(joint_data).any():
        return False
    if joint_data.size == 0 or joint_data.shape[0] < 10:
        return False
    return True

def process_dip_npz(root_dir, save_dir):
    os.makedirs(save_dir,exist_ok=True)
    for subject in sorted(os.listdir(root_dir)):
        subject_path = os.path.join(root_dir, subject)
        if not os.path.isdir(subject_path) or not subject.startswith('s_'):
            continue
        for file_name in sorted(os.listdir(subject_path)):
            if not file_name.endswith('.npz'):
                continue
            file_stem = file_name.split('.')[0]
            action_prefix = file_stem.split('_')[0]
            action_prefix = file_stem.split('_')[0]  # '01'
            action_idx = int(action_prefix) - 1
            action_name = actions[action_idx]
            npz_path = os.path.join(subject_path, file_name)
            data = np.load(npz_path)
            acc = data['acceleration']  # shape(T,6,3)
            # 每个传感器
            for sensor_idx, sensor_name in enumerate(sensor_names):
                joint_data = acc[:, sensor_idx, :]
                df = pd.DataFrame(joint_data, columns=['acc_x', 'acc_y', 'acc_z'])
                filename = f"{subject}-{sensor_name}-{action_name}-{file_stem}.csv"
                save_path = os.path.join(save_dir, filename)
                df.to_csv(save_path, index=False)

def preocess_dip_pkl(root_dir, save_dir):
    import pickle as pkl
    os.makedirs(save_dir,exist_ok=True)
    for subject in sorted(os.listdir(root_dir)):
        subject_path = os.path.join(root_dir, subject)
        if not os.path.isdir(subject_path) or not subject.startswith('s_'):
            continue
        for file_name in sorted(os.listdir(subject_path)):
            if not file_name.endswith('.pkl'):
                continue
            file_stem = file_name.split('.')[0]
            action_prefix = file_stem.split('_')[0]
            action_prefix = file_stem.split('_')[0]  # '01'
            action_idx = int(action_prefix) - 1
            action_name = actions[action_idx]

            pkl_path = os.path.join(subject_path, file_name)
            with open(pkl_path, 'rb') as f:
                data = pkl.load(f, encoding='latin1')
                acc = data['imu_acc']  # shape(T,17,3)
            acc = acc[::2] # 下采样
            # 每个传感器
            for sensor_idx, sensor_name in enumerate(sensor_names_real):
                joint_data = acc[:, sensor_idx, :]
                mask = ~np.isnan(joint_data).any(axis=1) & ~np.all(joint_data == 0, axis=1)
                cleaned_data = joint_data[mask]
                df = pd.DataFrame(cleaned_data, columns=['acc_x', 'acc_y', 'acc_z'])
                filename = f"{subject}-{sensor_name}-{action_name}-{file_stem}.csv"
                save_path = os.path.join(save_dir, filename)
                df.to_csv(save_path, index=False)


actions = [
    'upper_body',
    'lower_body',
    'locomotion',
    'freestyle',
    'interaction'
]
# 虚拟传感器
sensor_names = [
    'left_lower_wrist',   # 0
    'right_lower_wrist',  # 1
    'left_lower_leg',     # 2
    'right_lower_leg',    # 3
    'head',               # 4
    'back'                # 5
]
#真实传感器
sensor_names_real = ['head', 'spine2', 'belly', 'lchest', 'rchest', 
                    'lshoulder', 'rshoulder', 'lelbow', 'relbow',
                    'lhip', 'rhip', 'lknee', 'rknee', 'lwrist',
                    'rwrist', 'lankle', 'rankle']

if __name__ == '__main__':
    # DIP 虚拟数据
    root_dir = r'D:\DIP_IMU_Output'
    output_dir = r'D:\DIP_IMU_Virtual_CSVs'
    process_dip_npz(root_dir, output_dir)

    # DIP 真实数据
    # root_dir = r'F:\research\DIP\DIPIMUandOthers\DIP_IMU_and_Others\DIP_IMU\DIP_IMU'
    # output_dir = r'D:\DIP_IMU_Real_CSVs'
    # preocess_dip_pkl(root_dir, output_dir)


