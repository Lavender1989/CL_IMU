# 控制main
import os
import subprocess

seeds = [0, 1, 2, 3, 4]

# 预训练
def pretrain_all():
    for seed in seeds:
        subprocess.run([
            "python", "main.py",  
            "--training_mode", "self_supervised",  # self_supervised
            "--seed", str(seed),
            "--experiment_description", "VR",
            "--run_description", "AMASSGR-Spine_real",
            "--sub_data_dir", "window480/AMASS2",
        ])

# 微调
def finetune_all():
    base_dir = r"F:\IMU_test\TS-TCC\data\VirtualReal\ankle_highKnee_Kneekick"
    split_dirs = sorted([d for d in os.listdir(base_dir) if d.startswith("Real-")])

    for seed in seeds:
        for sub_data in split_dirs:
            subprocess.run([
                "python", "main.py",
                "--training_mode", "fine_tune",
                "--seed", str(seed),
                "--experiment_description", "VR",
                "--run_description", "AMASSGR-Spine_real",
                "--sub_data_dir", os.path.join(base_dir, sub_data),
            ])

if __name__ == "__main__":
    pretrain_all()
    finetune_all()
    print("All tasks completed.")