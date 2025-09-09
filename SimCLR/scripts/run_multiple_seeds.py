import configs.VRconfig as VRconfig
from training.cpc_trainer_tensorflow import train_cpc

if __name__ == "__main__":
    config = VRconfig.config
    # 运行20次不同seed的CPC预训练 (seed从42到61)
    for seed in range(42, 62):
        print(f"Starting CPC training with seed: {seed}")
        train_cpc(config, seed=seed)
        print(f"Completed CPC training with seed: {seed}\n")