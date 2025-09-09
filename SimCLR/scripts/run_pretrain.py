import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import importlib
from training.pipeline import pretrain_pipeline

if __name__ == "__main__":
    # config_module = importlib.import_module("configs.VRconfig")
    config_module = importlib.import_module("configs.Mobiactconfig")
    config = config_module.config
    test_mode = 'SimCLR'
    data_type = 'real'
    # data_type = 'virtual'
    simclr_model_save_path = pretrain_pipeline(config, data_type, modes=test_mode)
    
    print(f"{test_mode}: Pre-Training is finished!")
    
