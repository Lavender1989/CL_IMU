
config = {
    "exp_dir": "experiments/spineSamplerate_AMASS",
    "dataset":{
        "pretrain":{
            "SimCLR": 
                    r'SimCLR\data\AMASS2.pt',  # 虚拟预训练
                    # 'SimCLR\data\Mobiact_real.pt',  # 真实预训练
            "CVAE": 'data/data_dict.pt'
        },
        "finetune":{
            "real": 
                    'data/spineSamplerate_real.pt',
                    # 'data\DIP_real.pt',
            "virtual": 
                    'data/spineSamplerate_virtual.pt'
                    # 'data\DIP_virtual.pt'
        }
    },
    # pretrained 
    "pretrain_epochs": 200,
    "temperature": 0.1,
    "decay_steps": 1000,
    "pretrain_seed": 1,
    "window_size": 480, 
    "label_list_v": ['upper body', 'lower body', 'locomotion', 'freestyle', 'interaction'],

    # finetune
    # 可选值: 'b_nc' (默认), 'nc_b', 'nc_b_nc'
    "conv_layer_mode": "b_nc",
    "unfreeze_layers":[],
    "base_encoder": "CVAE",  # or "SimCLR", "CVAE", "Random"
    "train_type": "CPC",
    "num_steps_prediction": 8,
    "linear_dims": [128, 64],
    "intermediate_layer": 7,
    "virtual_finetune": False,
    "real_finetune_strategy": "full_finetune",  # or "random_init", "full_finetune" freeze_virtual_linear "partial_lr_virtual_linear"
    "input_shape": (480, 3),
    "pretrained_paths": {
        "SimCLR": 'experiments/test_run3/20250416-100833_simclr.hdf5',
        "CVAE": 'experiments/test_run4/20250426-162317_simclr.hdf5'
    },
    "add_conv_pretrain": {
        "CPC":None
    },
    "label_list": 
    ['ankle', 'highKnee', 'Kneekick', 'reverseLunge', 'sidetoside'],
    # ['ankle', 'highKnee', 'Kneekick'],
    # ['upper_body', 'lower_body', 'locomotion', 'freestyle', 'interaction'],

    # epochs:
    "virtual_epochs": 100,
    "epochs": 50,
    
    "base_lr": 0.01,
    "batch_size": 128,
    "use_cuda": True,
    "num": 100,
    "num_v": 100

}
