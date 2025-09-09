import datetime
import numpy as np
import tensorflow as tf
from training.finetune import full_evaluation, linear_evaluation, save_single_result, save_average_result
from models.simclr_utilities import *

def batch_linear_evaluation(config, base_model, np_train_r, np_val_r, np_test_r,
                            np_train_v, np_val_v, np_test_v,
                           working_directory, test_modes, nums, repeat=5):
    
    label_str = "_".join(config['label_list'])
    run_time = datetime.datetime.now().strftime("%Y%m%d")
    for test_mode in test_modes:
        for model_name, pretrained_path in config['pretrained_paths'].items():
            for num in nums:
                all_results = []
                tf.keras.backend.clear_session()
                for seed in range(repeat):
                    tf.random.set_seed(seed)
                    np.random.seed(seed)
                    run_dir = working_directory / f"{model_name}_{test_mode}_{run_time}_{label_str}"
                    run_dir.mkdir(parents=True, exist_ok=True)

                    if test_mode == 'R':
                        model_RfineTune, *_ = linear_evaluation(
                            config, base_model,
                            np_train=np_train_v, np_val=np_val_v, np_test=np_test_v,
                            working_directory=run_dir / f"num_{num}", start_time_str=run_time,
                            tag=f"num_{num}_seed_{seed}_linear_eval_virtual")
                    elif test_mode == 'VR': # 暂时不能用
                        model_VfineTune, *_ = linear_evaluation(
                        config, base_model,
                        np_train=np_train_v, np_val=np_val_v, np_test=np_test_v,
                        working_directory=run_dir / f"num_{num}", start_time_str=run_time,
                        tag=f"num_{num}_seed_{seed}_linear_eval_virtual", reuse_existing_model=False)

                        model_RfineTune, _, history = linear_evaluation(
                            config, model_VfineTune,
                            np_train=np_train_r, np_val=np_val_r, np_test=np_test_r,
                            working_directory=run_dir / f"num_{num}", start_time_str=run_time,
                            tag=f"num_{num}_seed_{seed}_linear_eval_real_initVirtual", reuse_existing_model=True)


                    # 评估结果
                    final_result = evaluate_model_simple(model_RfineTune.predict(np_test_r[0]), np_test_r[1], return_dict=True)
                    all_results.append(final_result)
                    save_single_result(run_dir / f"num_{num}", num, seed, final_result, history.history)
                
                # 统计平均
                run_name = f"{model_name}_{test_mode}_num{num}"
                save_average_result(all_results, run_dir / "average", run_name, repeat)
