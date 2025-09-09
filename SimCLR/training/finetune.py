import os
# import tensorflow as tf
import numpy as np
from models.simclr_utilities import *
from models.simclr_models import *


# =========== 基础训练函数 ============

def train_model(model, train_data, val_data, save_path, batch_size=64, epochs=50):
    # 模型使用相同学习率
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=save_path, monitor='val_loss', save_best_only=True,
        mode='min', save_weights_only=False, verbose=0)
    history = model.fit(
        x=train_data[0], y=train_data[1],
        validation_data=val_data,
        batch_size=batch_size, shuffle=True, epochs=epochs,
        callbacks=[checkpoint])
    best_model = tf.keras.models.load_model(save_path)
    return best_model, history

def train_model_variable(model, train_data, val_data, save_path, base_lr=0.01, batch_size=64, epochs=50):
    # 当模型需要使用不同的学习率时，使用此函数
    train_X, train_Y = train_data[0], train_data[1]
    val_X, val_Y = val_data[0], val_data[1]

    train_dataset = tf.data.Dataset.from_tensor_slices((train_X, train_Y)).batch(batch_size)
    val_dataset = tf.data.Dataset.from_tensor_slices((val_X, val_Y)).batch(batch_size)
    optimizer = tf.keras.optimizers.Adam(learning_rate=base_lr)
    loss_fn = tf.keras.losses.CategoricalCrossentropy()

    history = {
        'loss': [],'val_loss': [],'categorical_accuracy': [],'val_categorical_accuracy': [],'auc': [],
        'val_auc': [],'precision': [],'val_precision': [],'recall': [],'val_recall': [],
    }
    best_val_loss = float('inf')
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        # --- Train ---
        epoch_loss = []
        val_loss = []
        train_metrics = {k: m() for k, m in metric_map().items()}
        val_metrics = {k: m() for k, m in metric_map().items()}
        for step, (x_batch, y_batch) in enumerate(train_dataset):
            with tf.GradientTape() as tape:
                preds = model(x_batch, training=True)
                loss = loss_fn(y_batch, preds)

            grads = tape.gradient(loss, model.trainable_variables)
            # lr_mult
            for i, var in enumerate(model.trainable_variables):
                lr_mult = getattr(var, 'lr_mult', 1.0)
                if grads[i] is not None:
                    grads[i] = grads[i] * lr_mult if grads[i] is not None else None
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            epoch_loss.append(loss.numpy())
            for name, metric in train_metrics.items():
                metric.update_state(y_batch, preds)
        # --- Validation ---
        for x_batch, y_batch in val_dataset:
            preds = model(x_batch, training=False)
            loss = loss_fn(y_batch, preds)
            val_loss.append(loss.numpy())
            for name, metric in val_metrics.items():
                metric.update_state(y_batch, preds)
        mean_train_loss, mean_val_loss = np.mean(epoch_loss), np.mean(val_loss)
        print(f"loss: {mean_train_loss:.4f} - val_loss: {mean_val_loss:.4f}")
        for name in train_metrics:
            print(f" - {name}: {train_metrics[name].result().numpy():.4f} "
                  f"- val_{name}: {val_metrics[name].result().numpy():.4f}")
        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            model.save(save_path)
            print(f"Best model saved at {save_path}")    
        update_history(history, train_metrics, val_metrics, mean_train_loss, mean_val_loss)

    model.load_weights(save_path)
    return model, history

def update_history(history, train_metrics, val_metrics, train_loss, val_loss):
    history['loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    for name in train_metrics:
        history[name].append(train_metrics[name].result().numpy())
        history[f"val_{name}"].append(val_metrics[name].result().numpy())

def metric_map():
    return {
        'categorical_accuracy': tf.keras.metrics.CategoricalAccuracy,
        'auc': tf.keras.metrics.AUC,
        'precision': tf.keras.metrics.Precision,
        'recall': tf.keras.metrics.Recall
    }

# =========== linear evalution ============
def linear_evaluation(config, base_model, np_train, np_val, np_test, working_directory, start_time_str,
                      tag="linear_eval"):
    # base_model 已经加载权重
    model = create_linear_model_from_base_model(
        base_model, len(config['label_list']), config['intermediate_layer'])

    save_path = os.path.join(working_directory, f"{config['base_encoder']}_num_{config['num']}_{start_time_str}_simclr_{tag}.hdf5")
    model, history = train_model(model, np_train, np_val, save_path, config['batch_size'], config['epochs'])

    result = evaluate_model_simple(model.predict(np_test[0]), np_test[1], return_dict=True)
    return model, result, history, save_path

# =========== full evaluation: 多种策略 ============

def full_evaluation(config, base_model, save_dir, 
                    np_train_r, np_val_r, np_test_r,
                    np_train_v=None, np_val_v=None, np_test_v=None, seed=None, tag='full_eval'):
    if seed is not None:
        tf.random.set_seed(seed)
    model = create_full_classification_model_from_base_model(
        base_model,
        output_shape=len(config['label_list']),
        intermediate_layer=config['intermediate_layer'],
        model_name="TPN_finetune",
        last_freeze_layer=config['intermediate_layer']
    )
    if config['virtual_finetune'] ==  True:
        # virtual data fine tune full classification
        virtual_path = os.path.join(save_dir, f"virtual_linear_{tag}.hdf5")
        model, _ = train_model(
            model, np_train_v, np_val_v, virtual_path,
            batch_size=config['batch_size'],
            epochs=config['virtual_epochs'])
        # a. frozen - R
        if config['real_finetune_strategy'] == 'freeze_virtual_linear':
            for layer in model.layers[:-2]:
                layer.trainable = False
        # b. low lr - R        
        elif config['real_finetune_strategy'] == 'partial_lr_virtual_linear':
            for layer in model.layers[config['intermediate_layer']+1:]:
                layer.trainable = True
                for var in layer.trainable_variables:
                    if "dense" in var.name:
                        setattr(var, 'lr_mult', 0.01)
        else: raise ValueError(f"Unsupported strategy: {config['real_finetune_strategy']}")
    elif config['virtual_finetune'] == False:
        if config['real_finetune_strategy'] == 'random_init':
            for layer in model.layers[:-1]:
                layer.trainable = False
        elif config['real_finetune_strategy'] == 'full_finetune':
            for layer in model.layers[config['intermediate_layer']+1:]:
                layer.trainable = True
        else: raise ValueError(f"Unsupported strategy: {config['real_finetune_strategy']}")
    model_path_r = os.path.join(save_dir, f'real_finetune_{tag}.hdf5')
    model, history = train_model_variable(
        model, np_train_r, np_val_r, model_path_r,
        base_lr=config['base_lr'],
        batch_size=config['batch_size'],
        epochs=config['epochs'])
    result = evaluate_model_simple(model.predict(np_test_r[0]), np_test_r[1], return_dict=True)
    return model, result, history
 


def virtual_combine_real_evaluation(config, np_train_v, np_val_v, np_train_r, np_val_r, np_test_r, working_directory, start_time_str, tag="vr_pretrain_eval"):
    os.makedirs(working_directory, exist_ok=True)
    input_shape = config['input_shape']
    new_base_model = create_base_model(input_shape=input_shape, pool=True, weights_path=None)
    virtual_model = create_linear_model_from_base_model(
        new_base_model, len(config['label_list']), config['intermediate_layer'])

    # 使用80%真实+100%虚拟数据来训练
    X_train_combined = np.concatenate([np_train_v[0], np_train_r[0]], axis=0)
    y_train_combined = np.concatenate([np_train_v[1], np_train_r[1]], axis=0)
    np_train_mix = (X_train_combined, y_train_combined)
    X_val_combined = np.concatenate([np_val_v[0], np_val_r[0]], axis=0)
    y_val_combined = np.concatenate([np_val_v[1], np_val_r[1]], axis=0)
    np_val_mix = (X_val_combined, y_val_combined)

    # v+ r train
    vr_save_path = os.path.join(working_directory, f"vr_pretrain_{config['base_encoder']}_{start_time_str}_simclr_{tag}.hdf5")
    vr_model, virtual_history = train_model(
        virtual_model, np_train_mix, np_val_mix,
        vr_save_path, config['batch_size'], config['virtual_epochs'])
    result1 = evaluate_model_simple(
        vr_model.predict(np_test_r[0]), np_test_r[1],return_dict=True)
    real_save_path = os.path.join(working_directory, f"r_pretrain_{config['base_encoder']}_{start_time_str}_simclr_r_eval.hdf5")
    real_model, real_history = train_model(
        vr_model, np_train_r, np_val_r,
        real_save_path, config['batch_size'], config['virtual_epochs'])
    result2 = evaluate_model_simple(
        real_model.predict(np_test_r[0]), np_test_r[1],return_dict=True)
    return result1, result2

    

def virtual_pretrain_evaluation(config, np_train_v, np_val_v, np_train_r, np_val_r, np_test_r, working_directory, start_time_str, tag="virtual_pretrain_eval"):
    # 不加载预训练权重，使用虚拟数据预训练
    # 创建新的基础模型（不加载权重）
    os.makedirs(working_directory, exist_ok=True)
    input_shape = config['input_shape']
    new_base_model = create_base_model(input_shape=input_shape, pool=True, weights_path=None)
    
    # 使用虚拟数据训练线性模型
    virtual_model = create_linear_model_from_base_model(
        new_base_model, len(config['label_list']), config['intermediate_layer'])
    
    # 虚拟数据训练保存路径
    virtual_save_path = os.path.join(working_directory, f"virtual_pretrain_{config['base_encoder']}_num_{config['num']}_{start_time_str}_simclr_{tag}.hdf5")
    virtual_model, virtual_history = train_model(
        virtual_model, (np_train_v[0], np_train_v[1]), (np_val_v[0], np_val_v[1]),
        virtual_save_path, config['batch_size'], config['virtual_epochs'])
    
    # 情况1: 不微调直接在真实数据上识别
    no_finetune_result = evaluate_model_simple(
        virtual_model.predict(np_test_r[0]), np_test_r[1], return_dict=True)
    
    # 情况2: 使用真实数据微调
    # 创建微调模型（复用虚拟预训练权重）
    finetune_model = create_linear_model_from_base_model(
        new_base_model, len(config['label_list']), config['intermediate_layer'])
    finetune_model.set_weights(virtual_model.get_weights())
    
    # 微调保存路径
    finetune_save_path = os.path.join(working_directory, f"finetune_after_virtual_{config['base_encoder']}_num_{config['num']}_{start_time_str}_simclr_{tag}.hdf5")
    finetune_model, finetune_history = train_model(
        finetune_model, (np_train_r[0], np_train_r[1]), (np_val_r[0], np_val_r[1]),
        finetune_save_path, config['batch_size'], config['epochs'])
    
    finetune_result = evaluate_model_simple(
        finetune_model.predict(np_test_r[0]), np_test_r[1], return_dict=True)
    
    return {
        'virtual_model': virtual_model,
        'virtual_history': virtual_history,
        'no_finetune_result': no_finetune_result,
        'finetune_model': finetune_model,
        'finetune_history': finetune_history,
        'finetune_result': finetune_result,
        'virtual_save_path': virtual_save_path,
        'finetune_save_path': finetune_save_path
    }

def cpc_linear_evaluation(config, np_train, np_val, np_test, start_time_str, type, mode, tag="cpc_linear_eval"):

    # 原来的三层卷积 已导入权重
    base_model = create_base_model(input_shape=config['input_shape'],
                                pool=False,
                                weights_path=config['pretrained_paths'][config['base_encoder']])
    # 新增的卷积层 导入CPC训练后的权重(单层)
    cpc_encoder = add_new_conv_layer(base_model, filters=64, kernel_size=3, mode=mode)
    new_conv_layer_weights_path = config['add_conv_pretrain']['CPC']
    # 打印模型层结构及权重形状
    # print("Model layers and weight shapes:")
    # for layer in cpc_encoder.layers:
    #     weights = layer.get_weights()
    #     if weights:
    #         print(f"Layer: {layer.name}, Weights shapes: {[w.shape for w in weights]}")

    # # 打印权重文件内容
    # import h5py
    # with h5py.File(new_conv_layer_weights_path, 'r') as f:
    #     print("\nWeights file contents:")
    #     def print_hdf5(name, obj):
    #         if isinstance(obj, h5py.Dataset):
    #             print(f"Dataset: {name}, Shape: {obj.shape}")
    #     f.visititems(print_hdf5)

    cpc_encoder.load_weights(new_conv_layer_weights_path)

    # print("\nComparing weights between base_model and cpc_encoder...")
    # base_layers = {layer.name: layer for layer in base_model.layers}
    # for layer in cpc_encoder.layers:
    #     if layer.name in base_layers:
    #         base_weights = base_layers[layer.name].get_weights()
    #         cpc_weights = layer.get_weights()
    #         # 检查权重数量是否一致
    #         if len(base_weights) != len(cpc_weights):
    #             print(f"Layer {layer.name}: Weight count mismatch ({len(base_weights)} vs {len(cpc_weights)})")
    #             continue
    #         # 检查每个权重是否一致
    #         weights_match = True
    #         for b_w, c_w in zip(base_weights, cpc_weights):
    #             if not np.allclose(b_w, c_w):
    #                 weights_match = False
    #                 break
    #         if weights_match:
    #             print(f"Layer {layer.name}: Weights match")
    #         else:
    #             print(f"Layer {layer.name}: Weights DIFFER")

    # 添加全局池化层和分类层
    if type == 'cpc':
        model = create_linear_model_from_base_cpc_model(cpc_encoder, len(config['label_list']), mode=mode)
    elif type == 'cpc_res':
        model = create_linear_model_from_base_cpc_add_res_model(base_model, cpc_encoder, len(config['label_list']))
    # 获取权重文件所在目录
    save_dir = os.path.dirname(new_conv_layer_weights_path)
    save_path = os.path.join(save_dir, f"{config['base_encoder']}_{config['train_type']}_{type}_num_{config['num']}_{start_time_str}_{tag}.hdf5")
    # 检查当前训练的层
    print("[DEBUG] trainable layers:")
    for layer in model.layers:
        if layer.trainable:
            print(f"{layer.name} - trainable: {layer.trainable}")

    model, history = train_model(model, np_train, np_val, save_path, config['batch_size'], config['epochs'])
    result = evaluate_model_simple(model.predict(np_test[0]), np_test[1], return_dict=True)
    return model, result, history, save_path


# ============ save utilities ================
def save_single_result(label_str, run_dir, num, seed, result, history):
    result_path_with_loss = run_dir / f"Loss_num_{num}_seed{seed}_process.txt"
    with result_path_with_loss.open("w") as f:
        f.write(f"Seed: {seed}\n")
        f.write(f"Labels: {label_str}\n")
        f.write("\n--- Training History ---\n")
        for epoch in range(len(history['loss'])):
            line = f"Epoch {epoch + 1}: " + ", ".join([f"{k}: {history[k][epoch]:.4f}" for k in history])
            f.write(line + "\n")
        f.write("\n--- Final Evaluation ---\n")
        for k, v in result.items():
            f.write(f"{k}: {v}\n")

    result_path = run_dir / f"Result_num_{num}_seed{seed}.txt"
    with result_path.open("w") as f:
        for k, v in result.items():
            f.write(f"{k}: {v}\n")

def save_average_result(avg_result, average_results_dir, run_name, repeat):
    os.makedirs(average_results_dir, exist_ok=True)
    avg_result_path = average_results_dir / f"average_result_{run_name}_repeat_{repeat}.txt"
    metric_keys = avg_result[0].keys()
    mean_std_dict = {}
    for k in metric_keys:
        if isinstance(avg_result[0][k], (list, np.ndarray, dict)):
            print(f"[Skip] Complex value detected for key: {k}, skipping.")
            continue
        
        values = [res[k] for res in avg_result if isinstance(res[k], (int, float))]
        
        if len(values) == 0:
            print(f"[Warning] No values found for key: {k}, skipping.")
            continue
        mean_std_dict[k] = (np.mean(values), np.std(values))

    with avg_result_path.open("w", encoding="utf-8") as f:
        f.write("Average Results (Mean ± Std)\n")
        for k, (mean, std) in mean_std_dict.items():
            f.write(f"{k}: {mean:.6f} ± {std:.6f}\n")