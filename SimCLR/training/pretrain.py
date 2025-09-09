import os
from models.simclr_utilities import simclr_GV_train_model, simclr_train_model
import matplotlib.pyplot as plt


# simCLR pretrain
def pretrain_simclr_model(simclr_model, np_train_v, optimizer, batch_size, transformation_function, 
                          temperature, epochs, working_directory, start_time_str):
    trained_simclr_model, epoch_losses = simclr_train_model(
    simclr_model, np_train_v[0], optimizer, batch_size,
    transformation_function, temperature=temperature,
    epochs=epochs, is_trasnform_function_vectorized=True, verbose=1)

    simclr_model_save_path = os.path.join(working_directory, f"{start_time_str}_simclr.hdf5")
    trained_simclr_model.save(simclr_model_save_path)

    plt.figure(figsize=(12, 8))
    plt.plot(epoch_losses)
    plt.ylabel("Loss")
    plt.xlabel("Epoch")
    plt.title("SimCLR Pretraining Loss Curve")
    loss_plot_path = simclr_model_save_path.replace('.hdf5', '_loss.png')
    plt.savefig(loss_plot_path)
    plt.close()
    return simclr_model_save_path

# CVAE pretrain
def pretrain_cvae_model(simclr_model, np_train_v1, np_train_v2, optimizer, batch_size, 
                          temperature, epochs, working_directory, start_time_str):
    trained_simclr_model, epoch_losses = simclr_GV_train_model(
        simclr_model, np_train_v1[0], np_train_v2[0], optimizer, batch_size,
        temperature=temperature, epochs=epochs, verbose=1
    )

    simclr_model_save_path = f"{working_directory}/{start_time_str}_CVAE.hdf5"
    trained_simclr_model.save(simclr_model_save_path)

    plt.figure(figsize=(12, 8))
    plt.plot(epoch_losses)
    plt.ylabel("Loss")
    plt.xlabel("Epoch")
    plt.title("CVAE Pretraining Loss Curve")
    loss_plot_path = simclr_model_save_path.replace('.hdf5', '_loss.png')
    plt.savefig(loss_plot_path)
    plt.close()
    return simclr_model_save_path