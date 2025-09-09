import os

import torch
import torch.nn as nn

import torch.nn.functional as F
import numpy as np
from models.simclr_model import SimCLRBaseModel, SimCLRHead
from models.loss import NTXentLoss
from dataloader.augmentations import DataTransform


def SimCLRTrainer(model, simclr_model, model_optimizer, simclr_model_optimizer, train_dl, valid_dl, test_dl, device, logger, config, experiment_log_dir, training_mode):
    # Start training
    logger.debug("Training started ....") 
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(model_optimizer, T_max=config.decay_steps)
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(model_optimizer, 'min')

    for epoch in range(1, config.epochs+1):
        train_loss, train_acc = model_train(model, simclr_model, model_optimizer, simclr_model_optimizer, criterion, train_dl, config, device, training_mode)
        valid_loss, valid_acc, _, _ = model_evaluate(model, simclr_model, valid_dl, device, training_mode)
        if training_mode != 'self_supervised':  # use scheduler in all other modes.
            # scheduler.step(valid_loss)
            scheduler.step()
            current_lr = model_optimizer.param_groups[0]['lr']
            logger.debug(f"Epoch {epoch}, Current LR: {current_lr:.6f}")

        logger.debug(f'\nEpoch : {epoch}\n'
                     f'Train Loss     : {train_loss:.4f}\t | \tTrain Accuracy     : {train_acc:2.4f}\n'
                     f'Valid Loss     : {valid_loss:.4f}\t | \tValid Accuracy     : {valid_acc:2.4f}')

    os.makedirs(os.path.join(experiment_log_dir, "saved_models"), exist_ok=True)
    chkpoint = {'model_state_dict': model.state_dict(), 'simclr_model_state_dict': simclr_model.state_dict()}
    torch.save(chkpoint, os.path.join(experiment_log_dir, "saved_models", f'ckp_last.pt'))

    if training_mode != "self_supervised":  # no need to run the evaluation for self-supervised mode.
        # evaluate on the test set
        logger.debug('\nEvaluate on the Test set:')
        test_loss, test_acc, _, _ = model_evaluate(model, simclr_model, test_dl, device, training_mode)
        logger.debug(f'Test loss      :{test_loss:0.4f}\t | Test Accuracy      : {test_acc:0.4f}')

    logger.debug("\n################## Training is Done! #########################")

def model_train(model, simclr_model, model_optimizer, simclr_model_optimizer, criterion, train_loader, config, device, training_mode):
    total_loss = []
    total_acc = []
    model.train()
    simclr_model.train()

    for batch_idx, (data, labels, transformer1, transformer2) in enumerate(train_loader):
        # send to device
        data, labels = data.float().to(device), labels.long().to(device)
        transformer1, transformer2 = transformer1.float().to(device), transformer2.float().to(device)

        # optimizer
        model_optimizer.zero_grad()
        simclr_model_optimizer.zero_grad()

        if training_mode == "self_supervised" or training_mode == "self_supervisedGR":
            conv_feature1, features1, predictions1 = model(transformer1)
            conv_feature2, features2, predictions2 = model(transformer2)

            # normalize projection feature vectors
            # features1 = F.normalize(features1, dim=1)
            # features2 = F.normalize(features2, dim=1)

            dense_feat1 = simclr_model(features1)
            dense_feat2 = simclr_model(features2)

            # normalize projection feature vectors
            zis = dense_feat1 
            zjs = dense_feat2

        else:
            # 只获取分类结果
            _, _, output = model(data)

        # compute loss
        if training_mode == "self_supervised" or training_mode == "self_supervisedGR":
            nt_xent_criterion = NTXentLoss(device, config.batch_size, config.temperature, use_cosine_similarity=True)
            loss = nt_xent_criterion(zis, zjs)
            
        else: # supervised training or fine tuining
            # pdb.set_trace()
            loss = criterion(output, labels)
            total_acc.append(labels.eq(output.detach().argmax(dim=1)).float().mean())
        #
        # pdb.set_trace()
        total_loss.append(loss.item())
        loss.backward()
        model_optimizer.step()
        simclr_model_optimizer.step()

    total_loss = torch.tensor(total_loss).mean()

    if training_mode == "self_supervised" or training_mode == "self_supervisedGR":
        total_acc = 0
    else:
        total_acc = torch.tensor(total_acc).mean()
    return total_loss, total_acc


def model_evaluate(model, simclr_model, test_dl, device, training_mode):
    model.eval()
    simclr_model.eval()

    total_loss = []
    total_acc = []

    criterion = nn.CrossEntropyLoss()
    outs = np.array([])
    trgs = np.array([])

    with torch.no_grad():
        for data, labels, _, _ in test_dl:
            data, labels = data.float().to(device), labels.long().to(device)

            if training_mode == "self_supervised" or training_mode == "self_supervisedGR":
                pass
            else:
                _, _, output = model(data)

            # compute loss
            if training_mode != "self_supervised" and training_mode != "self_supervisedGR":
                loss = criterion(output, labels)
                total_acc.append(labels.eq(output.detach().argmax(dim=1)).float().mean())
                total_loss.append(loss.item())

            if training_mode != "self_supervised" and training_mode != "self_supervisedGR":
                pred = output.max(1, keepdim=True)[1]  # get the index of the max log-probability
                outs = np.append(outs, pred.cpu().numpy())
                trgs = np.append(trgs, labels.data.cpu().numpy())

    if training_mode != "self_supervised" and training_mode != "self_supervisedGR":
        total_loss = torch.tensor(total_loss).mean()  # average loss
    else:
        total_loss = 0
    if training_mode == "self_supervised" or training_mode == "self_supervisedGR":
        total_acc = 0
        return total_loss, total_acc, [], []
    else:
        total_acc = torch.tensor(total_acc).mean()  # average acc
    return total_loss, total_acc, outs, trgs
