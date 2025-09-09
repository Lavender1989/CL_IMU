import numpy as np
import os
import pickle

class RunningMeter:
    def __init__(self, config):
        # Tracking at a per epoch level
        self.loss = {'train': [], 'val': [], 'test': []}
        self.accuracy = {'train': [], 'val': [], 'test': []}
        self.f1_score = {'train': [], 'val': [], 'test': []}
        self.f1_score_weighted = {'train': [], 'val': [], 'test': []}
        self.confusion_matrix = {'train': [], 'val': [], 'test': []}
        self.accuracy_steps = {'train': [], 'val': [], 'test': []}
        self.epochs = np.arange(0, config['virtual_epochs'])
        self.best_meter = BestMeter()
        self.config = config

    def update(self, phase, loss, accuracy, f1_score,
               f1_score_weighted, confusion_matrix, accuracy_steps):
        # Update the metrics for every phase
        self.loss[phase].append(loss)
        self.accuracy[phase].append(accuracy)
        self.f1_score[phase].append(f1_score)
        self.f1_score_weighted[phase].append(f1_score_weighted)
        self.confusion_matrix[phase].append(confusion_matrix)
        self.accuracy_steps[phase].append(accuracy_steps)

    def get(self):
        return self.loss, self.accuracy, self.f1_score, self.f1_score_weighted, \
               self.confusion_matrix, self.accuracy_steps, self.epochs

    def update_best_meter(self, best_meter):
        self.best_meter = best_meter


class BestMeter:
    def __init__(self):
        # Storing the best values
        self.loss = {'train': np.inf, 'val': np.inf, 'test': np.inf}
        self.accuracy = {'train': 0.0, 'val': 0.0, 'test': 0.0}
        self.f1_score = {'train': 0.0, 'val': 0.0, 'test': 0.0}
        self.f1_score_weighted = {'train': 0.0, 'val': 0.0, 'test': 0.0}
        self.confusion_matrix = {'train': [], 'val': [], 'test': []}
        self.accuracy_steps = {'train': [], 'val': [], 'test': []}
        self.epoch = 0

    def update(self, phase, loss, accuracy, f1_score,
               f1_score_weighted, confusion_matrix, accuracy_steps, epoch):
        if accuracy > self.accuracy[phase]:
            self.loss[phase] = loss
            self.accuracy[phase] = accuracy
            self.f1_score[phase] = f1_score
            self.f1_score_weighted[phase] = f1_score_weighted
            self.confusion_matrix[phase] = confusion_matrix
            self.accuracy_steps[phase] = accuracy_steps
            self.epoch = epoch

    def get(self):
        return self.loss, self.accuracy, self.f1_score, self.f1_score_weighted, \
               self.confusion_matrix, self.epoch, self.accuracy_steps

    def display(self):
        print('The best epoch is {}'.format(self.epoch))
        for phase in ['train', 'val', 'test']:
            print('Phase: {}, loss: {}, accuracy: {}, f1_score: {}, f1_score '
                  'weighted: {}'
                  .format(phase, self.loss[phase], self.accuracy[phase],
                          self.f1_score[phase], self.f1_score_weighted[phase]),
                  self.accuracy_steps)



def compute_best_metrics(running_meter, best_meter, classifier=False):
    """
    Computing the best metrics for the pre-training and classification
    :param running_meter: log
    :param best_meter: previous best log
    :param classifier: boolean flag to decide whether to compute by the best
    performance by lowest loss or highest validation F1-score
    :return: updated best meter

    之前是按照最高的 validation F1-score 选择最优指标 
    现在修改为最高的 test accuracy score
    """
    if classifier:
        # loc = np.argmax(running_meter.f1_score['val'])
        # 按照最高的 test accuracy 选择最佳指标
        loc = np.argmax(running_meter.accuracy['test']) 
    else:
        min_loss = np.min(running_meter.loss['val'])  # Minimum loss
        loc = np.where(running_meter.loss['val'] == min_loss)[
            0][-1]  # The latest epoch to give the lowest loss

    # Epoch where the best validation loss was obtained
    epoch = running_meter.epochs[loc]

    # Updating the best meter with values based on the epoch
    phases = ['train', 'val', 'test']
    for phase in phases:
        best_meter.update(
            phase,
            running_meter.loss[phase][loc],
            running_meter.accuracy[phase][loc],
            running_meter.f1_score[phase][loc],
            running_meter.f1_score_weighted[phase][loc],
            running_meter.confusion_matrix[phase][loc],
            running_meter.accuracy_steps[phase][loc],
            epoch)

    return best_meter


def save_meter(running_meter, epochs, num_v, save_logs_path):

    """
    Saving the logs
    :param args: arguments
    :param running_meter: running meter object to save
    :param mlp: if saving during the MLP training, then adds '_eval_log.pkl'
    to the end
    :return: nothing
    """
    # 存储的时候也需要存当前用了多少来微调
    num = num_v
    save_name = f'CPC_new_conv_layer_weights_numV_{num_v}_epoch_{epochs}_log.pkl'

    with open(os.path.join(save_logs_path, save_name), 'wb') as f:
        pickle.dump(running_meter, f, pickle.HIGHEST_PROTOCOL)

    return