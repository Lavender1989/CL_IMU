import json
import numpy as np
import torch
import os
from numpy.lib.stride_tricks import as_strided as ast
from sklearn.preprocessing import LabelEncoder
from collections import defaultdict

def norm_shape(shape):
    '''
    Normalize numpy array shapes so they're always expressed as a tuple,
    even for one-dimensional shapes.

    Parameters
        shape - an int, or a tuple of ints

    Returns
        a shape tuple
    '''
    try:
        i = int(shape)
        return (i,)
    except TypeError:
        # shape was not a number
        pass

    try:
        t = tuple(shape)
        return t
    except TypeError:
        # shape was not iterable
        pass

    raise TypeError('shape must be an int, or a tuple of ints')


def sliding_window(a,ws,ss = None,flatten = True):
    '''
    Return a sliding window over a in any number of dimensions

    Parameters:
        a  - an n-dimensional numpy array
        ws - an int (a is 1D) or tuple (a is 2D or greater) representing the size
             of each dimension of the window
        ss - an int (a is 1D) or tuple (a is 2D or greater) representing the
             amount to slide the window in each dimension. If not specified, it
             defaults to ws.
        flatten - if True, all slices are flattened, otherwise, there is an
                  extra dimension for each dimension of the input.

    Returns
        an array containing each n-dimensional window from a
    '''

    if None is ss:
        # ss was not provided. the windows will not overlap in any direction.
        ss = ws
    ws = norm_shape(ws)
    ss = norm_shape(ss)

    # convert ws, ss, and a.shape to numpy arrays so that we can do math in every
    # dimension at once.
    ws = np.array(ws)
    ss = np.array(ss)
    a = np.array(a)
    shape = np.array(a.shape)
    # shape是一个矩阵，形状和a大小相同
    # shape = np.array((len(a), len(a[0])))

    # ensure that ws, ss, and a.shape all have the same number of dimensions
    ls = [len(shape),len(ws),len(ss)]
    if 1 != len(set(ls)):
        raise ValueError(\
        'a.shape, ws and ss must all have the same length. They were %s' % str(ls))

    # ensure that ws is smaller than a in every dimension
    if np.any(ws > shape):
        raise ValueError(\
        'ws cannot be larger than a in any dimension.\
 a.shape was %s and ws was %s' % (str(a.shape),str(ws)))

    # how many slices will there be in each dimension?
    newshape = norm_shape(((shape - ws) // ss) + 1)
    # the shape of the strided array will be the number of slices in each dimension
    # plus the shape of the window (tuple addition)
    newshape += norm_shape(ws)
    # the strides tuple will be the array's strides multiplied by step size, plus
    # the array's strides (tuple addition)
    newstrides = norm_shape(np.array(a.strides) * ss) + a.strides  # 1200,8,48,8
    strided = ast(a,shape = newshape,strides = newstrides)  # 21437,1,50,6
    if not flatten:
        return strided

    # Collapse strided so that it has one more dimension than the window.  I.e.,
    # the new array is a flat list of slices.
    meat = len(ws) if ws.shape else 0
    firstdim = (np.product(newshape[:-meat]),) if ws.shape else ()
    dim = firstdim + (newshape[-meat:])  # 21437,50,6
    # remove any dimensions with size 1
    # dim = filter(lambda i : i != 1,dim)
    return strided.reshape(dim)

def opp_sliding_window(data_x, data_y, ws, ss):
    # data_x = sliding_window(data_x, (ws, data_x.shape[1]), (ss, 1))
    data_x = sliding_window(data_x, (ws, len(data_x[0])), (ss, 1))  # 21437,50,6

    # Just making it a vector if it was a 2D matrix     当前data_y:(535964,)
    data_y = np.reshape(data_y, (len(data_y),))
    data_y = np.asarray([[i[-1]] for i in sliding_window(data_y, ws, ss)])
    return data_x.astype(np.float32), data_y.reshape(len(data_y)). \
        astype(np.uint8)


def split_and_store(all_data, all_labels, output_dir_r, num, seed=42):
    unique_labels, counts = np.unique(all_labels, return_counts=True)
    for label, count in zip(unique_labels, counts):
        if num > count:
            raise ValueError(f"Number of samples per class for train/val ({num}) cannot exceed the total number of samples in the class ({count})")
    
    class_data = defaultdict(list)
    class_indices = defaultdict(list)
    
    # Group data by class
    for idx, (data, label) in enumerate(zip(all_data, all_labels)):
        class_data[label].append(data)
        class_indices[label].append(idx)
        
    train_data, val_data, test_data = [], [], []
    train_labels, val_labels, test_labels = [], [], []

    np.random.seed(seed)  # Set seed for reproducibility

    for label in unique_labels:
        class_samples = class_data[label]
        # 打乱数据
        class_samples = np.random.permutation(class_samples)
        # Take the first `num` samples for train and val (split equally)
        train_samples = val_samples = class_samples[:num]
        test_samples = class_samples[num:]
        train_data.extend(train_samples)
        train_labels.extend([label] * len(train_samples))
        
        val_data.extend(val_samples)
        val_labels.extend([label] * len(val_samples))
        
        test_data.extend(test_samples)
        test_labels.extend([label] * len(test_samples))       

    X_train = np.array(train_data)
    X_val = np.array(val_data)
    X_test = np.array(test_data)
    
    y_train = np.array(train_labels)
    y_val = np.array(val_labels)
    y_test = np.array(test_labels)
    # 存储数据
    torch.save({"samples": torch.tensor(X_train), "labels": torch.tensor(y_train)}, os.path.join(output_dir_r, "train.pt"))
    torch.save({"samples": torch.tensor(X_val), "labels": torch.tensor(y_val)}, os.path.join(output_dir_r, "val.pt"))
    torch.save({"samples": torch.tensor(X_test), "labels": torch.tensor(y_test)}, os.path.join(output_dir_r, "test.pt"))

    print("Data successfully saved.")

def combine_data(data):
    data_raw = {
            'train': {'data': data['X_train'], 'labels': np.transpose(data['y_train'])},
            'val': {'data': data['X_val'], 'labels': np.transpose(data['y_val'])},
            'test': {'data': data['X_test'], 'labels': np.transpose(data['y_test'])}
        }
    
    label_encoder = LabelEncoder()
    for sett in ['train', 'val', 'test']:
        data_raw[sett]['labels'] = label_encoder.fit_transform(data_raw[sett]['labels'])

    # 滑动窗口处理
    window_size = 480
    overlap = 240
    train_data, train_labels = opp_sliding_window(data_raw['train']['data'], 
                                                  data_raw['train']['labels'],
                                                  window_size, overlap)
    val_data, val_labels = opp_sliding_window(data_raw['val']['data'],
                                              data_raw['val']['labels'],
                                              window_size, overlap)
    test_data, test_labels = opp_sliding_window(data_raw['test']['data'],
                                                data_raw['test']['labels'],
                                                window_size, overlap)
    # 合并train, val, test数据
    all_data = np.concatenate((train_data, val_data, test_data), axis=0)  # (1299,480,3)
    print(all_data.shape)

    all_labels = np.concatenate((train_labels, val_labels, test_labels), axis=0)  # (21437  ,)
    all_data = all_data.transpose(0, 2, 1)   # (1299, 3, 480)
    return all_data, all_labels

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.realpath(__file__))
    # data_file_path = os.path.join(current_dir, 'AMASS2.txt')
    data_file_path = os.path.join(current_dir, 'spine_output_real_dataset_add3.txt')

    # voutput_dir = r'F:\IMU_test\TS-TCC\data\VirtualReal\window480\AMASS2'
    voutput_dir = r'F:\IMU_test\TS-TCC\data\VirtualReal\window480\RealAdd3-1'
    os.makedirs(voutput_dir, exist_ok=True)
    # 读取txt文件
    with open(data_file_path, 'r') as file:
        data = json.load(file)
    all_data, all_labels = combine_data(data)

    split_and_store(all_data, all_labels, voutput_dir, num=1, seed=1)

    # 如果是虚拟数据直接保存  如果是真实数据就按照要求划分train/val/test

    # 保存为pt文件
    # X_train = X_val = X_test = all_data
    # y_train = y_val = y_test = all_labels


    # torch.save({"samples": torch.tensor(X_train), "labels": torch.tensor(y_train)}, os.path.join(voutput_dir, "train.pt"))
    # torch.save({"samples": torch.tensor(X_val), "labels": torch.tensor(y_val)}, os.path.join(voutput_dir, "val.pt"))
    # torch.save({"samples": torch.tensor(X_test), "labels": torch.tensor(y_test)}, os.path.join(voutput_dir, "test.pt"))