import numpy as np
import scipy.stats
import sklearn.model_selection
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

__author__ = "C. I. Tang"
__copyright__ = "Copyright (C) 2020 C. I. Tang"

"""
Based on work of Tang et al.: https://arxiv.org/abs/2011.11542
Contact: cit27@cl.cam.ac.uk
License: GNU General Public License v3.0

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""


def get_mode(np_array):
    """
    Get the mode (majority/most frequent value) from a 1D array
    计算众数
    """
    return scipy.stats.mode(np_array)[0]

def sliding_window_np(X, window_size, shift, stride, offset=0, flatten=None):
    """
    Create sliding windows from an ndarray

    Parameters:
    
        X (numpy-array)
            The numpy array to be windowed
        
        shift (int)
            number of timestamps to shift for each window
            (200 here refers to 50% overlap, no overlap if =400)

        stride (int)
            stride of the window (dilation)

        offset (int)
            starting index of the first window
        
        flatten (function (array) -> (value or array) )
            the function to be applied to a window after it is extracted
            can be used with get_mode (see above) for extracting the label by majority voting
            ignored if is None

    Return:

        Windowed ndarray
            shape[0] is the number of windows
    """

    overall_window_size = (window_size - 1) * stride + 1
    num_windows = (X.shape[0] - offset - (overall_window_size)) // shift + 1
    windows = []
    for i in range(num_windows):
        start_index = i * shift + offset
        this_window = X[start_index : start_index + overall_window_size : stride]
        if flatten is not None:
            this_window = flatten(this_window)
        windows.append(this_window)
    return np.array(windows)


def get_windows_dataset(data_dict, window_size, shift, stride=1):
    """
        返回的数据还是
        windowed_data: {'highKnee': (array shape(n, seq, dim), array shape:(n, )这里是字符串列表 是当前的label)
        }
    """
    windowed_data = {}
    for key, data in data_dict.items():
        windows = sliding_window_np(data, window_size, shift, stride)  # 滑动窗口
        labels = np.full((windows.shape[0],), key)  # 创建标签数组（存类别名，之后再映射）
        windowed_data[key] = (windows, labels)
    return windowed_data

def get_windows_dataset_from_user_list_format(user_datasets, window_size=400, shift=200, stride=1, verbose=0):
    """
    Create windows dataset in 'user-list' format using sliding windows

    Parameters:

        user_datasets
            dataset in the 'user-list' format {user_id: [(sensor_values, activity_labels)]}
        
        window_size = 400
            size of the window (output)

        shift = 200
            number of timestamps to shift for each window
            (200 here refers to 50% overlap, no overlap if =400)

        stride = 1
            stride of the window (dilation)

        verbose = 0
            debug messages are printed if > 0

    
    Return:

        user_dataset_windowed
            Windowed version of the user_datasets
            Windows from different trials are combined into one array
            type: {user_id: ( windowed_sensor_values, windowed_activity_labels)}
            windowed_sensor_values have shape (num_window, window_size, channels)
            windowed_activity_labels have shape (num_window)

            Labels are decided by majority vote
    """
    
    user_dataset_windowed = {}

    for user_id in user_datasets:
        if verbose > 0:
            print(f"Processing {user_id}")
        x = []
        y = []

        # Loop through each trail of each user
        for v,l in user_datasets[user_id]:
            v_windowed = sliding_window_np(v, window_size, shift, stride)
            
            # flatten the window by majority vote (1 value for each window)
            l_flattened = sliding_window_np(l, window_size, shift, stride, flatten=get_mode)
            if len(v_windowed) > 0:
                x.append(v_windowed)
                y.append(l_flattened)
            if verbose > 0:
                print(f"Data: {v_windowed.shape}, Labels: {l_flattened.shape}")

        # combine all trials
        user_dataset_windowed[user_id] = (np.concatenate(x), np.concatenate(y).squeeze())
    return user_dataset_windowed

def combine_windowed_dataset(user_datasets_windowed, train_users, test_users=None, verbose=0):
    """
    Combine a windowed 'user-list' dataset into training and test sets

    Parameters:

        user_dataset_windowed
            dataset in the windowed 'user-list' format {user_id: ( windowed_sensor_values, windowed_activity_labels)}
        
        train_users
            list or set of users (corresponding to the user_id) to be used as training data

        test_users = None
            list or set of users (corresponding to the user_id) to be used as testing data
            if is None, then all users not in train_users will be treated as test users 

        verbose = 0
            debug messages are printed if > 0

    Return:
        (train_x, train_y, test_x, test_y)
            train_x, train_y
                the resulting training/test input values as a single numpy array
            test_x, test_y
                the resulting training/test labels as a single (1D) numpy array
    """
    
    train_x = []
    train_y = []
    test_x = []
    test_y = []
    for user_id in user_datasets_windowed:
        
        v,l = user_datasets_windowed[user_id]
        if user_id in train_users:
            if verbose > 0:
                print(f"{user_id} Train")
            train_x.append(v)
            train_y.append(l)
        elif test_users is None or user_id in test_users:
            if verbose > 0:
                print(f"{user_id} Test")
            test_x.append(v)
            test_y.append(l)
    

    if len(train_x) == 0:
        train_x = np.array([])
        train_y = np.array([])
    else:
        train_x = np.concatenate(train_x)
        train_y = np.concatenate(train_y).squeeze()
    
    if len(test_x) == 0:
        test_x = np.array([])
        test_y = np.array([])
    else:
        test_x = np.concatenate(test_x)
        test_y = np.concatenate(test_y).squeeze()

    return train_x, train_y, test_x, test_y

def get_mean_std_from_user_list_format(user_datasets, train_users):
    """
    Obtain and means and standard deviations from a 'user-list' dataset (channel-wise)
    from training users only

    Parameters:

        user_datasets
            dataset in the 'user-list' format {user_id: [(sensor_values, activity_labels)]}
        
        train_users
            list or set of users (corresponding to the user_ids) from which the mean and std are extracted

    Return:
        (means, stds)
            means and stds of the particular users (channel-wise)
            shape: (num_channels)

    """
    
    mean_std_data = []
    for u in train_users:
        for data, _ in user_datasets[u]:
            mean_std_data.append(data)
    mean_std_data_combined = np.concatenate(mean_std_data)
    means = np.mean(mean_std_data_combined, axis=0)
    stds = np.std(mean_std_data_combined, axis=0)
    return (means, stds)

def normalise(data, mean, std):
    """
    Normalise data (Z-normalisation)
    """

    return ((data - mean) / std)

def apply_label_map(y, label_map):
    """
    Apply a dictionary mapping to an array of labels
    Can be used to convert str labels to int labels

    Parameters:
        y
            1D array of labels
        label_map
            a label dictionary of (label_original -> label_new)

    Return:
        y_mapped
            1D array of mapped labels
            None values are present if there is no entry in the dictionary
    """

    y_mapped = []
    for l in y:
        y_mapped.append(label_map.get(l))
    return np.array(y_mapped)


def filter_none_label(X, y):
    """
    Filter samples of the value None
    Can be used to exclude non-mapped values from apply_label_map

    Parameters:
        X
            data values

        y
            labels (1D)

    Return:
        (X_filtered, y_filtered)
            X_filtered
                filtered data values
            
            y_filtered
                filtered labels (of type int)
    """

    valid_mask = np.where(y != None)
    return (np.array(X[valid_mask]), np.array(y[valid_mask], dtype=int))

def pre_process_dataset_composite(user_datasets, label_map, output_shape, train_users, test_users, window_size, shift, normalise_dataset=True, validation_split_proportion=0.2, verbose=0):
    """
    A composite function to process a dataset
    Steps
        1: Use sliding window to make a windowed dataset (see get_windows_dataset_from_user_list_format)
        2: Split the dataset into training and test set (see combine_windowed_dataset)
        3: Normalise the datasets (see get_mean_std_from_user_list_format)
        4: Apply the label map and filter labels (see apply_label_map, filter_none_label)
        5: One-hot encode the labels (see tf.keras.utils.to_categorical)
        6: Split the training set into training and validation sets (see sklearn.model_selection.train_test_split)
        
        1 使用滑动窗口制作窗口数据集（见 get_windows_dataset_from_user_list_format)
        2 将数据集拆分为训练和测试集（见 combine_windowed_dataset)
        3 规范化数据集（见 get_mean_std_from_user_list_format)
        4 应用标签映射和过滤器标签（见 apply_label_map、filter_none_label)
        5 one-Hot 编码标签（参见 tf. keras.utils.to_categorical)
        6 将训练集拆分为训练集和验证集（参见 sklearn.model_selection.train_test_split)
    Parameters:
        user_datasets
            dataset in the 'user-list' format {user_id: [(sensor_values, activity_labels)]}

        label_map
            a mapping of the labels
            can be used to filter labels
            (see apply_label_map and filter_none_label)

        output_shape
            number of output classifiction categories
            used in one hot encoding of the labels
            (see tf.keras.utils.to_categorical)

        train_users
            list or set of users (corresponding to the user_id) to be used as training data

        test_users
            list or set of users (corresponding to the user_id) to be used as testing data

        window_size
            size of the data windows
            (see get_windows_dataset_from_user_list_format)

        shift
            number of timestamps to shift for each window
            (see get_windows_dataset_from_user_list_format)

        normalise_dataset = True
            applies Z-normalisation if True

        validation_split_proportion = 0.2
            if not None, the proportion for splitting the full training set further into training and validation set using random sampling
            (see sklearn.model_selection.train_test_split)
            if is None, the training set will not be split - the return value np_val will also be none

        verbose = 0
            debug messages are printed if > 0

    
    Return:
        (np_train, np_val, np_test)
            three pairs of (X, y)
            X is a windowed set of data points
            y is an array of one-hot encoded labels

            if validation_split_proportion is None, np_val is None
    """

    # Step 1
    user_datasets_windowed = get_windows_dataset_from_user_list_format(user_datasets, window_size=window_size, shift=shift)
    # 输出为按照用户名为键值的字典 user_datasets_windowed{1: (arr data, arr label)}

    # Step 2
    train_x, train_y, test_x, test_y = combine_windowed_dataset(user_datasets_windowed, train_users)

    # Step 3
    if normalise_dataset:
        means, stds = get_mean_std_from_user_list_format(user_datasets, train_users)
        train_x = normalise(train_x, means, stds)
        test_x = normalise(test_x, means, stds)

    # Step 4
    train_y_mapped = apply_label_map(train_y, label_map)
    test_y_mapped = apply_label_map(test_y, label_map)

    train_x, train_y_mapped = filter_none_label(train_x, train_y_mapped)
    test_x, test_y_mapped = filter_none_label(test_x, test_y_mapped)

    if verbose > 0:
        print("Test")
        print(np.unique(test_y, return_counts=True))
        print(np.unique(test_y_mapped, return_counts=True))
        print("-----------------")

        print("Train")
        print(np.unique(train_y, return_counts=True))
        print(np.unique(train_y_mapped, return_counts=True))
        print("-----------------")

    # Step 5
    train_y_one_hot = torch.nn.functional.one_hot(torch.tensor(train_y_mapped).long(), num_classes=output_shape).float().numpy()
    test_y_one_hot = torch.nn.functional.one_hot(torch.tensor(test_y_mapped).long(), num_classes=output_shape).float().numpy()

    r = np.random.randint(len(train_y_mapped))
    assert train_y_one_hot[r].argmax() == train_y_mapped[r]
    r = np.random.randint(len(test_y_mapped))
    assert test_y_one_hot[r].argmax() == test_y_mapped[r]

    # Step 6
    if validation_split_proportion is not None and validation_split_proportion > 0:
        train_x_split, val_x_split, train_y_split, val_y_split = sklearn.model_selection.train_test_split(train_x, train_y_one_hot, test_size=validation_split_proportion, random_state=42)
    else:
        train_x_split = train_x
        train_y_split = train_y_one_hot
        val_x_split = None
        val_y_split = None
        

    if verbose > 0:
        print("Training data shape:", train_x_split.shape)
        print("Validation data shape:", val_x_split.shape if val_x_split is not None else "None")
        print("Testing data shape:", test_x.shape)

    np_train = (train_x_split, train_y_split)
    np_val = (val_x_split, val_y_split) if val_x_split is not None else None
    np_test = (test_x, test_y_one_hot)

    # original_np_train = np_train
    # original_np_val = np_val
    # original_np_test = np_test

    return (np_train, np_val, np_test)

def pre_process_dataset_composite_in_user_format(user_datasets, label_map, output_shape, train_users, window_size, shift, normalise_dataset=True, verbose=0):
    """
    A composite function to process a dataset which outputs processed datasets separately for each user (of type: {user_id: ( windowed_sensor_values, windowed_activity_labels)}).
    This is different from pre_process_dataset_composite where the data from the training and testing users are not combined into one object.

    Steps
        1: Use sliding window to make a windowed dataset (see get_windows_dataset_from_user_list_format)
        For each user:
            2: Apply the label map and filter labels (see apply_label_map, filter_none_label)
            3: One-hot encode the labels (see tf.keras.utils.to_categorical)
            4: Normalise the data (see get_mean_std_from_user_list_format)
    
    Parameters:
        user_datasets
            dataset in the 'user-list' format {user_id: [(sensor_values, activity_labels)]}

        label_map
            a mapping of the labels
            can be used to filter labels
            (see apply_label_map and filter_none_label)

        output_shape
            number of output classifiction categories
            used in one hot encoding of the labels
            (see tf.keras.utils.to_categorical)

        train_users
            list or set of users (corresponding to the user_id) to be used for normalising the dataset

        window_size
            size of the data windows
            (see get_windows_dataset_from_user_list_format)

        shift
            number of timestamps to shift for each window
            (see get_windows_dataset_from_user_list_format)

        normalise_dataset = True
            applies Z-normalisation if True

        verbose = 0
            debug messages are printed if > 0

    
    Return:
        user_datasets_processed
            Processed version of the user_datasets in the windowed format
            type: {user_id: (windowed_sensor_values, windowed_activity_labels)}
    """

    # Preparation for step 2
    if normalise_dataset:
        means, stds = get_mean_std_from_user_list_format(user_datasets, train_users)

    # Step 1
    user_datasets_windowed = get_windows_dataset_from_user_list_format(user_datasets, window_size=window_size, shift=shift)

    
    user_datasets_processed = {}
    for user, user_dataset in user_datasets_windowed.items():
        data, labels = user_dataset

        # Step 2
        labels_mapped = apply_label_map(labels, label_map)
        data_filtered, labels_filtered = filter_none_label(data, labels_mapped)

        # Step 3
        labels_one_hot = torch.nn.functional.one_hot(torch.tensor(labels_filtered).long(), num_classes=output_shape).float().numpy()

        # random check
        r = np.random.randint(len(labels_filtered))
        assert labels_one_hot[r].argmax() == labels_filtered[r]

        # Step 4
        if normalise_dataset:
            data_filtered = normalise(data_filtered, means, stds)

        user_datasets_processed[user] = (data_filtered, labels_one_hot)

        if verbose > 0:
            print("Data shape of user", user, ":", data_filtered.shape)
    
    return user_datasets_processed

def add_user_id_to_windowed_dataset(user_datasets_windowed, encode_user_id=True, as_feature=False, as_label=True, verbose=0):
    """
    Add user ids as features or labels to a windowed dataset
    The user ids are appended to the last dimension of the arrays
    E.g. sensor values of shape (100, 400, 3) will become (100, 400, 4), and data[:, :, -1] will contain the user id
    Similarly labels of shape (100, 5) will become (100, 6), and labels[:, -1] will contain the user id
    
    Parameters:
        user_datasets_windowed
            dataset in the 'windowed-user' format type: {user_id: (windowed_sensor_values, windowed_activity_labels)}

        encode_user_id = True
            whether to encode the user ids as integers
            if True: 
                encode all user ids as integers when being appended to the np arrays
                return the map from user id to integer as an output
                note that the dtype of the output np arrays will be kept as float if they are originally of type float
            if False:
                user ids will be kept as is when being appended to the np arrays
                WARNING: if the user id is of type string, the output arrays will also be converted to type string, which might be difficult to work with

        as_feature = False
            user ids will be added to the windowed_sensor_values arrays as extra features if True

        as_label = False
            user ids will be added to the windowed_activity_labels arrays as extra labels if True

        verbose = 0
            debug messages are printed if > 0

    Return:
        user_datasets_modified, user_id_encoder

            user_datasets_modified
                the modified version of the input (user_datasets_windowed)
                with the same type {user_id: ( windowed_sensor_values, windowed_activity_labels)}
            user_id_encoder
                the encoder which maps user ids to integers
                type: {user_id: encoded_user_id}
                None if encode_user_id is False
    """

    # Create the mapping from user_id to integers
    if encode_user_id:
        all_users = sorted(list(user_datasets_windowed.keys()))
        user_id_encoder = dict([(u, i) for i, u in enumerate(all_users)])
    else:
        user_id_encoder = None

    # if none of the options are enabled, return the input
    if not as_feature and not as_label:
        return user_datasets_windowed, user_id_encoder

    user_datasets_modified = {}
    for user, user_dataset in user_datasets_windowed.items():
        data, labels = user_dataset

        # Get the encoded user_id
        if encode_user_id:
            user_id = user_id_encoder[user]
        else:
            user_id = user

        # Add user_id as an extra feature
        if as_feature:
            user_feature = np.expand_dims(np.full(data.shape[:-1], user_id), axis=-1)
            data_modified = np.append(data, user_feature, axis=-1)
        else:
            data_modified = data
        
        # Add user_id as an extra label
        if as_label:
            user_labels = np.expand_dims(np.full(labels.shape[:-1], user_id), axis=-1)
            labels_modified = np.append(labels, user_labels, axis=-1)
        else:
            labels_modified = labels

        if verbose > 0:
            print(f"User {user}: id {repr(user)} -> {repr(user_id)}, data shape {data.shape} -> {data_modified.shape}, labels shape {labels.shape} -> {labels_modified.shape}")

        user_datasets_modified[user] = (data_modified, labels_modified)
    
    return user_datasets_modified, user_id_encoder

def make_batches_reshape(data, batch_size):
    """
    Make a batched dataset from a windowed time-series by simple reshaping
    Note that the last batch is dropped if incomplete

    Parameters:
        data
            A 3D numpy array in the shape (num_windows, window_size, num_channels)

        batch_size
            the (maximum) size of the batches

    Returns:
        batched_data
            A 4D numpy array in the shape (num_batches, batch_size, window_size, num_channels)
    """

    max_len = (data.shape[0]) // batch_size * batch_size
    return data[:max_len].reshape((-1, batch_size, data.shape[-2], data.shape[-1]))

def np_random_shuffle_index(length):
    """
    Get a list of randomly shuffled indices
    生成一个随机打乱的索引列表
    """
    indices = np.arange(length)
    np.random.shuffle(indices)
    return indices

def ceiling_division(n, d):
    """
    Ceiling integer division
    向上取整的整数除法
    """
    return -(n // -d)

def get_batched_dataset_generator(data, batch_size):
    """
    Create a data batch generator
    Note that the last batch might not be full

    Parameters:
        data
            A numpy array of data

        batch_size
            the (maximum) size of the batches

    Returns:
        generator<numpy array>
            a batch of the data with the same shape except the first dimension, which is now the batch size
    """

    num_bathes = ceiling_division(data.shape[0], batch_size)
    for i in range(num_bathes):
        yield data[i * batch_size : (i + 1) * batch_size]

    # return data[:max_len].reshape((-1, batch_size, data.shape[-2], data.shape[-1]))



### 针对自己的数据集的修改

def flatten_data(data):
    """
    将 shape 为 (n, 480, 3) 的数据展平为 (n*480, 3)
    """
    n = data.shape[0]
    return data.reshape(n * data.shape[1], data.shape[2])

def flatten_dict_data(data_dict):
    """
    输入data_dict 输出还是data_dict
    每个键值的shape (n,480,3)->(n*480,3)
    """
    for key, value in data_dict.items():
        if len(value.shape) == 2:
            return {key: value.numpy() for key, value in data_dict.items()}
        if value.shape[2] != 3:
            data_dict[key] = value.permute(0,2,1)
    dict_flattened = {key: flatten_data(value.numpy()) for key, value in data_dict.items()}
    return dict_flattened


def get_train_test_split_for_category(data_dict, test_size=0.2, val_size=0.2):
    """
    对每个类别的数据分别进行滑动窗口处理并划分训练集和测试集。
    最后从训练集中按80:20划分出验证集。

    Parameters:
    - data_dict: {'category1': tensor(n, seq, 3), 'category2': tensor(n, seq, 3), ...}
    - window_size, shift, stride: 滑动窗口的参数
    - test_size: 测试集占比
    - val_size: 从训练集划分出验证集的比例

    返回：
    - X_train, X_val, X_test: 划分后的数据集
    - y_train, y_val, y_test: 划分后的标签集
    """
    X_train_all, y_train_all = [], []
    X_test_all, y_test_all = [], []

    # 对每个类别的数据进行处理
    for label, data in data_dict.items():
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            data[0], data[1], test_size=test_size, random_state=42
        )

        X_train_all.append(X_train)
        y_train_all.append(y_train)
        X_test_all.append(X_test)
        y_test_all.append(y_test)

    # 合并所有类别的数据
    X_train_all = np.concatenate(X_train_all, axis=0)
    y_train_all = np.concatenate(y_train_all, axis=0)
    X_test_all = np.concatenate(X_test_all, axis=0)
    y_test_all = np.concatenate(y_test_all, axis=0)

    # 从训练集中划分出验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_all, y_train_all, test_size=val_size, random_state=42
    )

    return X_train, X_val, X_test_all, y_train, y_val, y_test_all

def get_mean_std(data_dict):
    """
    从 data_dict 中计算每个类别的均值和标准差
    """
    category_means = {}
    category_stds = {}

    for label, data in data_dict.items():
        # 计算每个类别的均值和标准差
        means = np.mean(data, axis=0)
        stds = np.std(data, axis=0)

        category_means[label] = means
        category_stds[label] = stds

    return category_means, category_stds


def process_dataset_with_sliding_window(data_dict, output_shape,
                                        window_size, shift, normalise_dataset=True, 
                                        onehot=True,
                                        test_size=0.2, val_size=0.2, random_seed=42):
    """
    处理数据集：
    1. 还原原始序列
    2. 归一化(?)
    3. 窗口划分
    4. 训练/测试划分
    5. 标签映射
    6. one-hot编码
    7. 训练集划分为训练集和验证集
    """
    dict_flattened = flatten_dict_data(data_dict)
    category_means, category_stds = get_mean_std(dict_flattened) 
    for label in dict_flattened:
        if normalise_dataset:
            # 对每个类别进行标准化
            means, stds = category_means[label], category_stds[label]
            data = dict_flattened[label]
            ndata = normalise(data, means, stds)
            dict_flattened[label] = ndata
    # 滑动窗口
    windowed_data = get_windows_dataset(dict_flattened, window_size, shift)
    label_mapping = {label: idx for idx, label in enumerate(windowed_data.keys())}
    
    for label in windowed_data:
        data, labels = windowed_data[label]
        # 将标签从字符串转换为数字
        labels_numeric = np.array([label_mapping[l] for l in labels])
        windowed_data[label] = (data, labels_numeric)

    X_train, X_val, X_test, y_train, y_val, y_test = get_train_test_split_for_category(windowed_data, test_size=test_size, val_size=val_size)

  
    print("Test")
    print(np.unique(y_test, return_counts=True))
    print("-----------------")

    print("Train")
    print(np.unique(y_train, return_counts=True))
    print("-----------------")

    print("Training data shape:", X_train.shape)
    print("Validation data shape:", X_val.shape)
    print("Testing data shape:", X_test.shape)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)
    # one-hot编码
    if onehot:
        train_y_one_hot = F.one_hot(y_train_tensor, num_classes=output_shape).float()
        val_y_one_hot = F.one_hot(y_val_tensor, num_classes=output_shape).float()
        test_y_one_hot = F.one_hot(y_test_tensor, num_classes=output_shape).float()

        r = np.random.randint(len(y_train))
        assert train_y_one_hot[r].argmax().item() == y_train[r]
        r = np.random.randint(len(y_test))
        assert test_y_one_hot[r].argmax().item() == y_test[r]
        r = np.random.randint(len(y_val))
        assert val_y_one_hot[r].argmax().item() == y_val[r]

        np_train = (X_train_tensor, train_y_one_hot)
        np_val = (X_val_tensor, val_y_one_hot)
        np_test = (X_test_tensor, test_y_one_hot)
    else: 
        np_train = (X_train_tensor, y_train_tensor)
        np_val = (X_val_tensor, y_val_tensor)
        np_test = (X_test_tensor, y_test_tensor)

    return (np_train, np_val, np_test)

def process_finetune_dataset(data_dict, label_list, window_size, shift,
                             method="num", num_samples=1, ratio=[0.6,0.2,0.2],
                             onehot=True,
                             normalise_dataset=True, seed=None):
    """
        处理数据集（用于微调）：
        1. 还原原始序列
        2. 归一化（可选）
        3. 窗口划分
        4. 训练/测试划分(基于num_samples或ratio)
        5. 标签映射
        6. one-hot编码

        参数：
            data_dict: dict, 原始数据字典
            label_list: 选择的类别
            window_size: int, 滑动窗口大小
            shift: int, 滑动窗口步长
            method: str, 划分方式，"num" 或 "ratio"
            num_samples: int, 每类选取的训练+验证样本数
            ratio: float, 训练+验证数据的比例(0-1)
            normalise_dataset: bool, 是否归一化数据
    """
    if seed is not None:
        torch.random.set_seed(seed)
        np.random.seed(seed)
    # 按照选择的label_list过滤数据
    data_dict = {label: data for label, data in data_dict.items() if label in label_list}
    output_shape = len(label_list)  # 输出类别数
    dict_flattened = flatten_dict_data(data_dict)

    category_means, category_stds = get_mean_std(dict_flattened)
    for label in dict_flattened:
        if normalise_dataset:
            means, stds = category_means[label], category_stds[label]
            data = dict_flattened[label]
            dict_flattened[label] = normalise(data, means, stds)
    
    windowed_data = get_windows_dataset(dict_flattened, window_size, shift)
    label_mapping = {label: idx for idx, label in enumerate(windowed_data.keys())}
    
    for label in windowed_data:
        data, labels = windowed_data[label]
        labels_numeric = np.array([label_mapping[l] for l in labels])
        windowed_data[label] = (data, labels_numeric)

    X_train, X_val, X_test, y_train, y_val, y_test = [], [], [], [], [], []
    
    for label in windowed_data:
        data, labels = windowed_data[label]
        indices = np.arange(len(data))
        np.random.shuffle(indices)

        if method == "num":
            # train_count = min(num_samples * 2, len(data))  # 不能超过总样本数
            train_count = min(num_samples, len(data))
            train_indices = indices[:train_count]
            val_indices = indices[:train_count]
            test_indices = indices[train_count:]
        elif method == "ratio":
            train_count = int(len(data) * ratio[0])
            val_count = int(len(data) * ratio[1])
            test_count = int(len(data) * ratio[2])
            train_indices = indices[:train_count]
            val_indices = indices[train_count:train_count+val_count]
            test_indices = indices[train_count+val_count:]
        else:
            raise ValueError("method should be 'num' or 'ratio'.")

        # train_indices = indices[:train_count // 2]
        # val_indices = indices[train_count // 2 : train_count]

        # 6. 划分数据
        X_train.append(data[train_indices])
        y_train.append(labels[train_indices])
        X_val.append(data[val_indices])
        y_val.append(labels[val_indices])
        X_test.append(data[test_indices])
        y_test.append(labels[test_indices])

    X_train, y_train = np.concatenate(X_train), np.concatenate(y_train)
    X_val, y_val = np.concatenate(X_val), np.concatenate(y_val)
    X_test, y_test = np.concatenate(X_test), np.concatenate(y_test)

    # 查看一下样本情况
    print("Test")
    print(np.unique(y_test, return_counts=True))
    print("-----------------")

    print("Train")
    print(np.unique(y_train, return_counts=True))
    print("-----------------")

    print("Training data shape:", X_train.shape)
    print("Validation data shape:", X_val.shape)
    print("Testing data shape:", X_test.shape)

    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

    if onehot:
        train_y_one_hot = F.one_hot(y_train_tensor, num_classes=output_shape).float()
        val_y_one_hot = F.one_hot(y_val_tensor, num_classes=output_shape).float()
        test_y_one_hot = F.one_hot(y_test_tensor, num_classes=output_shape).float()

        r = np.random.randint(len(y_train))
        assert train_y_one_hot[r].argmax().item() == y_train[r]
        r = np.random.randint(len(y_test))
        assert test_y_one_hot[r].argmax().item() == y_test[r]
        r = np.random.randint(len(y_val))
        assert val_y_one_hot[r].argmax().item() == y_val[r]

        np_train = (X_train_tensor, train_y_one_hot)
        np_val = (X_val_tensor, val_y_one_hot)
        np_test = (X_test_tensor, test_y_one_hot)
    else: 
        np_train = (X_train_tensor, y_train_tensor)
        np_val = (X_val_tensor, y_val_tensor)
        np_test = (X_test_tensor, y_test_tensor)

    print("Training data shape:", X_train.shape)
    print("Validation data shape:", X_val.shape)
    print("Testing data shape:", X_test.shape)

    return np_train, np_val, np_test



