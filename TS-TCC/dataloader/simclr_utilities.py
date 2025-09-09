import numpy as np

def generate_composite_transform_function_simple(transform_funcs):
    """
    生成组合变换函数
    Args:
        transform_funcs: 变换函数列表
    Returns:
        组合变换函数
    """
    def composite_transform(X):
        for func in transform_funcs:
            X = func(X)
        return X
    return composite_transform

def apply_random_transform(X, transform_funcs, prob=0.5):
    """
    随机应用变换函数
    Args:
        X: 输入数据
        transform_funcs: 变换函数列表
        prob: 应用每个变换的概率
    Returns:
        变换后的数据
    """
    for func in transform_funcs:
        if np.random.rand() < prob:
            X = func(X)
    return X