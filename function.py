import numpy as np

def cross_entropy_error(y, t) :
    delta = 1e-7
    return -np.sum(t * np.log(y + delta))

def sum_squares_error(y, t) :
    return 0.5 * np.sum((y - t) ** 2)

def sigmoid(x) :
    x = np.asarray(x)
    pos_mask = (x >= 0)
    neg_mask = ~pos_mask

    result = np.zeros_like(x)
    result[pos_mask] = 1.0 / (1.0 + np.exp(-x[pos_mask]))

    exp_x = np.exp(x[neg_mask])
    result[neg_mask] = exp_x / (1.0 + exp_x)

    return result

def softmax(a) :
    c = np.max(a, axis=-1, keepdims=True)
    exp_a = np.exp(a - c)
    sum_exp_a = np.sum(exp_a, axis=-1, keepdims=True)
    y = exp_a / sum_exp_a

    return y