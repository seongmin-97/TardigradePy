import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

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

def im2col(x, kernel_size, stride=(1, 1)) :
    # (N, C, H, W) -> (N*OH*OW, C*Fh*Fw)
    Fh, Fw = kernel_size
    N, C, H, W = x.shape

    win = sliding_window_view(x, (Fh, Fw), axis=(2, 3))
    win = win[:, :, ::stride[0], ::stride[1]]              # (N, C, OH, OW, Fh, Fw)

    return win.transpose(0, 2, 3, 1, 4, 5).reshape(-1, C * Fh * Fw)


def col2im(col, x_shape, kernel_size, stride=(1, 1)) :
    # (N*OH*OW, C*Fh*Fw) -> (N, C, H, W)

    Fh, Fw = kernel_size
    N, C, H, W = x_shape
    OH = (H - Fh) // stride[0] + 1
    OW = (W - Fw) // stride[1] + 1

    col = col.reshape(N, OH, OW, C, Fh, Fw)
    col = col.transpose(0, 3, 4, 5, 1, 2)            # (N, C, Fh, Fw, OH, OW)

    img = np.zeros((N, C, H, W), dtype=col.dtype)
    for y in range(Fh):
        for x in range(Fw):
            img[:, :, y:y + stride[0] * OH:stride[0], x:x + stride[1] * OW:stride[1]] += col[:, :, y, x]

    return img[:, :, 0:H, 0:W]