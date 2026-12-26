from function import im2col, col2im

from abc import ABC, abstractmethod
import math
import numpy as np

# dimension : weight_demension, n : n_in + n_out
def xavier_initialization_normal(dimension, n) :
    dist = np.random.normal(0, np.sqrt(2.0 / n), size=dimension)
    return dist

# dimension : weight_demension, n : n_in
def he_initialization_normal(dimension, n) :
    dist = np.random.normal(0, np.sqrt(2.0 / n), size=dimension)
    return dist

class Layer(ABC) :
    def __init__(self) :
        self.weight = None
        self.bias = None

        self.x = None
        self.y = None

        self.dW = None
        self.db = None

        self.default_key = "_no_name"
        self.has_weight = False

        self.weight_key = ""
        self.bias_key = ""

    def _init_weight(self) :
        pass

    @abstractmethod
    def forward(self, x) :
        pass

    @abstractmethod
    def backward(self, dY) :
        pass

    def get_weight(self) :
        return self.weight, self.bias

    def get_grad(self) :
        return self.dW, self.db

    def set_weight_key(self, weight_key, bias_key) :
        self.weight_key = weight_key
        self.bias_key = bias_key

    def predict(self, x):
        return self.forward(x)

class Linear(Layer) :
    def __init__(self, input_dim, output_dim, weight_init="he"):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        self.default_name = "Linear"
        self.has_weight = True

        self.weight_init = weight_init
        self._init_weight()

    def _init_weight(self) :
        dimension = (self.input_dim, self.output_dim)

        if self.weight_init == "he" :
            self.weight = he_initialization_normal(dimension, self.input_dim)
        elif self.weight_init == "xavier" :
            self.weight = xavier_initialization_normal(dimension, self.input_dim+self.output_dim)
        else :
            raise ValueError(f"weight_init : {self.weight_init}")

        self.bias = np.zeros(self.output_dim)

    def forward(self, x) :
        # x = (batch, input_dim)
        # w = (input_dim, output_dim), b = (output_dim,)
        # y = (batch, output_dim)
        self.x = x
        output = np.matmul(x, self.weight) + self.bias

        return output

    def backward(self, dY) :
        # dY = (batch, output_dim)
        # dW = (input_dim, output_dim), db = (output_dim,)
        # dX = (batch, input_dim)
        self.dW = np.matmul(self.x.T, dY)
        self.db = np.sum(dY, axis=0)

        return np.matmul(dY, self.weight.T)

    def predict(self, x) :
        return np.matmul(x, self.weight) + self.bias

class Convolution(Layer) :
    def __init__(self, in_channels, out_channels, kernel_size, stride=(1, 1), pad="constant", weight_init="he") :
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride

        self.default_name = "Convolution"
        self.has_weight = True

        self.weight_init = weight_init
        self._init_weight()

        self.w_reshaped = None
        self.x_shape = None
        self.x_col = None

        # now only support zero-padding
        self.pad_mode = pad

        if pad == "none" :
            self.pad = (0, 0)
        else :
            self.pad = (kernel_size[0] // 2, kernel_size[1] // 2)

    def _init_weight(self) :
        dimension = (self.out_channels, self.in_channels, self.kernel_size[0], self.kernel_size[1])

        fan_in = self.in_channels * self.kernel_size[0] * self.kernel_size[1]
        fan_out = self.out_channels * self.kernel_size[0] * self.kernel_size[1]
        if self.weight_init == "he" :
            self.weight = he_initialization_normal(dimension, fan_in)
        elif self.weight_init == "xavier" :
            self.weight = xavier_initialization_normal(dimension, fan_in+fan_out)
        else :
            raise ValueError(f"weight_init : {self.weight_init}")

        self.bias = np.zeros(self.out_channels)

    def forward(self, x) :
        # x = (N, C, H, W)
        # kernel = (Fn, Fc, Fh, Fw) = (out_channels, in_channels, kernel_size[0], kernel_size[1])
        # y = if paded : (N, OC, H, W) else : (N, OC, OH, OW)
        N, C, H, W = x.shape

        # x_pad = (N, C, H+2*pad, W+2*pad) = (N, C, H', W')
        x_pad = x
        if self.pad_mode != "none" :
            x_pad = np.pad(x, ((0, 0), (0, 0), (self.pad[0], self.pad[0]), (self.pad[1], self.pad[1])), mode=self.pad_mode)

        self.x_shape = x_pad.shape
        # x_col = (N*OH*OW, C*Fh*Fw)
        # w_reshaped = (C*Wh*Ww, out_channels)
        self.x_col = im2col(x_pad, self.kernel_size, self.stride)
        self.w_reshaped = self.weight.reshape(self.out_channels, -1).T

        # y = (N*OH*OW, out_channels)
        # self.bias = (out_channels,)
        y = np.matmul(self.x_col, self.w_reshaped) + self.bias

        OH = (x_pad.shape[2] - self.kernel_size[0]) // self.stride[0] + 1
        OW = (x_pad.shape[3] - self.kernel_size[1]) // self.stride[1] + 1

        y = y.reshape(N, OH, OW, self.out_channels)
        return y.transpose(0, 3, 1, 2)

    def backward(self, dY) :
        # dY = (N, OC, OH, OW)
        # dX = (N, C, H, W)
        # dW = (Fn, Fc, Fh, Fw)
        # db = (out_channels,)
        N, OC, OH, OW = dY.shape

        dY_reshaped = dY.reshape(N, OC, OH*OW).transpose(0, 2, 1) # (N, OH*OW, OC)
        dX_reshaped = np.matmul(dY_reshaped, self.w_reshaped.T)   # (N, OH*OW, C*Fh*Fw)

        self.x_col = self.x_col.reshape(N, OH*OW, -1)                  # (N, OH*OW, C*Fh*Fw)
        dW_reshaped = np.matmul(self.x_col.transpose(0, 2, 1), dY_reshaped).sum(axis=0) # (C*Fh*Fw, OC)
        dW_reshaped = dW_reshaped.transpose(1, 0)

        dX = col2im(dX_reshaped, self.x_shape, self.kernel_size, self.stride)
        dX = dX[:, :, self.pad[0]:self.x_shape[2]-self.pad[0], self.pad[1]:self.x_shape[3]-self.pad[1]]

        self.dW = dW_reshaped.reshape(OC, self.in_channels, self.kernel_size[0], self.kernel_size[1])
        self.db = dY.sum(axis=0)
        self.db = self.db.reshape(OC, -1).sum(axis=1)

        return dX

    def predict(self, x) :
        # x = (N, C, H, W)
        # kernel = (Fn, Fc, Fh, Fw) = (out_channels, in_channels, kernel_size[0], kernel_size[1])
        # y = if paded : (N, OC, H, W) else : (N, OC, OH, OW)
        N, C, H, W = x.shape

        # x_pad = (N, C, H+2*pad, W+2*pad) = (N, C, H', W')
        x_pad = np.pad(x, ((0, 0), (0, 0), (self.pad[0], self.pad[0]), (self.pad[1], self.pad[1])), mode=self.pad_mode)

        # x_col = (N*OH*OW, C*Fh*Fw)
        # w_reshaped = (C*Wh*Ww, out_channels)
        x_col = im2col(x_pad, self.kernel_size, self.stride)
        w_reshaped = self.weight.reshape(self.out_channels, -1).T

        # y = (N*OH*OW, out_channels)
        # self.bias = (out_channels,)
        y = np.matmul(x_col, w_reshaped) + self.bias

        OH = (x_pad.shape[2] - self.kernel_size[0]) // self.stride[0] + 1
        OW = (x_pad.shape[3] - self.kernel_size[1]) // self.stride[1] + 1

        y = y.reshape(N, OH, OW, self.out_channels)
        return y.transpose(0, 3, 1, 2)

class MaxPooling(Layer) :
    def __init__(self, kernel_size) :
        super().__init__()

        self.default_name = "MaxPooling"
        self.has_weight = False

        self.kernel_size = kernel_size
        self.stride = (self.kernel_size[0], self.kernel_size[1])

        self.arg_max = None
        self.x_shape = None

    def forward(self, x) :
        # x = (N, C, H, W)
        # y = (N, C, OH, OW)
        N, C, H, W = x.shape
        self.x_shape = x.shape

        OH = (H - self.kernel_size[0]) // self.stride[0] + 1
        OW = (W - self.kernel_size[1]) // self.stride[1] + 1

        x_col = im2col(x, self.kernel_size, self.stride)
        x_col = x_col.reshape(-1, self.kernel_size[0] * self.kernel_size[1]) # (N*OH*OW*C, Fh*Fw)

        y_col = np.max(x_col, axis=1) # (N*OH*OW*C,)
        y = y_col.reshape(N, OH, OW, C).transpose(0, 3, 1, 2)

        self.arg_max = np.argmax(x_col, axis=1)

        return y

    def backward(self, dY) :
        # dY = (N, C, OH, OW)
        # dX = (N, C, H, W)
        dY_col = dY.transpose(0, 2, 3, 1).reshape(-1) # (N*OH*OW*C)

        dX_col = np.zeros((len(self.arg_max), self.kernel_size[0]*self.kernel_size[1])) # (N*OH*OW*C, Fh*Fw)
        dX_col[np.arange(len(self.arg_max)), self.arg_max] = dY_col

        N, C, OH, OW = dY.shape
        dX_col = dX_col.reshape(N*OH*OW, -1) #(N*OH*OW, C*Fh*Fw)
        dX = col2im(dX_col, self.x_shape, self.kernel_size, self.stride)

        return dX

    def predict(self, x) :
        N, C, H, W = x.shape

        OH = (H - self.kernel_size[0]) // self.stride[0] + 1
        OW = (W - self.kernel_size[1]) // self.stride[1] + 1

        x_col = im2col(x, self.kernel_size, self.stride)
        x_col = x_col.reshape(-1, self.kernel_size[0] * self.kernel_size[1]) # (N*OH*OW*C, Fh*Fw)

        y_col = np.max(x_col, axis=1) # (N*OH*OW*C,)
        y = y_col.reshape(N, OH, OW, C).transpose(0, 3, 1, 2)

        return y

class Flatten(Layer) :
    def __init__(self) :
        super().__init__()

        self.x_shape = None

        self.default_key = "Flatten"
        self.has_weight = False

    def forward(self, x) :
        self.x_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dY) :
        return dY.reshape(self.x_shape)

    def predict(self, x) :
        return x.reshape(x.shape[0], -1)