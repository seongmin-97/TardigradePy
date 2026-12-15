from abc import ABC, abstractmethod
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
        return None

    def get_grad(self):
        return None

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

        self.bias = np.zeros(self.output_dim)

    def forward(self, x) :
        # input = batch * input_dim, weight = input_dim * output_dim, bias = (output_dim,)
        self.x = x
        output = np.dot(x, self.weight) + self.bias

        return output

    def backward(self, dY) :
        self.dW = np.dot(self.x.T, dY)
        self.db = np.sum(dY, axis=0)

        return np.dot(dY, self.weight.T)

    def get_weight(self) :
        return self.weight, self.bias

    def get_grad(self) :
        return self.dW, self.db

    def predict(self, x) :
        return np.dot(x, self.weight) + self.bias