from layer import Layer
from function import sigmoid

import numpy as np

class ReLU(Layer) :
    def __init__(self) :
        super().__init__()

        self.mask = None
        self.default_name = "ReLU"

    def forward(self, x) :
        self.mask = x > 0
        return np.where(self.mask, x, 0)

    def backward(self, dY) :
        return np.where(self.mask, dY, 0)

class Sigmoid(Layer) :
    def __init__(self) :
        super().__init__()

        self.y = 0
        self.default_name = "Sigmoid"

    def forward(self, x) :
        self.y = sigmoid(x)
        return self.y

    def backward(self, dY) :
        dX = dY * self.y * (1.0 - self.y)
        return dX
