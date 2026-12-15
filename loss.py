from function import softmax, cross_entropy_error

from abc import ABC, abstractmethod
import numpy as np

class Loss(ABC) :
    def __init__(self) :
        self.loss = 0
        self.dY = 1

    @abstractmethod
    def forward(self) :
        pass

    @abstractmethod
    def backward(self) :
        pass

class SoftmaxWithLoss(Loss) :
    def __init__(self) :
        super().__init__()
        self.loss = 0
        self.y = None
        self.t = None

    def forward(self, t, x) : # y, pred
        self.t = t
        self.y = softmax(x)
        self.loss = cross_entropy_error(self.y, self.t) / self.y.shape[0]

        return self.loss

    def backward(self) :
        batch_size = self.t.shape[0]
        dx = ((self.y - self.t) / batch_size)

        return dx