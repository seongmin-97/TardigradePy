from abc import ABC, abstractmethod
import numpy as np

class Optimizer(ABC) :
    def __init__(self, learning_rate) :
        self.learning_rate = learning_rate
        return

    @abstractmethod
    def update(self, params, grad) :
        pass


class SGD(Optimizer) :
    def __init__(self, learning_rate) :
        super().__init__(learning_rate)

    def update(self, params, grad) :
        if params is None or grad is None :
            return

        for key in params :
            params[key] -= self.learning_rate * grad[key]

class AdaGrad(Optimizer) :
    def __init__(self, learning_rate, eps=1e-8):
        super().__init__(learning_rate)

        self.eps = eps
        self.h = dict()

    def update(self, params, grad) :
        if params is None or grad is None :
            return

        for key in params :
            if key not in self.h :
                self.h[key] = np.zeros_like(params[key])

            self.h[key] += grad[key] * grad[key]
            params[key] -= self.learning_rate * 1.0 / (np.sqrt(self.h[key]) + self.eps) * grad[key]

class RMSProp(Optimizer) :
    def __init__(self, learning_rate, alpha=0.9, eps=1e-8) :
        super().__init__(learning_rate)

        self.alpha = alpha
        self.eps = eps

        self.h = dict()

    def update(self, params, grad) :
        if params is None or grad is None :
            return

        for key in params :
            if key not in self.h :
                self.h[key] = np.zeros_like(params[key])

            self.h[key] *= self.alpha
            self.h[key] += (1 - self.alpha) * grad[key] * grad[key]

            params[key] -= self.learning_rate * 1.0 / (np.sqrt(self.h[key]) + self.eps) * grad[key]

class Adam(Optimizer) :
    def __init__(self, learning_rate, alpha1=0.9, alpha2=0.999, eps=1e-8) :
        super().__init__(learning_rate)

        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.eps = eps

        self.v = dict()
        self.h = dict()

        self.t = 1

    def update(self, params, grad) :
        if params is None or grad is None :
            return

        for key in params :
            if key not in self.v :
                self.v[key] = np.zeros_like(params[key])

            if key not in self.h :
                self.h[key] = np.zeros_like(params[key])

            self.v[key] *= self.alpha1
            self.v[key] += (1.0 - self.alpha1) * grad[key]
            v = self.v[key] / (1.0 - self.alpha1 ** self.t)

            self.h[key] *= self.alpha2
            self.h[key] += (1.0 - self.alpha2) * grad[key] * grad[key]
            h = self.h[key] / (1.0 - self.alpha2 ** self.t)

            params[key] -= self.learning_rate * v / (np.sqrt(h) + self.eps)

        self.t += 1