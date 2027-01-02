from dezero.core import Variable, Function

import numpy as np

class Exp(Function) :
    def forward(self, x: np.ndarray) :
        return np.exp(x)

    def backward(self, dy: np.ndarray) :
        x = self.inputs[0]
        return dy * np.exp(x)

class Sin(Function) :
    def forward(self, x: np.ndarray) :
        return np.sin(x)

    def backward(self, dy: np.ndarray) :
        x = self.inputs[0]
        return dy * cos(x)

class Cos(Function) :
    def forward(self, x: np.ndarray) :
        return np.cos(x)

    def backward(self, dy: np.ndarray) :
        x = self.inputs[0]
        return dy * -sin(x)

class Tanh(Function) :
    def forward(self, x: np.ndarray) :
        return np.tanh(x)
    def backward(self, dy: np.ndarray) :
        return dy * (1 - self.outputs[0]() * self.outputs[0]())

def exp(x) :
    return Exp()(x)

def sin(x) :
    return Sin()(x)

def cos(x) :
    return Cos()(x)

def tanh(x) :
    return Tanh()(x)