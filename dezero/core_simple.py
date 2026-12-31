import weakref
import contextlib

import numpy as np

@contextlib.contextmanager
def using_config(name, value) :
    old_value = getattr(Config, name)
    setattr(Config, name, value)

    try :
        yield
    finally :
        setattr(Config, name, old_value)

def no_grad() :
    return using_config("enable_backprop", False)

def as_array(x) :
    if np.isscalar(x) :
        return np.array(x)
    return x

def as_variable(obj) :
    if isinstance(obj, Variable) :
        return obj
    return Variable(obj)

class Config :
    enable_backprop = True

class Variable :
    __array_priority__ = 200

    def __init__(self, data: np.ndarray, name: str=None) :
        if data is not None :
            if not isinstance(data, np.ndarray) :
                raise TypeError(f"{type(data)} is Not Available, input of Variable is np.ndarray")

        self.data: np.ndarray = data
        self.grad: np.ndarray = None

        self.creator: Function = None
        self.generation: int = 0

        self.name = name

    def set_creator(self, func: Function) :
        self.creator = func
        self.generation = func.generation + 1

    def cleargrad(self) :
        self.grad = None

    def backward(self, retain_grad: bool = False) :
        if self.grad is None :
            self.grad = np.ones_like(self.data)

        operator = []
        set_op = set()

        def add_operator(op) :
            if op not in set_op :
                set_op.add(op)
                operator.append(op)
                operator.sort(key=lambda x : x.generation)

        if self.creator is None :
            return

        add_operator(self.creator)
        while len(operator) > 0 :
            op = operator.pop()
            output_grads = [output().grad for output in op.outputs]
            input_grads = op.backward(*output_grads)

            if not isinstance(input_grads, tuple) :
                input_grads = (input_grads, )

            for i in range(len(input_grads)) :
                if op.inputs[i].grad is None :
                    op.inputs[i].grad = input_grads[i]
                else :
                    op.inputs[i].grad = op.inputs[i].grad + input_grads[i]

                if op.inputs[i].creator is not None :
                    add_operator(op.inputs[i].creator)

            if not retain_grad :
                for output in op.outputs :
                    output().grad = None

    @property
    def shape(self) :
        return self.data.shape

    @property
    def ndim(self) :
        return self.data.ndim

    @property
    def size(self) :
        return self.data.size

    @property
    def dtype(self) :
        return self.data.dtype

    def __len__(self) :
        return len(self.data)

    def __repr__(self) :
        if self.data is None :
            return "Variable(None)"

        p = str(self.data).replace("\n", "\n" + " " * 9)
        return "Variable(" + p + ")"

class Function :
    def __call__(self, *inputs: Variable) :
        inputs = [as_variable(x) for x in inputs]

        xs = [x.data for x in inputs]
        ys = self.forward(*xs)

        if not isinstance(ys, tuple) :
            ys = (ys,)


        outputs = [Variable(np.asarray(y)) for y in ys]

        if Config.enable_backprop :
            self.generation: int = max([x.generation for x in inputs])

            for output in outputs :
                output.set_creator(self)

            self.inputs: list[Variable] = inputs
            self.outputs: list[Variable] = [weakref.ref(output) for output in outputs]

        return outputs if len(outputs) > 1 else outputs[0]

    def forward(self, x: np.ndarray) :
        raise NotImplementedError()

    def backward(self, dy: np.ndarray) :
        raise NotImplementedError()

class Neg(Function) :
    def forward(self, x: np.ndarray) :
        return -x

    def backward(self, dy: np.ndarray):
        return -dy

class Add(Function) :
    def forward(self, x0: np.ndarray, x1: np.ndarray) :
        return x0 + x1

    def backward(self, dy: np.ndarray) :
        return dy, dy

class Sub(Function) :
    def forward(self, x0: np.ndarray, x1: np.ndarray) :
        return x0 - x1
    def backward(self, dy: np.ndarray) :
        return dy, -dy

class Mul(Function) :
    def forward(self, x0: np.ndarray, x1: np.ndarray) :
        return x0 * x1

    def backward(self, dy: np.ndarray):
        x0, x1 = self.inputs[0].data, self.inputs[1].data
        return dy * x1, dy * x0

class Div(Function) :
    def forward(self, x0: np.ndarray, x1: np.ndarray) :
        return x0 / x1

    def backward(self, dy: np.ndarray) :
        x0, x1 = self.inputs[0].data, self.inputs[1].data

        dx0 = dy / x1
        dx1 = dy * (-x0 / x1 ** 2)

        return dx0, dx1

class Square(Function) :
    def forward(self, x: np.ndarray) :
        return x ** 2

    def backward(self, dy: np.ndarray) :
        return dy * self.inputs[0].data * 2

class Exp(Function) :
    def forward(self, x: np.ndarray) :
        return np.exp(x)

    def backward(self, dy: np.ndarray) :
        return dy * np.exp(self.inputs[0].data)

class Pow(Function) :
    def __init__(self, c) :
        self.c = c

    def forward(self, x: np.ndarray) :
        return x ** self.c

    def backward(self, dy: np.ndarray) :
        return self.c * self.inputs[0].data ** (self.c - 1) * dy

def neg(x) :
    return Neg()(x)

def add(x0, x1) :
    x1 = as_array(x1)
    return Add()(x0, x1)

def sub(x0, x1) :
    x1 = as_array(x1)
    return Sub()(x0, x1)

def rsub(x0, x1) :
    x1 = as_array(x1)
    return Sub()(x1, x0)

def mul(x0, x1) :
    x1 = as_array(x1)
    return Mul()(x0, x1)

def div(x0, x1) :
    x1 = as_array(x1)
    return Div()(x0, x1)

def rdiv(x0, x1) :
    x1 = as_array(x1)
    return Div()(x1, x0)

def square(x) :
    return Square()(x)

def exp(x) :
    return Exp()(x)

def pow(x, c) :
    return Pow(c)(x)

def setup_variable() :
    Variable.__neg__ = neg
    Variable.__add__ = add
    Variable.__radd__ = add
    Variable.__sub__ = sub
    Variable.__rsub__ = rsub
    Variable.__mul__ = mul
    Variable.__rmul__ = mul
    Variable.__truediv__ = div
    Variable.__rtruediv__ = rdiv
    Variable.__pow__ = pow