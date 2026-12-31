from core_simple import Function, Variable

def numerical_diff(f: Function, x: Variable, eps=1e-4) :
    # (f(x+h) - f(x-h)) / 2h
    x0 = Variable(x.data + eps)
    x1 = Variable(x.data - eps)

    y0 = f(x0)
    y1 = f(x1)
    return (y0.data - y1.data) / (2 * eps)

