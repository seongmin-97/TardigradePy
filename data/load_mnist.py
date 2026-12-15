import struct
import numpy as np

MNIST_DIR = "./data/MNIST/"

def read_data(path):
    with open(path, "rb") as f:
        _, dtype, ndim = struct.unpack(">HBB", f.read(4))   # 매직넘버: 0, 타입, 차원 수
        shape = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)

def load_mnist() :
    x_train = read_data(MNIST_DIR + "train-images.idx3-ubyte")   # (60000, 28, 28) uint8
    y_train = read_data(MNIST_DIR + "train-labels.idx1-ubyte")   # (60000,)
    x_test  = read_data(MNIST_DIR + "t10k-images.idx3-ubyte")    # (10000, 28, 28)
    y_test  = read_data(MNIST_DIR + "t10k-labels.idx1-ubyte")    # (10000,)

    return (x_train, y_train), (x_test, y_test)