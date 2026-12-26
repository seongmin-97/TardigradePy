from layer import Linear, Convolution, MaxPooling, Flatten
from activation import ReLU
from loss import SoftmaxWithLoss
from optimizer import SGD, AdaGrad, RMSProp, Adam
from model import Model
from dataset import MNIST

import math
from matplotlib import pyplot as plt

def set_hyperparameter() :
    hyperparameter = {
        "epoch" : 30,
        "batch_size" : 16,
    }

    return hyperparameter

def img_show(x_train, y_train, x_test, y_test, title= None) :
    fig, axes = plt.subplots(1, 2)

    axes[0].imshow(x_train.reshape(28, 28), cmap="gray")
    axes[0].set_title(f"train: {y_train}")

    axes[1].imshow(x_test.reshape(28, 28), cmap="gray")
    axes[1].set_title(f"test: {y_test}")

    plt.show()

def train(model, train_data, test_data, epoch, record_period) :
    batch_size = train_data.get_batch_size()
    data_size = len(train_data)
    total_step = math.ceil(data_size / batch_size)

    test_data_size = len(test_data)
    test_total_step = math.ceil(test_data_size / batch_size)

    result_dict = {
        "train_loss" : [],
        "train_acc" : [],
        "test_loss" : [],
        "test_acc" : [],
    }

    for ep in range(epoch) :
        # every train step log
        total_acc = 0
        total_loss = 0
        data_cnt = 0
        for step in range(total_step) :
            x_train, y_train = train_data.get_batch()

            pred = model.forward(x_train)
            loss = model.get_loss(y_train, pred)

            model.backward()
            model.optimize()

            acc = model.accuracy(y_train, pred)

            total_loss += loss * len(x_train)
            total_acc += acc * len(x_train)
            data_cnt += len(x_train)

            if step % record_period == 0 :
                print(f"\rEpoch : {ep+1} | {step}/{total_step}, train_loss={total_loss/data_cnt}, train_accuracy={total_acc/data_cnt}",
                      end="", flush=True)

        loss = 0
        acc = 0
        for step in range(test_total_step) :
            x_test, y_test = test_data.get_batch()
            pred = model.predict(x_test)

            loss += model.get_loss(y_test,pred) * len(x_test)
            acc += model.accuracy(y_test, pred) * len(x_test)

        print()
        print(f"Epoch : {ep+1} train_loss={total_loss / data_cnt}, train_accuracy={total_acc / data_cnt}, test_loss={loss / len(test_data)}, test_accuracy={acc / len(test_data)}")

        result_dict["train_loss"].append(total_loss / data_cnt)
        result_dict["train_acc"].append(total_acc / data_cnt)
        result_dict["test_loss"].append(loss / len(test_data))
        result_dict["test_acc"].append(acc / len(test_data))

    return result_dict

def draw_graph(train_val, test_val, title) :
    x = range(len(train_val))

    plt.plot(x, train_val, label="train")
    plt.plot(x, test_val, label="test")
    plt.title(title)
    plt.legend()
    plt.show()

if __name__ == '__main__' :
    hyper = set_hyperparameter()

    mnist_train = MNIST(path="", batch_size=hyper["batch_size"], shuffle=True, train=True)
    mnist_test = MNIST(path="", batch_size=hyper["batch_size"], shuffle=True, train=False)

    layer_list = [
        Convolution(1, 8, (3, 3)),  # (1 28 28)
        MaxPooling((2, 2)),         # (8 14 14)
        ReLU(),
        Convolution(8, 16, (3, 3)),
        MaxPooling((2, 2)),         # (16, 7, 7)
        ReLU(),
        Convolution(16, 8, (3, 3)),
        MaxPooling((2, 2)),         # (8, 3, 3)
        ReLU(),
        Flatten(),
        Linear(8*3*3, 10),
    ]

    loss_fn = SoftmaxWithLoss()

    sgd = SGD(1e-3)
    adagrad = AdaGrad(1e-3)
    rmsprop = RMSProp(1e-3)
    adam = Adam(1e-3)

    model = Model(layer_list, loss_fn, adam)
    result = train(model, mnist_train, mnist_test, hyper["epoch"], 30)

    draw_graph(result["train_loss"], result["test_loss"], "LOSS")
    draw_graph(result["train_acc"], result["test_acc"], "ACCURACY")