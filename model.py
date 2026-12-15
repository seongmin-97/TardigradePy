import numpy as np

class Model :
    def __init__(self, layer_list, loss, optimizer) :
        self.layer_list = layer_list
        self.loss_fn = loss
        self.optimizer = optimizer

        self.y = None
        self.params = dict()
        self.grad = dict()

        self._set_params()

    def forward(self, x) :
        layer_input = x
        layer_output = 0
        for layer in self.layer_list :
            layer_output = layer.forward(layer_input)
            layer_input = layer_output

        self.y = layer_output
        return layer_output

    def backward(self) :
        dY = 1
        dY = dY * self.loss_fn.backward()
        for layer in reversed(self.layer_list) :
            dX = layer.backward(dY)
            dY = dX

    def predict(self, x) :
        layer_input = x
        layer_output = 0
        for layer in self.layer_list :
            layer_output = layer.predict(layer_input)
            layer_input = layer_output

        return layer_output

    def get_loss(self, y, pred) :
        return self.loss_fn.forward(y, pred)

    def optimize(self) :
        for layer in self.layer_list :
            if not layer.has_weight :
                continue

            weight_key = layer.weight_key
            bias_key = layer.bias_key

            self.grad[weight_key], self.grad[bias_key] = layer.get_grad()

        self.optimizer.update(self.params, self.grad)

    def accuracy(self, y, pred):
        ans = np.argmax(y, axis=1)
        val = np.argmax(pred, axis=1)

        acc = np.sum(ans == val)

        return acc / len(y)

    def _set_params(self) :
        for idx, layer in enumerate(self.layer_list) :
            if not layer.has_weight :
                continue

            weight_key = layer.default_key + "_weight_" + str(idx)
            bias_key = layer.default_key + "_bias_" + str(idx)

            layer.set_weight_key(weight_key, bias_key)
            self.params[weight_key], self.params[bias_key] = layer.get_weight()
