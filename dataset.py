from data.load_mnist import load_mnist

from abc import ABC, abstractmethod
import numpy as np

class Dataset(ABC) :
    def __init__(self, path: str, batch_size: int, shuffle: bool=True, train: bool=True) :
        self.path = path
        self.train = train
        self.x, self.y = self._load_data()

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.batch_idx = 0

        if self.shuffle :
            self._shuffle()

    def __len__(self) :
        return len(self.x)

    def __getitem__(self, idx) :
        return self.x[idx], self.y[idx]

    def get_batch_size(self) :
        return self.batch_size

    def get_batch(self) :
        if self.batch_idx == 0 and self.shuffle :
            self._shuffle()

        start_idx = self.batch_idx
        end_idx = min(start_idx + self.batch_size, len(self.x))

        if end_idx >= len(self.x) :
            self.batch_idx = 0
        else :
            self.batch_idx = end_idx

        return self.x[start_idx:end_idx], self.y[start_idx:end_idx]

    def _shuffle(self) :
        idx = np.random.permutation(len(self.x))

        self.x = self.x[idx]
        self.y = self.y[idx]

    @abstractmethod
    def _load_data(self) :
        pass

class MNIST(Dataset) :
    def _load_data(self) :
        if self.train :
            (x, y), (_, __) = load_mnist()
        else :
            (_, __), (x, y) = load_mnist()

        x = np.array(x) / 255.0
        x = x[:, None]
        # x = np.array(x.reshape(x.shape[0], -1) / 255.0, dtype=np.float32)

        onehot_y = np.zeros((len(y), 10), dtype=np.float32)
        onehot_y[np.arange(len(y)), y] = 1
        return x, onehot_y
