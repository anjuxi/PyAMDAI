"""数据集与批处理：只处理主机侧序列，不接触显存。"""

import random
class Dataset:
    # 最小数据集契约：知道长度，也能按下标取样本。
    def __len__(self):
        raise NotImplementedError
    def __getitem__(self, index):
        raise NotImplementedError
class TensorDataset(Dataset):
    # 把多条等长序列按样本位置对齐，取第 i 条得到元组。
    def __init__(self, *arrays):
        if not arrays:
            raise ValueError("TensorDataset needs at least one data sequence.")
        if len({len(array) for array in arrays}) != 1:
            raise ValueError("TensorDataset sequences must have equal length.")
        self.arrays = arrays
    def __len__(self):
        return len(self.arrays[0])
    def __getitem__(self, index):
        return tuple(array[index] for array in self.arrays)
class DataLoader:
    # 按批次切分数据集，轮次和种子共同决定乱序结果。
    def __init__(self, dataset, batch_size, shuffle=False, seed=0, drop_last=False):
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("Batch size must be a positive int.")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self._epoch = 0
    def __len__(self):
        if self.drop_last:
            return len(self.dataset) // self.batch_size
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size
    def __iter__(self):
        # 每次迭代换一个 epoch 种子，乱序才不会每轮重复。
        indices = list(range(len(self.dataset)))
        if not indices:
            return
        if self.shuffle:
            random.Random(self.seed + self._epoch).shuffle(indices)
        self._epoch += 1
        for start in range(0, len(indices), self.batch_size):
            selected = indices[start:start + self.batch_size]
            if self.drop_last and len(selected) < self.batch_size:
                break
            batch = [self.dataset[index] for index in selected]
            if isinstance(batch[0], tuple):
                yield tuple([sample[field] for sample in batch] for field in range(len(batch[0])))
            else:
                yield batch
