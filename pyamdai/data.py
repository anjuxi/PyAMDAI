# 与设备无关的数据集协议和主机数据批处理。
import random;


class Dataset:
    def __len__(self):
        # 功能：返回数据集样本数。
        # 参数：无。
        # 返回值：样本数，由子类实现。
        raise NotImplementedError;

    def __getitem__(self, index):
        # 功能：按位置读取样本。
        # 参数：index 是样本下标。
        # 返回值：由子类定义的样本。
        raise NotImplementedError;


class TensorDataset(Dataset):
    def __init__(self, *arrays):
        # 功能：把多个等长主机序列组合成数据集。
        # 参数：arrays 可以是特征、目标等任意等长序列。
        # 返回值：数据集对象。
        if not arrays:
            raise ValueError("TensorDataset 至少需要一个数据序列。");
        if len({len(array) for array in arrays}) != 1:
            raise ValueError("TensorDataset 的所有序列必须等长。");
        self.arrays = arrays;

    def __len__(self):
        # 功能：返回样本数。
        # 参数：无。
        # 返回值：第一个序列的长度。
        return len(self.arrays[0]);

    def __getitem__(self, index):
        # 功能：读取同一样本位置的各字段。
        # 参数：index 是样本下标。
        # 返回值：字段组成的元组。
        return tuple(array[index] for array in self.arrays);


class DataLoader:
    def __init__(self, dataset, batch_size, shuffle=False, seed=0, drop_last=False):
        # 功能：创建可重复迭代的数据加载器。
        # 参数：batch_size 是批大小，shuffle 控制每轮乱序，drop_last 控制是否舍弃尾批。
        # 返回值：数据加载器。
        if batch_size <= 0:
            raise ValueError("批大小必须大于零。");
        self.dataset = dataset;
        self.batch_size = batch_size;
        self.shuffle = shuffle;
        self.seed = seed;
        self.drop_last = drop_last;
        self._epoch = 0;

    def __len__(self):
        # 功能：计算每轮批次数。
        # 参数：无。
        # 返回值：根据 drop_last 向下或向上取整的批次数。
        if self.drop_last:
            return len(self.dataset) // self.batch_size;
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size;

    def __iter__(self):
        # 功能：按批产出样本，字段序列会自动按位置组成批数据。
        # 参数：无。
        # 返回值：批次迭代器。
        indices = list(range(len(self.dataset)));
        if self.shuffle:
            random.Random(self.seed + self._epoch).shuffle(indices);
        self._epoch += 1;
        for start in range(0, len(indices), self.batch_size):
            selected = indices[start:start + self.batch_size];
            if self.drop_last and len(selected) < self.batch_size:
                break;
            batch = [self.dataset[index] for index in selected];
            if isinstance(batch[0], tuple):
                yield tuple([sample[field] for sample in batch] for field in range(len(batch[0])));
            else:
                yield batch;
