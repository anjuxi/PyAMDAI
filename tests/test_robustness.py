"""框架层参数与边界校验：不初始化显卡，全部在主机侧拦截。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyamdai import CausalSelfAttention, DataLoader, Embedding, LayerNorm, Linear
from pyamdai import Parameter, SGD, AdamW, Trainer, accuracy, confusion_matrix
from pyamdai.optim import Optimizer
from pyamdai.tensor import Engine


class StubTensor:
    def __init__(self, rows, cols):
        self.rows = rows
        self.cols = cols

    @property
    def shape(self):
        return self.rows, self.cols

    def count(self):
        return self.rows * self.cols


class StubEngine:
    def from_host(self, values, rows, cols):
        return StubTensor(rows, cols)

    def zeros(self, rows, cols):
        return StubTensor(rows, cols)


class DummyOptimizer:
    def __init__(self, parameters):
        self._parameters = list(parameters)

    @property
    def parameters(self):
        return list(self._parameters)

    def zero_grad(self, engine):
        pass

    def step(self, engine, lr, step):
        pass


class RobustnessTests(unittest.TestCase):
    def setUp(self):
        self.engine = StubEngine()

    def test_engine_allocate_and_rect_validation(self):
        bare = Engine.__new__(Engine)
        with self.assertRaises(ValueError):
            bare._allocate(0, 4)
        with self.assertRaises(TypeError):
            bare._allocate(2.5, 4)
        src = StubTensor(4, 4)
        dst = StubTensor(4, 4)
        with self.assertRaises(ValueError):
            bare.copy_rect(src, -1, 0, dst, 0, 0, 2, 2)
        with self.assertRaises(ValueError):
            bare.accum_rect(src, dst, 3, 0, 2, 2)

    def test_layer_config_validation(self):
        for build in (
            lambda: Linear(self.engine, 0, 4),
            lambda: LayerNorm(self.engine, 0),
            lambda: Embedding(self.engine, 0, 4),
            lambda: CausalSelfAttention(self.engine, 4, 8, 3),
        ):
            with self.assertRaises(ValueError):
                build()

    def test_optimizer_validation(self):
        parameter = Parameter(StubTensor(2, 2), StubTensor(2, 2))
        with self.assertRaises(ValueError):
            SGD(self.engine, [parameter], momentum=1.0)
        with self.assertRaises(ValueError):
            AdamW(self.engine, [parameter], weight_decay=-1.0)
        mismatched = Parameter(StubTensor(2, 2), StubTensor(2, 3))
        with self.assertRaises(ValueError):
            Optimizer([mismatched])

    def test_trainer_validation(self):
        parameter = Parameter(StubTensor(2, 2), StubTensor(2, 2))
        optimizer = DummyOptimizer([parameter])
        for kwargs in ({"lr": 0}, {"warmup_steps": -1}, {"grad_clip": 0}):
            with self.assertRaises(ValueError):
                Trainer(self.engine, optimizer=optimizer, **kwargs)
        with self.assertRaises(ValueError):
            Trainer(self.engine, optimizer=optimizer).current_lr(0, 10)

    def test_data_and_metrics_validation(self):
        self.assertEqual(list(DataLoader([], batch_size=2)), [])
        with self.assertRaises(ValueError):
            accuracy([[]], [0])
        with self.assertRaises(ValueError):
            confusion_matrix([0], [0], num_classes=0)


if __name__ == "__main__":
    unittest.main()
