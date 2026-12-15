"""激活层：前向原地计算，反向读取前向缓存。"""

import random
from .module import Module
class _Activation(Module):
    # 统一保存输入与输出；反向直接复用缓存，不必重算前向。
    def forward(self, engine, x):
        self._input = x
        result = engine.clone(x)
        self._apply(engine, result)
        self._output = result
        return result
    def backward(self, engine, dout):
        result = engine.clone(dout)
        self._apply_backward(engine, result)
        return result
    def _apply(self, engine, tensor):
        raise NotImplementedError
    def _apply_backward(self, engine, tensor):
        raise NotImplementedError
class ReLU(_Activation):
    # 导数是阶跃，用前向输出判断哪些位置被置零。
    def _apply(self, engine, tensor):
        engine.relu(tensor)
    def _apply_backward(self, engine, tensor):
        engine.relu_backward(self._output, tensor)
class GELU(_Activation):
    # GELU 的导数要用到激活前的原始输入，所以保存 _input 而不是 _output。
    def _apply(self, engine, tensor):
        engine.gelu(tensor)
    def _apply_backward(self, engine, tensor):
        engine.gelu_backward(self._input, tensor)
class Sigmoid(_Activation):
    # 导数是 y * (1 - y)，拿前向输出就够了。
    def _apply(self, engine, tensor):
        engine.sigmoid(tensor)
    def _apply_backward(self, engine, tensor):
        engine.sigmoid_backward(self._output, tensor)
class Tanh(_Activation):
    # 导数是 1 - y²，与 Sigmoid 一样只用前向输出。
    def _apply(self, engine, tensor):
        engine.tanh(tensor)
    def _apply_backward(self, engine, tensor):
        engine.tanh_backward(self._output, tensor)
class Softmax(Module):
    # 按行归一化成概率，反向沿用带掩码的 softmax 导数内核。
    def forward(self, engine, x):
        self._output = engine.softmax_forward(x)
        return self._output
    def backward(self, engine, dout):
        return engine.softmax_backward(self._output, dout)
class Dropout(Module):
    # 训练时按比例置零并放大剩余值，推理时原样返回。
    def __init__(self, probability=0.5, seed=0):
        if not 0.0 <= probability < 1.0:
            raise ValueError("Dropout probability must be in [0, 1).")
        self.probability = probability
        self._generator = random.Random(seed)
    def forward(self, engine, x):
        # 掩码要留到反向复用，否则训练时的随机结构对不上。
        if not self.training or self.probability == 0.0:
            self._mask = None
            return x
        scale = 1.0 / (1.0 - self.probability)
        mask = [0.0 if self._generator.random() < self.probability else scale for _ in range(x.count())]
        self._mask = engine.from_host(mask, x.rows, x.cols)
        result = engine.clone(x)
        engine.multiply(result, self._mask)
        return result
    def backward(self, engine, dout):
        if self._mask is None:
            return dout
        result = engine.clone(dout)
        engine.multiply(result, self._mask)
        return result
