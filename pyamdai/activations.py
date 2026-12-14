# 常用无参数激活层和 Dropout。
import random;

from .module import Module;


class _Activation(Module):
    def forward(self, engine, x):
        # 功能：保存前向输出并执行对应激活。
        # 参数：x 是输入张量。
        # 返回值：激活输出。
        self._input = x;
        result = engine.clone(x);
        self._apply(engine, result);
        self._output = result;
        return result;

    def backward(self, engine, dout):
        # 功能：复制输出梯度并应用对应导数。
        # 参数：dout 是输出梯度。
        # 返回值：输入梯度。
        result = engine.clone(dout);
        self._apply_backward(engine, result);
        return result;

    def _apply(self, engine, tensor):
        # 功能：由子类实现激活前向。
        # 参数：tensor 是待修改张量。
        # 返回值：无。
        raise NotImplementedError;

    def _apply_backward(self, engine, tensor):
        # 功能：由子类实现激活反向。
        # 参数：tensor 是待修改梯度。
        # 返回值：无。
        raise NotImplementedError;


class ReLU(_Activation):
    def _apply(self, engine, tensor):
        # 功能：执行 ReLU 前向。
        # 参数：engine 和目标张量。
        # 返回值：无。
        engine.relu(tensor);

    def _apply_backward(self, engine, tensor):
        # 功能：执行 ReLU 反向。
        # 参数：engine 和梯度张量。
        # 返回值：无。
        engine.relu_backward(self._output, tensor);


class GELU(_Activation):
    def _apply(self, engine, tensor):
        # 功能：执行 GELU 前向。
        # 参数：engine 和目标张量。
        # 返回值：无。
        engine.gelu(tensor);

    def _apply_backward(self, engine, tensor):
        # 功能：执行 GELU 反向。
        # 参数：engine 和梯度张量。
        # 返回值：无。
        engine.gelu_backward(self._input, tensor);


class Sigmoid(_Activation):
    def _apply(self, engine, tensor):
        # 功能：执行 Sigmoid 前向。
        # 参数：engine 和目标张量。
        # 返回值：无。
        engine.sigmoid(tensor);

    def _apply_backward(self, engine, tensor):
        # 功能：执行 Sigmoid 反向。
        # 参数：engine 和梯度张量。
        # 返回值：无。
        engine.sigmoid_backward(self._output, tensor);


class Tanh(_Activation):
    def _apply(self, engine, tensor):
        # 功能：执行 Tanh 前向。
        # 参数：engine 和目标张量。
        # 返回值：无。
        engine.tanh(tensor);

    def _apply_backward(self, engine, tensor):
        # 功能：执行 Tanh 反向。
        # 参数：engine 和梯度张量。
        # 返回值：无。
        engine.tanh_backward(self._output, tensor);


class Softmax(Module):
    def forward(self, engine, x):
        # 功能：对每一行执行 Softmax。
        # 参数：x 是二维输入。
        # 返回值：概率张量。
        self._output = engine.softmax_forward(x);
        return self._output;

    def backward(self, engine, dout):
        # 功能：计算 Softmax 输入梯度。
        # 参数：dout 是概率梯度。
        # 返回值：输入梯度。
        return engine.softmax_backward(self._output, dout);


class Dropout(Module):
    def __init__(self, probability=0.5, seed=0):
        # 功能：创建随机失活层。
        # 参数：probability 是丢弃概率，seed 控制可复现随机序列。
        # 返回值：Dropout 层。
        if not 0.0 <= probability < 1.0:
            raise ValueError("Dropout 概率必须在 [0, 1) 内。");
        self.probability = probability;
        self._generator = random.Random(seed);

    def forward(self, engine, x):
        # 功能：训练时按概率丢弃并缩放，评估时原样返回。
        # 参数：x 是输入张量。
        # 返回值：失活后的张量或原输入。
        if not self.training or self.probability == 0.0:
            self._mask = None;
            return x;
        scale = 1.0 / (1.0 - self.probability);
        mask = [0.0 if self._generator.random() < self.probability else scale for _ in range(x.count())];
        self._mask = engine.from_host(mask, x.rows, x.cols);
        result = engine.clone(x);
        engine.multiply(result, self._mask);
        return result;

    def backward(self, engine, dout):
        # 功能：对被保留的位置回传梯度。
        # 参数：dout 是输出梯度。
        # 返回值：输入梯度。
        if self._mask is None:
            return dout;
        result = engine.clone(dout);
        engine.multiply(result, self._mask);
        return result;
