# 通用优化器与梯度裁剪，不依赖具体模型结构。
import math;


def clip_grad_norm(engine, parameters, max_norm):
    # 功能：按全局 L2 范数缩放全部参数梯度。
    # 参数：parameters 是参数列表，max_norm 是允许的最大范数。
    # 返回值：裁剪前的全局范数。
    if max_norm <= 0:
        raise ValueError("梯度裁剪范数必须大于零。");
    parameters = list(parameters);
    norm = math.sqrt(sum(engine.sum_squares(parameter.grad) for parameter in parameters));
    if norm > max_norm:
        scale = max_norm / (norm + 1e-12);
        for parameter in parameters:
            engine.scale(parameter.grad, scale);
    return norm;


class Optimizer:
    def __init__(self, parameters):
        # 功能：保存优化器管理的参数。
        # 参数：parameters 是 Parameter 可迭代对象。
        # 返回值：优化器对象。
        self._parameters = list(parameters);

    @property
    def parameters(self):
        # 功能：读取参数列表。
        # 参数：无。
        # 返回值：参数列表的副本。
        return list(self._parameters);

    def zero_grad(self, engine):
        # 功能：清空全部参数梯度。
        # 参数：engine 用于执行填充内核。
        # 返回值：无。
        for parameter in self._parameters:
            engine.fill(parameter.grad, 0.0);

    def step(self, engine, lr, step):
        # 功能：由具体优化器实现参数更新。
        # 参数：lr 是当前学习率，step 从一开始。
        # 返回值：无。
        raise NotImplementedError;


class SGD(Optimizer):
    def __init__(self, engine, parameters, momentum=0.0, weight_decay=0.0):
        # 功能：创建带动量和 L2 衰减的 SGD。
        # 参数：momentum 是动量系数，weight_decay 是 L2 系数。
        # 返回值：SGD 优化器。
        super().__init__(parameters);
        self._velocities = [engine.zeros(item.value.rows, item.value.cols) for item in self._parameters];
        self.momentum = momentum;
        self.weight_decay = weight_decay;

    def step(self, engine, lr, step):
        # 功能：更新全部参数及其速度。
        # 参数：lr 是当前学习率，step 为训练步号。
        # 返回值：无。
        for index, parameter in enumerate(self._parameters):
            engine.sgd_momentum_update(
                parameter.value, parameter.grad, self._velocities[index],
                lr, self.momentum, self.weight_decay,
            );


class Adam(Optimizer):
    def __init__(self, engine, parameters):
        # 功能：创建 Adam 优化器并分配一二阶矩。
        # 参数：engine 是张量引擎，parameters 是参数列表。
        # 返回值：Adam 优化器。
        super().__init__(parameters);
        self._moments = [engine.zeros(item.value.rows, item.value.cols) for item in self._parameters];
        self._velocities = [engine.zeros(item.value.rows, item.value.cols) for item in self._parameters];

    def step(self, engine, lr, step):
        # 功能：执行 Adam 更新。
        # 参数：lr 是当前学习率，step 从一开始。
        # 返回值：无。
        for index, parameter in enumerate(self._parameters):
            engine.adam_update(
                parameter.value, parameter.grad, self._moments[index], self._velocities[index], lr, step,
            );


class AdamW(Adam):
    def __init__(self, engine, parameters, weight_decay=0.01):
        # 功能：创建解耦权重衰减的 AdamW。
        # 参数：weight_decay 控制参数本身的衰减强度。
        # 返回值：AdamW 优化器。
        super().__init__(engine, parameters);
        self.weight_decay = weight_decay;

    def step(self, engine, lr, step):
        # 功能：执行 AdamW 更新。
        # 参数：lr 是当前学习率，step 从一开始。
        # 返回值：无。
        for index, parameter in enumerate(self._parameters):
            engine.adamw_update(
                parameter.value, parameter.grad, self._moments[index], self._velocities[index],
                lr, step, self.weight_decay,
            );
