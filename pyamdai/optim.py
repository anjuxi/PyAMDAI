"""优化器：梯度在设备上原地更新，优化器只持有参数与状态缓冲。"""

import math


def _require_non_negative(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError(f"{name} must be a non-negative number.")


def clip_grad_norm(engine, parameters, max_norm):
    # 先算全局范数，超限时统一缩放，保持各参数梯度的相对比例。
    if isinstance(max_norm, bool) or not isinstance(max_norm, (int, float)) or max_norm <= 0:
        raise ValueError("Gradient-clip norm must be positive.")
    parameters = list(parameters)
    norm = math.sqrt(sum(engine.sum_squares(parameter.grad) for parameter in parameters))
    if norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for parameter in parameters:
            engine.scale(parameter.grad, scale)
    return norm
class Optimizer:
    # 只管参数列表与梯度清零，具体更新规则交给子类。
    def __init__(self, parameters):
        self._parameters = list(parameters)
        for parameter in self._parameters:
            if parameter.value.shape != parameter.grad.shape:
                raise ValueError("Parameter value and grad must have the same shape.")
    @property
    def parameters(self):
        return list(self._parameters)
    def zero_grad(self, engine):
        for parameter in self._parameters:
            engine.fill(parameter.grad, 0.0)
    def step(self, engine, lr, step):
        raise NotImplementedError
class SGD(Optimizer):
    # 带动量的随机梯度下降，动量缓冲与参数形状一一对应。
    def __init__(self, engine, parameters, momentum=0.0, weight_decay=0.0):
        super().__init__(parameters)
        _require_non_negative("momentum", momentum)
        _require_non_negative("weight_decay", weight_decay)
        if momentum >= 1.0:
            raise ValueError("momentum must be less than 1.")
        self._velocities = [engine.zeros(item.value.rows, item.value.cols) for item in self._parameters]
        self.momentum = momentum
        self.weight_decay = weight_decay
    def step(self, engine, lr, step):
        for index, parameter in enumerate(self._parameters):
            engine.sgd_momentum_update(
                parameter.value, parameter.grad, self._velocities[index],
                lr, self.momentum, self.weight_decay,
            )
class Adam(Optimizer):
    # 一阶矩和二阶矩各占一块缓冲，偏差校正由内核按 step 现算。
    def __init__(self, engine, parameters):
        super().__init__(parameters)
        self._moments = [engine.zeros(item.value.rows, item.value.cols) for item in self._parameters]
        self._velocities = [engine.zeros(item.value.rows, item.value.cols) for item in self._parameters]
    def step(self, engine, lr, step):
        for index, parameter in enumerate(self._parameters):
            engine.adam_update(
                parameter.value, parameter.grad, self._moments[index], self._velocities[index], lr, step,
            )
class AdamW(Adam):
    # 权重衰减与自适应步长解耦，继承 Adam 的矩缓冲只换更新内核。
    def __init__(self, engine, parameters, weight_decay=0.01):
        super().__init__(engine, parameters)
        _require_non_negative("weight_decay", weight_decay)
        self.weight_decay = weight_decay
    def step(self, engine, lr, step):
        for index, parameter in enumerate(self._parameters):
            engine.adamw_update(
                parameter.value, parameter.grad, self._moments[index], self._velocities[index],
                lr, step, self.weight_decay,
            )
