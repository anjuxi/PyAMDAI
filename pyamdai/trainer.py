"""训练器：把梯度清零、学习率调度、裁剪和优化器更新串在一起。"""

import math
from .optim import Adam, clip_grad_norm
class Trainer:
    # 缺省用 Adam；传入优化器时必须和参数列表一致，避免更新错对象。
    def __init__(self, engine, parameters=None, lr=1.5e-3, warmup_steps=100, optimizer=None, grad_clip=None):
        if optimizer is None:
            if parameters is None:
                raise ValueError("A parameter list is required when no optimizer is given.")
            optimizer = Adam(engine, parameters)
        elif parameters is not None and list(parameters) != optimizer.parameters:
            raise ValueError("Trainer and optimizer manage different parameters.")
        if isinstance(lr, bool) or not isinstance(lr, (int, float)) or lr <= 0:
            raise ValueError("Learning rate must be positive.")
        if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int) or warmup_steps < 0:
            raise ValueError("warmup_steps must be a non-negative int.")
        if grad_clip is not None and (
            isinstance(grad_clip, bool) or not isinstance(grad_clip, (int, float)) or grad_clip <= 0
        ):
            raise ValueError("grad_clip must be positive when provided.")
        self.optimizer = optimizer
        self.lr = lr
        self.warmup_steps = max(1, warmup_steps)
        self.grad_clip = grad_clip
    def zero_grad(self, engine):
        self.optimizer.zero_grad(engine)
    def current_lr(self, step, total_steps):
        # 先线性预热再余弦退火，避免训练初期步长过大把模型带偏。
        for name, value in (("step", step), ("total_steps", total_steps)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive int.")
        warmup = min(1.0, step / self.warmup_steps)
        decay_steps = max(1, total_steps - self.warmup_steps)
        progress = min(1.0, max(0.0, (step - self.warmup_steps) / decay_steps))
        cosine = 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))
        return self.lr * warmup * cosine
    def update(self, engine, step, total_steps):
        # 裁剪放在更新前，且整步结束后同步一次即可。
        if self.grad_clip is not None:
            clip_grad_norm(engine, self.optimizer.parameters, self.grad_clip)
        self.optimizer.step(engine, self.current_lr(step, total_steps), step)
        engine.finish()
