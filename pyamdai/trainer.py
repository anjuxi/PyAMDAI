# 通用训练器：统一管理梯度、学习率调度、梯度裁剪和优化器更新。
import math;

from .optim import Adam, clip_grad_norm;


class Trainer:
    def __init__(self, engine, parameters=None, lr=1.5e-3, warmup_steps=100, optimizer=None, grad_clip=None):
        # 功能：创建与模型结构无关的训练器。
        # 参数：parameters 是参数列表，optimizer 可传入自定义优化器，grad_clip 是可选梯度范数上限。
        # 返回值：训练器对象。
        if optimizer is None:
            if parameters is None:
                raise ValueError("未提供优化器时必须给出参数列表。");
            optimizer = Adam(engine, parameters);
        elif parameters is not None and list(parameters) != optimizer.parameters:
            raise ValueError("Trainer 与优化器管理的参数不一致。");
        self.optimizer = optimizer;
        self.lr = lr;
        self.warmup_steps = max(1, warmup_steps);
        self.grad_clip = grad_clip;

    def zero_grad(self, engine):
        # 功能：清空全部参数梯度。
        # 参数：engine 用于执行填充内核。
        # 返回值：无。
        self.optimizer.zero_grad(engine);

    def current_lr(self, step, total_steps):
        # 功能：计算预热加余弦退火学习率。
        # 参数：step 和 total_steps 都从训练循环传入。
        # 返回值：当前步学习率。
        warmup = min(1.0, step / self.warmup_steps);
        decay_steps = max(1, total_steps - self.warmup_steps);
        progress = min(1.0, max(0.0, (step - self.warmup_steps) / decay_steps));
        cosine = 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress));
        return self.lr * warmup * cosine;

    def update(self, engine, step, total_steps):
        # 功能：按需裁剪梯度，再使用优化器更新参数。
        # 参数：step 从 1 开始，total_steps 用于学习率退火。
        # 返回值：无。
        if self.grad_clip is not None:
            clip_grad_norm(engine, self.optimizer.parameters, self.grad_clip);
        self.optimizer.step(engine, self.current_lr(step, total_steps), step);
        engine.finish();
