# 通用损失函数，forward 返回标量，backward 返回对预测的梯度。


class MSELoss:
    def forward(self, engine, pred, target):
        # 功能：计算所有元素的平均平方误差。
        # 参数：pred 和 target 是同形状张量。
        # 返回值：Python 浮点损失。
        self._pred = pred;
        self._target = target;
        losses = engine.mse_forward(pred, target);
        return sum(engine.to_host(losses)) / pred.count();

    def backward(self, engine):
        # 功能：计算 MSE 对预测的梯度。
        # 参数：engine 是张量引擎。
        # 返回值：与预测同形的梯度。
        return engine.mse_backward(self._pred, self._target);


class BCELoss:
    def forward(self, engine, pred, target):
        # 功能：计算所有元素的平均二元交叉熵。
        # 参数：pred 是概率，target 是零一目标。
        # 返回值：Python 浮点损失。
        self._pred = pred;
        self._target = target;
        losses = engine.bce_forward(pred, target);
        return sum(engine.to_host(losses)) / pred.count();

    def backward(self, engine):
        # 功能：计算 BCE 对预测概率的梯度。
        # 参数：engine 是张量引擎。
        # 返回值：与预测同形的梯度。
        return engine.bce_backward(self._pred, self._target);


class CrossEntropyLoss:
    def forward(self, engine, logits, targets):
        # 功能：计算逐行分类交叉熵的平均值。
        # 参数：logits 是样本数x类别数，targets 是样本数x1 的类别编号。
        # 返回值：Python 浮点损失。
        self._probs, losses = engine.softmax_ce_forward(logits, targets);
        self._targets = targets;
        return sum(engine.to_host(losses)) / logits.rows;

    def backward(self, engine):
        # 功能：计算交叉熵对 logits 的梯度。
        # 参数：engine 是张量引擎。
        # 返回值：与 logits 同形的梯度。
        return engine.softmax_ce_backward(self._probs, self._targets);
