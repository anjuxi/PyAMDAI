"""损失函数：前向回一个标量，反向返回对预测的梯度。"""


class MSELoss:
    # 均方误差，前向和反向都在设备端算，只有标量下载到主机。
    def forward(self, engine, pred, target):
        self._pred = pred
        self._target = target
        losses = engine.mse_forward(pred, target)
        return sum(engine.to_host(losses)) / pred.count()
    def backward(self, engine):
        return engine.mse_backward(self._pred, self._target)
class BCELoss:
    # 二元交叉熵，输入必须是已经过 Sigmoid 的概率。
    def forward(self, engine, pred, target):
        self._pred = pred
        self._target = target
        losses = engine.bce_forward(pred, target)
        return sum(engine.to_host(losses)) / pred.count()
    def backward(self, engine):
        return engine.bce_backward(self._pred, self._target)
class CrossEntropyLoss:
    # softmax 与交叉熵合并计算，反向直接得到 dlogits，数值上更稳。
    def forward(self, engine, logits, targets):
        self._probs, losses = engine.softmax_ce_forward(logits, targets)
        self._targets = targets
        return sum(engine.to_host(losses)) / logits.rows
    def backward(self, engine):
        return engine.softmax_ce_backward(self._probs, self._targets)
