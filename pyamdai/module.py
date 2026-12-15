"""模块基类：统一参数收集、调用约定和训练/评估模式传播。"""


class Module:
    # 显式 forward/backward 基类：不构建计算图，靠子类保存前向缓存。
    training = True
    def parameters(self):
        return []
    def forward(self, engine, *args):
        raise NotImplementedError("Module must implement 'forward'.")
    def backward(self, engine, *args):
        raise NotImplementedError("Module must implement 'backward'.")
    def __call__(self, engine, *args):
        return self.forward(engine, *args)
    def train(self, mode=True):
        # 模式要递归传给子模块，否则嵌套结构里的 Dropout 不会切换。
        self.training = mode
        for value in self.__dict__.values():
            children = value if isinstance(value, (list, tuple)) else [value]
            for child in children:
                if isinstance(child, Module):
                    child.train(mode)
        return self
    def eval(self):
        return self.train(False)
class Sequential(Module):
    # 顺序容器：前向按加入顺序，反向按相反顺序。
    def __init__(self, *layers):
        if len(layers) == 1 and isinstance(layers[0], (list, tuple)):
            layers = tuple(layers[0])
        if not all(isinstance(layer, Module) for layer in layers):
            raise TypeError("Sequential accepts only Module instances.")
        self.layers = list(layers)
    def parameters(self):
        result = []
        for layer in self.layers:
            result.extend(layer.parameters())
        return result
    def forward(self, engine, x):
        for layer in self.layers:
            x = layer.forward(engine, x)
        return x
    def backward(self, engine, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(engine, dout)
        return dout
    def append(self, layer):
        if not isinstance(layer, Module):
            raise TypeError("Sequential accepts only Module instances.")
        self.layers.append(layer)
