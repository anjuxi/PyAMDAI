# 通用模块协议与顺序容器，用来组合任意前向和反向计算图。


class Module:
    training = True;

    def parameters(self):
        # 功能：返回模块中的可训练参数。
        # 参数：无。
        # 返回值：默认空列表，含参数的模块自行覆盖。
        return [];

    def forward(self, engine, *args):
        # 功能：定义模块前向传播。
        # 参数：engine 是张量引擎，其余参数由子类决定。
        # 返回值：由子类决定。
        raise NotImplementedError("模块需要实现 forward。");

    def backward(self, engine, *args):
        # 功能：定义模块反向传播。
        # 参数：engine 是张量引擎，其余参数由子类决定。
        # 返回值：由子类决定。
        raise NotImplementedError("模块需要实现 backward。");

    def __call__(self, engine, *args):
        # 功能：让模块实例可以像函数一样调用。
        # 参数：engine 和 forward 的位置参数。
        # 返回值：forward 的结果。
        return self.forward(engine, *args);

    def train(self, mode=True):
        # 功能：切换当前模块及子模块的训练或评估状态。
        # 参数：mode 为真表示训练，为假表示评估。
        # 返回值：当前模块，便于链式调用。
        self.training = mode;
        for value in self.__dict__.values():
            children = value if isinstance(value, (list, tuple)) else [value];
            for child in children:
                if isinstance(child, Module):
                    child.train(mode);
        return self;

    def eval(self):
        # 功能：切换到评估状态。
        # 参数：无。
        # 返回值：当前模块。
        return self.train(False);


class Sequential(Module):
    def __init__(self, *layers):
        # 功能：按给定顺序组合多个模块。
        # 参数：layers 可以直接展开，也可以传入一个列表或元组。
        # 返回值：顺序容器。
        if len(layers) == 1 and isinstance(layers[0], (list, tuple)):
            layers = tuple(layers[0]);
        if not all(isinstance(layer, Module) for layer in layers):
            raise TypeError("Sequential 只能组合 Module 实例。");
        self.layers = list(layers);

    def parameters(self):
        # 功能：按层顺序收集全部参数。
        # 参数：无。
        # 返回值：参数列表。
        result = [];
        for layer in self.layers:
            result.extend(layer.parameters());
        return result;

    def forward(self, engine, x):
        # 功能：依次执行所有子层。
        # 参数：x 是输入张量。
        # 返回值：最后一层输出。
        for layer in self.layers:
            x = layer.forward(engine, x);
        return x;

    def backward(self, engine, dout):
        # 功能：按相反顺序执行所有子层的反向传播。
        # 参数：dout 是最后一层输出梯度。
        # 返回值：容器输入梯度。
        for layer in reversed(self.layers):
            dout = layer.backward(engine, dout);
        return dout;

    def append(self, layer):
        # 功能：在末尾添加一个模块。
        # 参数：layer 必须是 Module 实例。
        # 返回值：无。
        if not isinstance(layer, Module):
            raise TypeError("Sequential 只能添加 Module 实例。");
        self.layers.append(layer);
