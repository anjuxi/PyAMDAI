# PyAMDAI 使用教程

PyAMDAI 是一个纯 Python AI 开发框架。它通过 PyAMDC 后端调用 OpenCL，把张量计算、反向传播和参数更新放到本机 AMD 显卡上执行。框架本身不包含语料、字符词表或某个固定模型；具体 AI 项目放在与框架同级的 `demo` 目录，不随框架发布。

本教程从环境准备开始，依次介绍张量、网络层、损失函数、训练器、数据加载、评估、参数保存和 Transformer 示例。

## 1. 框架能做什么

PyAMDAI 当前提供以下能力：

- 二维 FP32 显存张量和主机数据互传。
- 矩阵乘法、转置矩阵乘法、逐元素运算和矩形区域操作。
- 线性层、层归一化、嵌入层、多头因果注意力和 Transformer 块。
- ReLU、GELU、Sigmoid、Tanh、Softmax 和 Dropout。
- 均方误差、二元交叉熵和分类交叉熵。
- SGD、Adam、AdamW、梯度裁剪和学习率调度。
- `Module`、`Sequential` 和自定义前向/反向模块。
- 数据集、批处理、乱序、评估指标和通用参数保存。

计算关系如下：

```mermaid
flowchart TD
    A[你的 AI 项目] --> B[Module / Sequential]
    B --> C[网络层与损失函数]
    C --> D[Tensor / Engine]
    D --> E[OpenCL 内核]
    E --> F[PyAMDC]
    F --> G[本机 AMD 显卡]
```

需要注意：当前版本采用显式 `forward()` 和 `backward()`，不是自动微分框架。每层会保存最近一次前向传播需要的缓存，因此应先完成一次前向，再立即执行对应的反向。

## 2. 环境准备

### 2.1 安装

- Windows。
- 支持 OpenCL 的 AMD 显卡及驱动。
- Python 3.9 或更高版本，当前测试环境为 Python 3.11.9。
- PyAMDC 后端，安装时自动带入。

```powershell
pip install pyamdai
```

框架不需要 NumPy、PyTorch 或其他第三方 Python 包。

### 2.2 检查后端

先列出本机显卡，再初始化编号 0 的引擎：

```powershell
python -c "from pyamdai import Engine; print(Engine.list_devices()); engine = Engine(0); print(engine.info.设备名); engine.close()"
```

如果能够打印显卡名称，说明 PyAMDC、OpenCL 和显卡均已接通。

## 3. 十分钟跑通一个分类模型

下面建立一个 `4 -> 16 -> 3` 的分类网络。示例只有两条样本，目的是展示完整 API 调用顺序。

```python
from pyamdai import AdamW, CrossEntropyLoss, Engine, Linear, ReLU, Sequential, Trainer;

with Engine(0) as engine:
    model = Sequential(
        Linear(engine, 4, 16, seed=1),
        ReLU(),
        Linear(engine, 16, 3, seed=2),
    );
    loss_fn = CrossEntropyLoss();
    optimizer = AdamW(engine, model.parameters(), weight_decay=0.01);
    trainer = Trainer(
        engine,
        optimizer=optimizer,
        lr=1e-3,
        warmup_steps=10,
        grad_clip=1.0,
    );

    features = [
        0.1, 0.2, 0.3, 0.4,
        0.5, 0.4, 0.3, 0.2,
    ];
    targets = [1.0, 2.0];
    x = engine.from_host(features, 2, 4);
    y = engine.from_host(targets, 2, 1);

    for step in range(1, 101):
        trainer.zero_grad(engine);
        logits = model(engine, x);
        loss = loss_fn.forward(engine, logits, y);
        dlogits = loss_fn.backward(engine);
        model.backward(engine, dlogits);
        trainer.update(engine, step, 100);

    print(f"最后一步损失：{loss:.6f}！");
```

训练顺序固定为：

1. 清空梯度。
2. 前向计算输出。
3. 计算损失。
4. 计算损失对输出的梯度。
5. 逐层反向传播。
6. 更新参数。

## 4. 张量与引擎

### 4.1 创建张量

`Tensor` 是二维行主序 FP32 张量，数据保存在显存中。

```python
from pyamdai import Engine;

engine = Engine();
a = engine.from_host([1, 2, 3, 4, 5, 6], 2, 3);
b = engine.zeros(3, 2);
print(a.shape);
print(a.count());
engine.close();
```

常用创建和读写接口：

| 接口 | 作用 |
| --- | --- |
| `engine.zeros(rows, cols)` | 创建全零显存张量 |
| `engine.from_host(values, rows, cols)` | 从主机列表创建张量 |
| `engine.to_host(tensor)` | 阻塞下载为 Python 浮点列表 |
| `engine.clone(tensor)` | 在显存内复制张量 |
| `engine.fill(tensor, value)` | 填充固定值 |
| `tensor.shape` | 返回 `(rows, cols)` |
| `tensor.count()` | 返回元素总数 |

`from_host()` 要求数据长度严格等于 `rows * cols`。

### 4.2 矩阵乘法

```python
c = engine.matmul(a, b);       # A @ B
at_c = engine.matmul_tn(a, c);  # A^T @ C
ab_t = engine.matmul_nt(a, a);  # A @ A^T
```

形状约定：

| 接口 | 输入 | 输出 |
| --- | --- | --- |
| `matmul(a, b)` | `a: M x K`，`b: K x N` | `M x N` |
| `matmul_tn(a, b)` | `a: K x M`，`b: K x N` | `M x N` |
| `matmul_nt(a, b)` | `a: M x K`，`b: N x K` | `M x N` |

### 4.3 逐元素和区域操作

```python
engine.axpy(a, b, 0.5);       # a += 0.5 * b
engine.scale(a, 0.1);         # a *= 0.1
engine.multiply(a, b);        # a *= b，逐元素
engine.add_bias(a, bias);     # 每行加同一个偏置
engine.copy_rect(src, 0, 0, dst, 0, 0, 2, 3);
engine.accum_rect(src, dst, 0, 0, 2, 3);
norm_part = engine.sum_squares(a);
```

`to_host()` 会等待相关计算完成并产生主机往返。训练循环中应减少不必要的逐张量下载。

## 5. 网络层与组网

### 5.1 内置层

| 层 | 用途 |
| --- | --- |
| `Linear` | 全连接变换 |
| `LayerNorm` | 按行层归一化 |
| `Embedding` | 离散编号查嵌入表 |
| `CausalSelfAttention` | 多头因果自注意力 |
| `TransformerBlock` | 注意力、前馈和双残差块 |
| `ReLU` / `GELU` | 非线性激活 |
| `Sigmoid` / `Tanh` | 概率或双曲正切激活 |
| `Softmax` | 按行转换为概率 |
| `Dropout` | 训练时随机失活 |

### 5.2 Sequential

顺序模型可以直接组合：

```python
from pyamdai import Dropout, Linear, ReLU, Sequential, Tanh;

model = Sequential(
    Linear(engine, 20, 64),
    ReLU(),
    Dropout(0.2, seed=7),
    Linear(engine, 64, 8),
    Tanh(),
);
```

也可以使用列表：

```python
model = Sequential([
    Linear(engine, 20, 64),
    ReLU(),
    Linear(engine, 64, 8),
]);
```

`model.parameters()` 会按层顺序返回全部参数，`model.backward()` 会按相反顺序传播梯度。

### 5.3 自定义 Module

当模型不是简单直线结构时，继承 `Module`：

```python
from pyamdai import GELU, Linear, Module;


class CustomMLP(Module):
    def __init__(self, engine):
        self.hidden = Linear(engine, 4, 16, seed=1);
        self.activation = GELU();
        self.output = Linear(engine, 16, 2, seed=2);

    def parameters(self):
        return self.hidden.parameters() + self.output.parameters();

    def forward(self, engine, x):
        x = self.hidden.forward(engine, x);
        x = self.activation.forward(engine, x);
        return self.output.forward(engine, x);

    def backward(self, engine, dout):
        dout = self.output.backward(engine, dout);
        dout = self.activation.backward(engine, dout);
        return self.hidden.backward(engine, dout);
```

自定义模块需要保证：

- `parameters()` 返回所有可训练参数，且顺序稳定。
- `forward()` 保存反向需要的中间结果。
- `backward()` 累加参数梯度，并返回输入梯度。

### 5.4 嵌入层

```python
from pyamdai import Embedding;

embedding = Embedding(engine, num_embeddings=100, dim=16, seed=1);
indices = engine.from_host([1.0, 5.0, 7.0], 1, 3);
output = embedding(engine, indices);  # 形状为 1 x 48。
dout = engine.from_host([0.01] * 48, 1, 48);
embedding.backward(engine, dout);
```

离散编号没有浮点梯度，因此 `Embedding.backward()` 返回 `None`，通常把嵌入层放在模型的输入端。

### 5.5 Transformer 块

```python
from pyamdai import TransformerBlock;

block = TransformerBlock(
    engine,
    context=16,
    dim=64,
    heads=4,
    hidden=256,
    seed=1,
);
x = engine.from_host([0.01] * (16 * 64), 16, 64);
output = block(engine, x);
dout = engine.from_host([0.001] * (16 * 64), 16, 64);
dx = block.backward(engine, dout);
```

`dim` 必须能被 `heads` 整除。因果注意力会阻止每个位置访问未来位置。

## 6. 损失函数

### 6.1 回归：MSELoss

```python
from pyamdai import MSELoss;

loss_fn = MSELoss();
loss = loss_fn.forward(engine, prediction, target);
dpred = loss_fn.backward(engine);
```

损失是所有元素的平均平方误差。

### 6.2 二分类：BCELoss

```python
from pyamdai import BCELoss, Sigmoid;

probability = Sigmoid().forward(engine, logits);
loss_fn = BCELoss();
loss = loss_fn.forward(engine, probability, target);
dprobability = loss_fn.backward(engine);
```

`BCELoss` 的输入是概率，不是未经过 Sigmoid 的 logits。

### 6.3 多分类：CrossEntropyLoss

```python
from pyamdai import CrossEntropyLoss;

loss_fn = CrossEntropyLoss();
loss = loss_fn.forward(engine, logits, class_ids);
dlogits = loss_fn.backward(engine);
```

`logits` 的形状是 `样本数 x 类别数`，`class_ids` 是 `样本数 x 1` 的浮点张量，元素值表示类别编号。

## 7. 优化器与 Trainer

### 7.1 优化器选择

```python
from pyamdai import SGD, Adam, AdamW;

sgd = SGD(engine, model.parameters(), momentum=0.9, weight_decay=1e-4);
adam = Adam(engine, model.parameters());
adamw = AdamW(engine, model.parameters(), weight_decay=0.01);
```

| 优化器 | 适用情况 |
| --- | --- |
| `SGD` | 需要简单、直接的动量梯度下降 |
| `Adam` | 一般训练的默认选择 |
| `AdamW` | 需要解耦权重衰减的模型 |

### 7.2 Trainer 的作用

`Trainer` 负责梯度清零、学习率调度、可选梯度裁剪和优化器更新。

```python
from pyamdai import Trainer;

trainer = Trainer(
    engine,
    optimizer=adamw,
    lr=1e-3,
    warmup_steps=100,
    grad_clip=1.0,
);
```

学习率先线性预热，再按余弦曲线退火到峰值的十分之一。`grad_clip=None` 表示不裁剪。

也兼容直接传参数列表的写法：

```python
trainer = Trainer(engine, model.parameters(), lr=1e-3, warmup_steps=100);
```

这种方式默认使用 Adam。

### 7.3 手动管理优化器

不使用 `Trainer` 时：

```python
optimizer.zero_grad(engine);
output = model(engine, x);
loss = loss_fn.forward(engine, output, y);
model.backward(engine, loss_fn.backward(engine));
optimizer.step(engine, lr=1e-3, step=1);
engine.finish();
```

## 8. 数据加载

`TensorDataset` 把多个等长主机序列按样本位置组合，`DataLoader` 负责批处理和乱序。

```python
from pyamdai import DataLoader, TensorDataset;

features = [
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
];
labels = [0, 1, 1, 0];
dataset = TensorDataset(features, labels);
loader = DataLoader(dataset, batch_size=2, shuffle=True, seed=42);

for batch_features, batch_labels in loader:
    x = engine.from_host(
        [value for row in batch_features for value in row],
        len(batch_features),
        len(batch_features[0]),
    );
    y = engine.from_host([float(value) for value in batch_labels], len(batch_labels), 1);
```

每次重新迭代 `DataLoader` 都会进入下一轮；开启 `shuffle=True` 后，轮次和种子共同决定乱序结果。

`drop_last=True` 会舍弃不足一个批次的数据。

## 9. 评估

评估前切换到评估模式，确保 Dropout 不再随机失活：

```python
model.eval();
logits = model(engine, x);
model.train();
```

主机端指标：

```python
from pyamdai import accuracy, confusion_matrix, mean_absolute_error, mean_squared_error;

acc = accuracy([[0.1, 0.9], [0.8, 0.2]], [1, 0]);
mae = mean_absolute_error([1.0, 2.0], [0.5, 2.5]);
mse = mean_squared_error([1.0, 2.0], [0.5, 2.5]);
matrix = confusion_matrix([0, 1, 1], [0, 1, 0]);
```

`accuracy()` 既接受类别编号，也接受逐样本概率行。混淆矩阵的行是真实类别，列是预测类别。

## 10. 保存和加载参数

通用参数保存只记录参数数量和各张量形状、数值：

```python
from pyamdai import load_parameters, save_parameters;

save_parameters(engine, model, "checkpoints/mlp.bin");
load_parameters(engine, model, "checkpoints/mlp.bin");
```

加载前需要用相同结构重新创建模型，参数数量、顺序和形状必须一致。该文件不保存网络结构，也不保存优化器的一阶矩、二阶矩和训练步数。

字符项目 Notebook 中的 `TransformerLM` 另有专用保存格式，会同时保存模型结构和字符词表，不应与通用参数文件混用。

## 11. 运行字符语言模型 demo

```powershell
jupyter notebook ..\demo\character_transformer.ipynb
```

示例项目位于框架目录之外。字符项目的文本工具、完整 `TransformerLM`、训练、保存、加载和生成代码全部位于 Notebook 中，不需要额外的项目 Python 文件。

修改常量定义单元可以更换语料、上下文长度、模型尺寸、训练步数和生成参数。`V_语料路径` 可以指向一个 UTF-8 文本文件，也可以指向包含 `.txt` 文件的目录。

提示长度不能小于模型的上下文长度，提示字符必须存在于模型词表中。

## 12. 运行测试

```powershell
python tests\test_framework.py
python tests\test_ops.py
python tests\test_training.py
```

三个测试分别负责：

- 通用层、损失、优化器、数据、指标和保存功能。
- CPU 参考实现与中心差分数值校验。
- 完整训练、保存加载和文本生成链路。

第三个测试会读取框架同级的 `demo/character_transformer.ipynb`，demo 不在同级目录时会直接报错。

## 13. 常见问题

### 找不到 PyAMDC

先确认已经安装：

```powershell
pip show pyamdc
```

没有安装就执行 `pip install pyamdai`，PyAMDC 会作为依赖自动装好。

### 找不到 AMD 显卡或 OpenCL

先确认 AMD 驱动和 OpenCL 运行库正常，再单独运行 PyAMDC 自带的设备测试。`Engine(device_index)` 的序号从 0 开始。

### 矩阵形状报错

打印输入的 `tensor.shape`，重点检查 `matmul` 的规约维度和 `from_host()` 的数据长度。

### 损失变成 NaN

依次检查学习率、输入数据、BCE 输入是否为概率，并启用 `grad_clip`。如果使用了自定义层，再用中心差分检查其反向公式。

### Dropout 没有失活

训练时调用 `model.train()`，评估时调用 `model.eval()`。Dropout 在评估模式下原样返回输入。

### 为什么反向结果受上一次计算影响

内置层保存最近一次前向缓存。不要连续执行多次前向后，再试图按相反顺序恢复各次缓存；每次前向后应立即执行对应反向。

## 14. 当前边界

- 当前张量是二维 FP32，不提供任意维度张量类型。
- 计算后端是 AMD OpenCL，不提供 CPU 或 CUDA 后端。
- 反向传播采用显式调用，不自动构建动态计算图。
- 通用参数文件不包含模型结构和优化器状态。
- 大型模型需要自己控制批次、上下文和缓存规模，避免显存不足。

这些边界不影响使用框架开发全连接、分类、回归、嵌入、注意力和 Transformer 类项目，但新项目应先确认其数据形状能否映射到二维张量接口。

## 15. 贡献与联系

欢迎提交问题复现、数值校验、通用算子和网络层。提交代码前请运行全部测试，具体项目示例放在框架包之外的 `demo`，不要放进 `pyamdai`。

作者：谙弆悕博士（Ailan Anjuxi）  
📫 邮箱：anjuxi.ME@outlook.com  
📞 SIP 电话：'sip:anjuxi@sip.linphone.org'

> © 2026 谙弆悕博士（Ailan Anjuxi），Licensed under the Apache License, Version 2.0.
