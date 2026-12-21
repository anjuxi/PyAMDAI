# PyAMDAI

PyAMDAI 是一个用纯 Python 写的 AI 框架，算力来自本机 AMD 显卡。它调用 `pyamdc` 包和 OpenCL，提供张量计算、网络层、反向传播、损失函数、优化器、数据加载、评估指标和参数保存。

框架代码只放在 `pyamdai` 里，完整项目与它同级放置，例如 `项目/Clen1-char_LLM/Clen1-char_LLM.ipynb`。

- [English](readme.md)
- [中文教程](tutorial.md)

## 功能

- 二维 FP32 显存张量与主机数据互传。
- 矩阵乘法、逐元素运算、区域复制和规约。
- 线性层、LayerNorm、Embedding、多头因果注意力和 Transformer 块。
- RMSNorm、SiLU、SwiGLU、旋转位置编码和分组查询注意力。
- ReLU、GELU、Sigmoid、Tanh、Softmax 和 Dropout。
- MSE、BCE、Softmax 交叉熵及对应反向传播。
- SGD、Adam、AdamW、梯度裁剪、预热与余弦退火。
- `Module`、`Sequential`、自定义模块和训练/评估模式。
- `Dataset`、`DataLoader`、常用指标和通用参数文件。

当前版本是显式 `forward()` / `backward()`，没有自动微分，张量接口为二维 FP32。

## 依赖

- Windows、驱动自带 OpenCL 运行时的 AMD 显卡、Python 3.9 及以上（实测 3.11.9）。
- `pyamdc>=0.2.1` 是唯一的运行时依赖，pip 会自动装上；框架本身只用标准库。

```powershell
pip install pyamdai
```

## 快速开始

```python
from pyamdai import AdamW, CrossEntropyLoss, Engine, Linear, ReLU, Sequential, Trainer

print(Engine.list_devices())

with Engine(0) as engine:
    model = Sequential(
        Linear(engine, 4, 16, seed=1),
        ReLU(),
        Linear(engine, 16, 3, seed=2),
    )
    optimizer = AdamW(engine, model.parameters(), weight_decay=0.01)
    trainer = Trainer(engine, optimizer=optimizer, lr=1e-3, grad_clip=1.0)
    loss_fn = CrossEntropyLoss()

    x = engine.from_host([0.1, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2], 2, 4)
    y = engine.from_host([1.0, 2.0], 2, 1)

    for step in range(1, 101):
        trainer.zero_grad(engine)
        logits = model(engine, x)
        loss = loss_fn.forward(engine, logits, y)
        model.backward(engine, loss_fn.backward(engine))
        trainer.update(engine, step, 100)

    print(f"最后一步损失：{loss:.6f}")
```

参数保存用 `save_parameters(engine, model, path)`，加载用 `load_parameters(engine, model, path)`。加载前要重新建立相同结构，通用参数文件不保存网络结构和优化器状态。

## 目录结构

```text
PyAMDAI/
├── pyamdai/
│   ├── __init__.py         公共接口
│   ├── _version.py         版本号
│   ├── activations.py      激活层与 Dropout
│   ├── data.py             数据集与批处理
│   ├── layers.py           参数与网络层
│   ├── losses.py           损失函数
│   ├── metrics.py          评估指标
│   ├── modern.py           RMSNorm、SiLU、SwiGLU、RoPE、GQA
│   ├── module.py           Module 与 Sequential
│   ├── optim.py            优化器与梯度裁剪
│   ├── serialization.py    参数读写
│   ├── tensor.py           张量与算子引擎
│   └── trainer.py          训练器与学习率调度
├── tests/                  单元测试
├── tutorial.md             中文详细教程
└── readme.md               英文说明
```

## 使用说明

检查后端：

```powershell
python -c "from pyamdai import Engine; print(Engine.list_devices()); engine = Engine(0); print(engine.info.device_name); engine.close()"
```

字符级 notebook 可以从项目目录或工作区根目录打开。第一个代码单元向上定位工作区并注入 `PyAMDAI` 目录，`pyamdc` 后端来自已安装的发行版。

测试从当前目录运行：

```powershell
python -m unittest discover -s tests
```

加载器默认在仓库同级的 `..\项目\Clen1-char_LLM` 找字符级 Notebook，换位置时用 `PYAMDAI_DEMO` 指定目录。

详细教程涵盖张量、网络层、自定义模块、损失、优化器、数据加载、评估、参数保存和 notebook 示例：[tutorial.md](tutorial.md)。

## 许可证

Apache License 2.0，见 [LICENSE](LICENSE)。
