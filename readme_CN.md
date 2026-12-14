# PyAMDAI

[English](https://github.com/anjuxi/pyamdai/blob/main/readme.md) | [中文教程](https://github.com/anjuxi/pyamdai/blob/main/tutorial.md)

![PyPI](https://img.shields.io/pypi/v/pyamdai)
![Python](https://img.shields.io/pypi/pyversions/pyamdai)
![License](https://img.shields.io/badge/license-Apache--2.0-blue)
![OpenCL](https://img.shields.io/badge/OpenCL-GPU%20Compute-4B8BBE)
![AMD](https://img.shields.io/badge/AMD-OpenCL%20Backend-ED1C24)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D6)

PyAMDAI 是一个基于本机 AMD 显卡的纯 Python AI 开发框架。它通过 [PyAMDC](https://pypi.org/project/pyamdc/) 调用 OpenCL，提供张量计算、网络层、反向传播、损失函数、优化器、数据加载、评估指标和参数保存能力。

框架与具体项目分离：`pyamdai` 只包含通用框架代码。字符语言模型等完整项目放在与框架同级的 `demo` 目录，不随包发布。

## 项目介绍

PyAMDAI 的目标是让开发者直接使用 Python 和本机 AMD 显卡搭建、训练和验证 AI 模型，而不依赖 PyTorch、TensorFlow 或 NumPy。

主要功能：

- 二维 FP32 显存张量与主机数据互传。
- GEMM、逐元素运算、区域复制和规约。
- 线性层、LayerNorm、Embedding、多头因果注意力和 Transformer 块。
- ReLU、GELU、Sigmoid、Tanh、Softmax 和 Dropout。
- MSE、BCE、Softmax 交叉熵及对应反向传播。
- SGD、Adam、AdamW、梯度裁剪、预热与余弦退火。
- `Module`、`Sequential`、自定义模块和训练/评估模式。
- `Dataset`、`DataLoader`、常用评估指标和通用参数文件。

```mermaid
flowchart TD
    A[AI 项目 / demo] --> B[Module / Sequential]
    B --> C[网络层与损失函数]
    C --> D[Tensor / Engine]
    D --> E[OpenCL 内核]
    E --> F[PyAMDC]
    F --> G[本机 AMD 显卡]
```

当前版本采用显式 `forward()` 和 `backward()`，不包含自动微分；张量接口为二维 FP32。

## 依赖说明

运行环境：

- Windows。
- AMD 显卡及包含 OpenCL 运行库的驱动。
- Python 3.9 或更高版本，当前实测版本为 3.11.9。
- PyAMDC 后端，安装时自动带入。

安装框架：

```powershell
pip install pyamdai
```

升级已有安装：

```powershell
pip install --upgrade pyamdai
```

框架本身只使用 Python 标准库，唯一的运行时依赖是 PyAMDC，由 pip 自动安装。

## 快速开始

先确认显卡，再跑一遍最小训练流程：

```python
from pyamdai import AdamW, CrossEntropyLoss, Engine, Linear, ReLU, Sequential, Trainer;

print(f"可用显卡：{Engine.list_devices()}！");

with Engine(0) as engine:
    model = Sequential(
        Linear(engine, 4, 16, seed=1),
        ReLU(),
        Linear(engine, 16, 3, seed=2),
    );
    optimizer = AdamW(engine, model.parameters(), weight_decay=0.01);
    trainer = Trainer(engine, optimizer=optimizer, lr=1e-3, grad_clip=1.0);
    loss_fn = CrossEntropyLoss();

    x = engine.from_host([0.1, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2], 2, 4);
    y = engine.from_host([1.0, 2.0], 2, 1);

    for step in range(1, 101):
        trainer.zero_grad(engine);
        logits = model(engine, x);
        loss = loss_fn.forward(engine, logits, y);
        model.backward(engine, loss_fn.backward(engine));
        trainer.update(engine, step, 100);

    print(f"最后一步损失：{loss:.6f}！");
```

保存和加载参数：

```python
from pyamdai import load_parameters, save_parameters;

save_parameters(engine, model, "checkpoints/model.bin");
load_parameters(engine, model, "checkpoints/model.bin");
```

加载前需要重新创建相同结构的模型。通用参数文件不包含网络结构和优化器状态。

## 项目结构

```text
AMDAI框架/
├── pyamdai/                 # 通用 AI 框架
│   ├── __init__.py          # 公共接口
│   ├── _version.py          # 版本号唯一来源
│   ├── activations.py       # 激活层与 Dropout
│   ├── data.py              # 数据集与批处理
│   ├── kernels.py           # OpenCL 计算内核
│   ├── layers.py            # 参数与通用网络层
│   ├── losses.py            # 损失函数
│   ├── metrics.py           # 评估指标
│   ├── module.py            # Module 与 Sequential
│   ├── optim.py             # 优化器与梯度裁剪
│   ├── serialization.py     # 通用参数保存加载
│   ├── tensor.py            # 张量与算子引擎
│   └── trainer.py           # 训练器与学习率调度
├── tests/
│   ├── notebook_loader.py   # 读取 Notebook 实现供测试复用
│   ├── test_framework.py    # 通用功能测试
│   ├── test_ops.py          # 数值与梯度校验
│   └── test_training.py     # 端到端训练测试
├── tutorial.md              # 中文完整教程
├── LICENSE                  # Apache License 2.0
├── pyproject.toml           # 打包配置
├── readme.md                # English Readme
└── readme_CN.md             # 中文说明
```

示例项目放在框架目录之外：

```text
工作区/
├── AMDAI框架/               # 当前框架仓库
└── demo/                    # 字符语言模型示例
    ├── character_transformer.ipynb
    └── corpus/
```

## 使用说明

### 1. 检查 AMD 后端

```powershell
python -c "from pyamdai import Engine; print(Engine.list_devices()); engine = Engine(0); print(engine.info.设备名); engine.close()"
```

### 2. 使用 Jupyter Notebook

```powershell
jupyter notebook ..\demo\character_transformer.ipynb
```

Notebook 包含文本工具、完整模型类、参数配置、数据预览、模型搭建、训练、保存、加载和文本生成单元，不需要额外的项目 Python 文件。

### 3. 运行测试

```powershell
python tests\test_framework.py
python tests\test_ops.py
python tests\test_training.py
```

### 4. 阅读完整教程

[中文教程](https://github.com/anjuxi/pyamdai/blob/main/tutorial.md) 包含张量、矩阵乘法、网络层、自定义 Module、损失函数、优化器、DataLoader、评估、参数保存、demo 和故障排查。

## 贡献指南

欢迎贡献通用算子、网络层、数值测试和文档改进。

提交前请遵循以下约定：

1. `pyamdai` 只放与具体项目无关的框架能力。
2. 完整 AI 项目、语料和项目专用命令放在框架包之外，例如同级的 `demo` 目录。
3. 新算子需要同时提供前向、反向和数值校验。
4. 修改后运行 `test_framework.py`、`test_ops.py` 和 `test_training.py`。
5. 不提交模型二进制、缓存、日志或本地敏感信息。

## 许可证

PyAMDAI 采用 [Apache License 2.0](https://github.com/anjuxi/pyamdai/blob/main/LICENSE) 发布。

## 联系作者

谙弆悕博士（Ailan Anjuxi）  
📫 邮箱：anjuxi.ME@outlook.com  
📞 SIP 电话：'sip:anjuxi@sip.linphone.org'

> © 2026 谙弆悕博士（Ailan Anjuxi），Licensed under the Apache License, Version 2.0.
