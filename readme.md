# PyAMDAI

[中文说明](https://github.com/anjuxi/pyamdai/blob/main/readme_CN.md) | [中文教程](https://github.com/anjuxi/pyamdai/blob/main/tutorial.md)

![PyPI](https://img.shields.io/pypi/v/pyamdai)
![Python](https://img.shields.io/pypi/pyversions/pyamdai)
![License](https://img.shields.io/badge/license-Apache--2.0-blue)
![OpenCL](https://img.shields.io/badge/OpenCL-GPU%20Compute-4B8BBE)
![AMD](https://img.shields.io/badge/AMD-OpenCL%20Backend-ED1C24)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D6)

PyAMDAI is a pure-Python AI development framework accelerated by local AMD GPUs. It uses [PyAMDC](https://pypi.org/project/pyamdc/) and OpenCL to provide tensor operations, neural network layers, backpropagation, losses, optimizers, data loading, metrics, and parameter persistence.

The framework is separated from concrete projects: `pyamdai` contains only reusable framework code. Complete projects, such as the character-level Transformer in `demo`, live in a sibling directory and are not shipped with the package.

## Project Introduction

PyAMDAI helps developers build, train, and validate AI models with Python and a local AMD GPU, without depending on PyTorch, TensorFlow, or NumPy.

Key features:

- Two-dimensional FP32 device tensors and host transfers.
- GEMM, element-wise operations, rectangular copies, and reductions.
- Linear, LayerNorm, Embedding, multi-head causal attention, and Transformer blocks.
- ReLU, GELU, Sigmoid, Tanh, Softmax, and Dropout.
- MSE, BCE, softmax cross-entropy, and their backward passes.
- SGD, Adam, AdamW, gradient clipping, warmup, and cosine decay.
- `Module`, `Sequential`, custom modules, and train/evaluation modes.
- `Dataset`, `DataLoader`, common metrics, and generic parameter files.

```mermaid
flowchart TD
    A[AI Project / demo] --> B[Module / Sequential]
    B --> C[Layers and Losses]
    C --> D[Tensor / Engine]
    D --> E[OpenCL Kernels]
    E --> F[PyAMDC]
    F --> G[Local AMD GPU]
```

The current version uses explicit `forward()` and `backward()` calls rather than automatic differentiation. Its tensor interface is two-dimensional FP32.

## Installation

Requirements:

- Windows.
- An AMD GPU with a driver that provides the OpenCL runtime.
- Python 3.9 or newer; version 3.11.9 is currently tested.
- The PyAMDC backend, installed automatically as a dependency.

```powershell
pip install pyamdai
```

To upgrade an existing installation:

```powershell
pip install --upgrade pyamdai
```

The framework itself uses only the Python standard library. PyAMDC is the only runtime dependency and is pulled in by pip.

## Quick Start

List the available AMD devices, then train a small classifier:

```python
from pyamdai import AdamW, CrossEntropyLoss, Engine, Linear, ReLU, Sequential, Trainer;

print(f"Available devices: {Engine.list_devices()}!");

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

    print(f"Final loss: {loss:.6f}!");
```

Save and restore parameters:

```python
from pyamdai import load_parameters, save_parameters;

save_parameters(engine, model, "checkpoints/model.bin");
load_parameters(engine, model, "checkpoints/model.bin");
```

Recreate the same model structure before loading. Generic parameter files contain neither the architecture nor optimizer states.

## Project Structure

```text
AMDAI框架/
├── pyamdai/                 # Reusable AI framework
│   ├── __init__.py          # Public API
│   ├── _version.py          # Single source of the version number
│   ├── activations.py       # Activations and Dropout
│   ├── data.py              # Datasets and batching
│   ├── kernels.py           # OpenCL kernels
│   ├── layers.py            # Parameters and neural layers
│   ├── losses.py            # Loss functions
│   ├── metrics.py           # Evaluation metrics
│   ├── module.py            # Module and Sequential
│   ├── optim.py             # Optimizers and gradient clipping
│   ├── serialization.py     # Generic parameter I/O
│   ├── tensor.py            # Tensor and operator engine
│   └── trainer.py           # Trainer and LR scheduling
├── tests/
│   ├── notebook_loader.py   # Reuse notebook code in tests
│   ├── test_framework.py    # General feature tests
│   ├── test_ops.py          # Numerical and gradient checks
│   └── test_training.py     # End-to-end training test
├── tutorial.md              # Full Chinese tutorial
├── LICENSE                  # Apache License 2.0
├── pyproject.toml           # Packaging metadata
├── readme.md                # English Readme
└── readme_CN.md             # 中文说明
```

The example project stays outside the framework repository:

```text
Workspace/
├── AMDAI框架/               # This repository
└── demo/                    # Character-level Transformer example
    ├── character_transformer.ipynb
    └── corpus/
```

## Usage

### 1. Verify the AMD backend

```powershell
python -c "from pyamdai import Engine; print(Engine.list_devices()); engine = Engine(0); print(engine.info.设备名); engine.close()"
```

### 2. Use the Jupyter notebook

```powershell
jupyter notebook ..\demo\character_transformer.ipynb
```

The notebook contains the text utilities, complete model class, parameter settings, data previews, model construction, training, saving, loading, and text generation cells. No additional project Python files are required.

### 3. Run the tests

```powershell
python tests\test_framework.py
python tests\test_ops.py
python tests\test_training.py
```

### 4. Full tutorial

The [Chinese tutorial](https://github.com/anjuxi/pyamdai/blob/main/tutorial.md) covers tensors, matrix multiplication, layers, custom modules, losses, optimizers, data loading, evaluation, parameter persistence, the demo, and troubleshooting.

## Contribution Guide

Contributions of generic operators, neural layers, numerical tests, and documentation improvements are welcome.

Before submitting:

1. Keep project-independent framework code in `pyamdai`.
2. Keep complete AI projects, corpora, and project-specific commands outside the framework package, for example in the sibling `demo` directory.
3. Provide forward, backward, and numerical checks for new trainable operators.
4. Run `test_framework.py`, `test_ops.py`, and `test_training.py`.
5. Do not submit model binaries, caches, logs, or local secrets.

## License

PyAMDAI is released under the [Apache License 2.0](https://github.com/anjuxi/pyamdai/blob/main/LICENSE).

## Contact

Ailan Anjuxi (谙弆悕博士)  
📫 Email: anjuxi.ME@outlook.com  
📞 SIP: 'sip:anjuxi@sip.linphone.org'

> © 2026 谙弆悕博士（Ailan Anjuxi），Licensed under the Apache License, Version 2.0.
