# PyAMDAI

PyAMDAI is a pure-Python AI framework backed by a local AMD GPU. It uses the sibling `pyamdc` package and OpenCL for tensor operations, layers, backpropagation, losses, optimizers, data loading, metrics, and parameter persistence.

Framework code stays in `pyamdai`. Complete projects live next to it, for example `项目：字符级语言模型/character_transformer.ipynb`.

- [中文说明](readme_CN.md)
- [中文教程](tutorial.md)

## Features

- Two-dimensional FP32 device tensors with host transfers.
- GEMM, element-wise operators, rectangular copies, and reductions.
- Linear, LayerNorm, Embedding, multi-head causal attention, Transformer blocks.
- ReLU, GELU, Sigmoid, Tanh, Softmax, Dropout.
- MSE, BCE, softmax cross-entropy and their backward passes.
- SGD, Adam, AdamW, gradient clipping, warmup, cosine decay.
- `Module`, `Sequential`, custom modules, train/eval modes.
- `Dataset`, `DataLoader`, metrics, generic parameter files.

The public API is `forward()` / `backward()` with explicit calls; there is no autodiff. Tensors are two-dimensional FP32.

## Dependencies and layout

- Windows, an AMD GPU with OpenCL in the driver, Python 3.9 or newer (tested on 3.11.9).
- No third-party Python packages.

At this stage the three layers call each other by relative location, not through `pip install`:

```text
Workspace/
├── PyAMDC/                  # provides pyamdc
├── PyAMDAI/               # provides pyamdai (this directory)
└── 项目：字符级语言模型/    # character-level Transformer notebook
```

`pyamdai/__init__.py` calls `ensure_sibling_pyamdc()` before importing `.tensor`. The helper inserts `<workspace>/PyAMDC` at the front of `sys.path`; if the sibling is missing it raises an English `ImportError` with the expected path. There is no silent fallback to an installed distribution. To go back to package management later, remove `_bootstrap.py`, its two call lines in `__init__.py`, and the notebook's own bootstrap cell — the business modules stay untouched.

## Quick start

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

    print(f"Final loss: {loss:.6f}")
```

Save and restore parameters with `save_parameters(engine, model, path)` and `load_parameters(engine, model, path)`. Recreate the same structure before loading; generic parameter files carry neither architecture nor optimizer state.

## Layout

```text
PyAMDAI/
├── pyamdai/
│   ├── __init__.py          public API, sibling bootstrap
│   ├── _bootstrap.py        relative-path injection for PyAMDC
│   ├── _version.py          version string
│   ├── activations.py       activation layers and Dropout
│   ├── data.py              datasets and batching
│   ├── layers.py            parameters and layers
│   ├── losses.py            loss functions
│   ├── metrics.py           evaluation metrics
│   ├── module.py            Module and Sequential
│   ├── optim.py             optimizers, gradient clipping
│   ├── serialization.py     parameter I/O
│   ├── tensor.py            tensor and operator engine
│   └── trainer.py           trainer and LR schedule
├── tests/                   existing unittest suite
├── tutorial.md              detailed Chinese tutorial
└── readme*.md               this documentation
```

## Usage

Check the backend:

```powershell
python -c "from pyamdai import Engine; print(Engine.list_devices()); engine = Engine(0); print(engine.info.device_name); engine.close()"
```

Run the character-level notebook from its own directory or from the workspace root. Its first code cell locates the workspace and injects the `PyAMDAI` directory; the framework locates `PyAMDC` itself.

Run the tests from this directory, pointing the notebook loader at the character-level project:

```powershell
set PYAMDAI_DEMO=<workspace>\项目：字符级语言模型
python -m unittest discover -s tests
```

The detailed tutorial covers tensors, layers, custom modules, losses, optimizers, data loading, evaluation, persistence, and the notebook example: [tutorial.md](tutorial.md).

## License

Apache License 2.0. See [LICENSE](LICENSE).
