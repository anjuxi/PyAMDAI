# 先挂上同级 PyAMDC，再导入依赖它的张量模块。
from ._bootstrap import ensure_sibling_pyamdc
ensure_sibling_pyamdc()

from ._version import __version__
from .tensor import Engine, Tensor
from .module import Module, Sequential
from .layers import CausalSelfAttention, Embedding, LayerNorm, Linear, Parameter, TransformerBlock, make_parameter
from .activations import GELU, ReLU, Dropout, Sigmoid, Softmax, Tanh
from .losses import BCELoss, CrossEntropyLoss, MSELoss
from .optim import SGD, Adam, AdamW, Optimizer, clip_grad_norm
from .trainer import Trainer
from .data import DataLoader, Dataset, TensorDataset
from .metrics import accuracy, confusion_matrix, mean_absolute_error, mean_squared_error
from .serialization import load_parameters, save_parameters
__all__ = [
    "__version__",
    "Engine", "Tensor", "Module", "Sequential", "Parameter", "make_parameter",
    "Linear", "LayerNorm", "Embedding", "CausalSelfAttention", "TransformerBlock",
    "ReLU", "GELU", "Sigmoid", "Tanh", "Softmax", "Dropout",
    "MSELoss", "BCELoss", "CrossEntropyLoss", "Optimizer", "SGD", "Adam", "AdamW",
    "clip_grad_norm", "Trainer", "Dataset", "TensorDataset", "DataLoader",
    "accuracy", "mean_absolute_error", "mean_squared_error", "confusion_matrix",
    "save_parameters", "load_parameters",
]
