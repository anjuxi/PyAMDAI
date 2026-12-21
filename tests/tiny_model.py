# 测试用的小型 Transformer 语言模型与文本工具，不依赖外部项目。
import json
import math
import random
from pathlib import Path

from pyamdai import (
    Embedding, LayerNorm, Linear, Module, TransformerBlock,
    load_parameters, make_parameter, save_parameters,
)


class PositionEmbedding(Module):
    def __init__(self, engine, context, dim, stddev=0.01, seed=12):
        self.table = make_parameter(engine, context, dim, stddev, seed)

    def parameters(self):
        return [self.table]

    def forward(self, engine, x):
        if x.shape != self.table.value.shape:
            raise ValueError("位置表形状与输入不一致。")
        result = engine.clone(x)
        engine.axpy(result, self.table.value)
        return result

    def backward(self, engine, dout):
        engine.axpy(self.table.grad, dout)
        return dout


class TinyTransformerLM(Module):
    def __init__(self, engine, context, dim, heads, layers, hidden, vocab):
        if context <= 0 or dim <= 0 or layers <= 0 or hidden <= 0 or vocab <= 0:
            raise ValueError("模型各维度必须都是正数。")
        if heads <= 0 or dim % heads:
            raise ValueError("嵌入维度必须能被注意力头数整除。")
        self.context = context
        self.dim = dim
        self.heads = heads
        self.layers = layers
        self.hidden = hidden
        self.vocab = vocab
        self._embedding = Embedding(engine, vocab, dim, 0.02, 11)
        self._position = PositionEmbedding(engine, context, dim, 0.01, 12)
        self.embedding = self._embedding.weight
        self.position = self._position.table
        self.blocks = [
            TransformerBlock(engine, context, dim, heads, hidden, 100 + 100 * index)
            for index in range(layers)
        ]
        self.lnf = LayerNorm(engine, dim)
        self.head = Linear(engine, dim, vocab, 1.0 / math.sqrt(dim), 9000)

    def parameters(self):
        result = self._embedding.parameters() + self._position.parameters()
        for block in self.blocks:
            result.extend(block.parameters())
        result.extend(self.lnf.parameters())
        result.extend(self.head.parameters())
        return result

    def forward(self, engine, indices):
        if indices.shape != (self.context, 1):
            raise ValueError("输入编号必须是 context 行 1 列。")
        x = self._embedding.forward(engine, indices)
        x = self._position.forward(engine, x)
        for block in self.blocks:
            x = block.forward(engine, x)
        x = self.lnf.forward(engine, x)
        return self.head.forward(engine, x)

    def backward(self, engine, dlogits):
        if dlogits.shape != (self.context, self.vocab):
            raise ValueError("dlogits 必须是 context 行 vocab 列。")
        dx = self.head.backward(engine, dlogits)
        dx = self.lnf.backward(engine, dx)
        for block in reversed(self.blocks):
            dx = block.backward(engine, dx)
        dx = self._position.backward(engine, dx)
        self._embedding.backward(engine, dx)
        return None

    def export_weights(self, engine):
        result = []
        for parameter in self.parameters():
            result.extend(engine.to_host(parameter.value))
        return result

    def config(self):
        return {
            "context": self.context,
            "dim": self.dim,
            "heads": self.heads,
            "layers": self.layers,
            "hidden": self.hidden,
        }

    def save(self, engine, path, vocab):
        if len(vocab) != self.vocab:
            raise ValueError("词表大小与模型不一致。")
        target = Path(path)
        info = self.config()
        info["vocab"] = list(vocab)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.with_suffix(".json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        save_parameters(engine, self, target)

    @classmethod
    def load(cls, engine, path):
        source = Path(path)
        info = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
        vocab = info["vocab"]
        model = cls(
            engine, info["context"], info["dim"], info["heads"],
            info["layers"], info["hidden"], len(vocab),
        )
        load_parameters(engine, model, source)
        return model, vocab


def build_vocab(text):
    vocab = sorted(set(text))
    token_to_id = {token: index for index, token in enumerate(vocab)}
    return vocab, token_to_id


def encode(text, token_to_id):
    return [token_to_id[token] for token in text]


def sample_token(probs, temperature, generator):
    if temperature <= 0:
        raise ValueError("采样温度必须为正数。")
    weights = [max(probability, 1e-30) ** (1.0 / temperature) for probability in probs]
    threshold = generator.random() * sum(weights)
    for index, weight in enumerate(weights):
        threshold -= weight
        if threshold <= 0:
            return index
    return len(weights) - 1


def generate(model, engine, prompt_ids, count, temperature=0.8, seed=7):
    if len(prompt_ids) < model.context:
        raise ValueError("提示长度不能小于模型的上下文长度。")
    window = list(prompt_ids[-model.context:])
    generated = []
    generator = random.Random(seed)
    for _ in range(count):
        indices = engine.from_host([float(value) for value in window], model.context, 1)
        logits = model.forward(engine, indices)
        last = engine.zeros(1, model.vocab)
        engine.copy_rect(logits, model.context - 1, 0, last, 0, 0, 1, model.vocab)
        targets = engine.zeros(1, 1)
        probs, _ = engine.softmax_ce_forward(last, targets)
        next_id = sample_token(engine.to_host(probs), temperature, generator)
        generated.append(next_id)
        window = window[1:] + [next_id]
    return generated
