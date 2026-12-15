"""通用网络层：参数容器、线性/归一化/嵌入与 Transformer 组件。"""

import math
import random
from .module import Module


def _require_positive(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int.")


class Parameter:
    # 值和梯度成对保存，优化器与保存接口都按这个结构取数。
    def __init__(self, value, grad):
        self.value = value
        self.grad = grad
def make_parameter(engine, rows, cols, stddev, seed):
    # 用独立种子生成参数，重跑同一结构时初值可复现。
    _require_positive("rows", rows)
    _require_positive("cols", cols)
    if stddev is not None and (isinstance(stddev, bool) or not isinstance(stddev, (int, float)) or stddev < 0):
        raise ValueError("stddev must be a non-negative number or None.")
    generator = random.Random(seed)
    values = [generator.gauss(0.0, stddev) for _ in range(rows * cols)] if stddev else [0.0] * (rows * cols)
    return Parameter(engine.from_host(values, rows, cols), engine.zeros(rows, cols))
class Linear(Module):
    # 全连接层：权重按输入维铺开，偏置单独作为一行。
    def __init__(self, engine, in_dim, out_dim, stddev=None, seed=0):
        _require_positive("in_dim", in_dim)
        _require_positive("out_dim", out_dim)
        self.in_dim = in_dim
        self.out_dim = out_dim
        weight_std = math.sqrt(1.0 / in_dim) if stddev is None else stddev
        self.weight = make_parameter(engine, in_dim, out_dim, weight_std, seed)
        self.bias = make_parameter(engine, 1, out_dim, 0.0, seed + 1)
    def parameters(self):
        return [self.weight, self.bias]
    def forward(self, engine, x):
        if x.cols != self.in_dim:
            raise ValueError("Linear layer input width does not match the weights.")
        # 输入要留给反向算权重梯度，不能在这里被原地改写。
        self._x = x
        result = engine.matmul(x, self.weight.value)
        engine.add_bias(result, self.bias.value)
        return result
    def backward(self, engine, dout):
        engine.axpy(self.weight.grad, engine.matmul_tn(self._x, dout))
        engine.axpy(self.bias.grad, engine.bias_grad(dout))
        return engine.matmul_nt(dout, self.weight.value)
class LayerNorm(Module):
    # 按行归一化，gamma/beta 是可学习的缩放和平移。
    def __init__(self, engine, dim):
        _require_positive("dim", dim)
        self.gamma = Parameter(engine.from_host([1.0] * dim, 1, dim), engine.zeros(1, dim))
        self.beta = Parameter(engine.zeros(1, dim), engine.zeros(1, dim))
    def parameters(self):
        return [self.gamma, self.beta]
    def forward(self, engine, x):
        # 先留一份原始输入，内核会在原地完成归一化。
        self._x = engine.clone(x)
        result, self._mean, self._inv_std = engine.layernorm_forward(
            self._x, self.gamma.value, self.beta.value,
        )
        return result
    def backward(self, engine, dout):
        return engine.layernorm_backward(
            self._x, self.gamma.value, dout, self._mean, self._inv_std,
            self.gamma.grad, self.beta.grad,
        )
class Embedding(Module):
    # 离散编号查表；编号本身没有梯度，反向只更新整张嵌入表。
    def __init__(self, engine, num_embeddings, dim, stddev=0.02, seed=0):
        _require_positive("num_embeddings", num_embeddings)
        _require_positive("dim", dim)
        self.num_embeddings = num_embeddings
        self.dim = dim
        self.weight = make_parameter(engine, num_embeddings, dim, stddev, seed)
    def parameters(self):
        return [self.weight]
    def forward(self, engine, indices):
        self._indices = indices
        return engine.index_select(self.weight.value, indices)
    def backward(self, engine, dout):
        engine.index_select_backward(self.weight.grad, self._indices, dout)
        return None
class CausalSelfAttention(Module):
    # 多头因果自注意力：掩码挡住未来位置，多头结果拼回后再投影。
    def __init__(self, engine, context, dim, heads, seed=0):
        _require_positive("context", context)
        _require_positive("dim", dim)
        _require_positive("heads", heads)
        if heads <= 0 or dim % heads:
            raise ValueError("Attention dimension must be divisible by the number of heads.")
        self.context = context
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        stddev = math.sqrt(1.0 / dim)
        self.wq = make_parameter(engine, dim, dim, stddev, seed)
        self.wk = make_parameter(engine, dim, dim, stddev, seed + 1)
        self.wv = make_parameter(engine, dim, dim, stddev, seed + 2)
        self.wo = make_parameter(engine, dim, dim, stddev, seed + 3)
        self.bq = make_parameter(engine, 1, dim, 0.0, seed + 4)
        self.bk = make_parameter(engine, 1, dim, 0.0, seed + 5)
        self.bv = make_parameter(engine, 1, dim, 0.0, seed + 6)
        self.bo = make_parameter(engine, 1, dim, 0.0, seed + 7)
    def parameters(self):
        return [self.wq, self.wk, self.wv, self.wo, self.bq, self.bk, self.bv, self.bo]
    def forward(self, engine, x):
        if x.shape != (self.context, self.dim):
            raise ValueError("Attention input must be context x dim.")
        # 原始输入和各头的 Q/K/V 都要缓存，反向逐头重算梯度。
        self._x = engine.clone(x)
        self._q = engine.matmul(x, self.wq.value)
        engine.add_bias(self._q, self.bq.value)
        self._k = engine.matmul(x, self.wk.value)
        engine.add_bias(self._k, self.bk.value)
        self._v = engine.matmul(x, self.wv.value)
        engine.add_bias(self._v, self.bv.value)
        self._probs = engine.zeros(self.heads * self.context, self.context)
        self._concat = engine.zeros(self.context, self.dim)
        self._q_heads = []
        self._k_heads = []
        self._v_heads = []
        for head in range(self.heads):
            offset = head * self.head_dim
            qh = engine.zeros(self.context, self.head_dim)
            kh = engine.zeros(self.context, self.head_dim)
            vh = engine.zeros(self.context, self.head_dim)
            engine.copy_rect(self._q, 0, offset, qh, 0, 0, self.context, self.head_dim)
            engine.copy_rect(self._k, 0, offset, kh, 0, 0, self.context, self.head_dim)
            engine.copy_rect(self._v, 0, offset, vh, 0, 0, self.context, self.head_dim)
            scores = engine.matmul_nt(qh, kh)
            head_probs = engine.softmax_attn(scores, self.scale)
            engine.copy_rect(head_probs, 0, 0, self._probs, head * self.context, 0, self.context, self.context)
            head_out = engine.matmul(head_probs, vh)
            engine.copy_rect(head_out, 0, 0, self._concat, 0, offset, self.context, self.head_dim)
            self._q_heads.append(qh)
            self._k_heads.append(kh)
            self._v_heads.append(vh)
        result = engine.matmul(self._concat, self.wo.value)
        engine.add_bias(result, self.bo.value)
        return result
    def backward(self, engine, dout):
        # 各头梯度先独立算，再用累加写回同一块参数梯度。
        engine.axpy(self.wo.grad, engine.matmul_tn(self._concat, dout))
        engine.axpy(self.bo.grad, engine.bias_grad(dout))
        dconcat = engine.matmul_nt(dout, self.wo.value)
        dq = engine.zeros(self.context, self.dim)
        dk = engine.zeros(self.context, self.dim)
        dv = engine.zeros(self.context, self.dim)
        for head in range(self.heads):
            offset = head * self.head_dim
            doh = engine.zeros(self.context, self.head_dim)
            engine.copy_rect(dconcat, 0, offset, doh, 0, 0, self.context, self.head_dim)
            ph = engine.zeros(self.context, self.context)
            engine.copy_rect(self._probs, head * self.context, 0, ph, 0, 0, self.context, self.context)
            dp = engine.matmul_nt(doh, self._v_heads[head])
            ds = engine.softmax_attn_backward(ph, dp, self.scale)
            dvh = engine.matmul_tn(ph, doh)
            dqh = engine.matmul(ds, self._k_heads[head])
            dkh = engine.matmul_tn(ds, self._q_heads[head])
            engine.accum_rect(dqh, dq, 0, offset, self.context, self.head_dim)
            engine.accum_rect(dkh, dk, 0, offset, self.context, self.head_dim)
            engine.accum_rect(dvh, dv, 0, offset, self.context, self.head_dim)
        engine.axpy(self.wq.grad, engine.matmul_tn(self._x, dq))
        engine.axpy(self.wk.grad, engine.matmul_tn(self._x, dk))
        engine.axpy(self.wv.grad, engine.matmul_tn(self._x, dv))
        engine.axpy(self.bq.grad, engine.bias_grad(dq))
        engine.axpy(self.bk.grad, engine.bias_grad(dk))
        engine.axpy(self.bv.grad, engine.bias_grad(dv))
        dx = engine.matmul_nt(dq, self.wq.value)
        engine.axpy(dx, engine.matmul_nt(dk, self.wk.value))
        engine.axpy(dx, engine.matmul_nt(dv, self.wv.value))
        return dx
class TransformerBlock(Module):
    # 注意力分支与前馈分支各带一层归一化、一条残差。
    def __init__(self, engine, context, dim, heads, hidden, seed=0):
        _require_positive("hidden", hidden)
        self.ln1 = LayerNorm(engine, dim)
        self.attn = CausalSelfAttention(engine, context, dim, heads, seed)
        self.ln2 = LayerNorm(engine, dim)
        self.up = Linear(engine, dim, hidden, math.sqrt(2.0 / dim), seed + 10)
        self.down = Linear(engine, hidden, dim, math.sqrt(2.0 / hidden), seed + 20)
    def parameters(self):
        return self.ln1.parameters() + self.attn.parameters() + self.ln2.parameters() + self.up.parameters() + self.down.parameters()
    def forward(self, engine, x):
        # 残差要保留加注意力之前的 x，所以先 clone 再 axpy。
        h1 = self.ln1.forward(engine, x)
        attn_out = self.attn.forward(engine, h1)
        r1 = engine.clone(x)
        engine.axpy(r1, attn_out)
        h2 = self.ln2.forward(engine, r1)
        self._pre_gelu = self.up.forward(engine, h2)
        gelu_out = engine.clone(self._pre_gelu)
        engine.gelu(gelu_out)
        ffn_out = self.down.forward(engine, gelu_out)
        result = engine.clone(r1)
        engine.axpy(result, ffn_out)
        return result
    def backward(self, engine, dout):
        # GELU 反向要读激活前的值，顺序必须和前向严格相反。
        dh2 = self.down.backward(engine, engine.clone(dout))
        engine.gelu_backward(self._pre_gelu, dh2)
        dr1_ffn = self.up.backward(engine, dh2)
        dr1_ln2 = self.ln2.backward(engine, dr1_ffn)
        dr1 = engine.clone(dout)
        engine.axpy(dr1, dr1_ln2)
        dh1 = self.attn.backward(engine, dr1)
        dx_ln1 = self.ln1.backward(engine, dh1)
        dx = engine.clone(dr1)
        engine.axpy(dx, dx_ln1)
        return dx
