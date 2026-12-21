"""现代网络组件：RMSNorm、SiLU/SwiGLU、旋转位置编码与分组查询注意力。"""

import math
from .module import Module
from .layers import Linear, make_parameter


def _require_positive(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int.")


class RMSNorm(Module):
    # 按行 RMS 归一化，只有缩放参数。
    def __init__(self, engine, dim, eps=1e-6):
        _require_positive("dim", dim)
        self.dim = dim
        self.eps = float(eps)
        self.gamma = make_parameter(engine, 1, dim, 0.0, 0)
        engine.fill(self.gamma.value, 1.0)

    def parameters(self):
        return [self.gamma]

    def forward(self, engine, x):
        self._x = x
        y, self._inv = engine.rmsnorm_forward(x, self.gamma.value, self.eps)
        return y

    def backward(self, engine, dout):
        return engine.rmsnorm_backward(
            self._x, self.gamma.value, dout, self._inv, self.gamma.grad,
        )


class SiLU(Module):
    # SiLU(x)=x*sigmoid(x)，反向要读前向输入原值，先克隆再原地激活。
    def forward(self, engine, x):
        self._x = engine.clone(x)
        return engine.silu(x, inplace=True)

    def backward(self, engine, dout):
        return engine.silu_backward(self._x, dout)


class SwiGLU(Module):
    # 门控前馈：down(silu(gate(x)) * up(x))。
    def __init__(self, engine, dim, hidden, seed=0):
        _require_positive("dim", dim)
        _require_positive("hidden", hidden)
        self.gate = Linear(engine, dim, hidden, math.sqrt(2.0 / dim), seed)
        self.up = Linear(engine, dim, hidden, math.sqrt(1.0 / dim), seed + 100)
        self.down = Linear(engine, hidden, dim, math.sqrt(1.0 / hidden), seed + 200)
        self.silu = SiLU()

    def parameters(self):
        return self.gate.parameters() + self.up.parameters() + self.down.parameters()

    def forward(self, engine, x):
        gate_out = self.gate.forward(engine, x)
        g = self.silu.forward(engine, gate_out)
        self._silu = engine.clone(g)
        u = self.up.forward(engine, x)
        self._u = engine.clone(u)
        engine.multiply(g, u)
        return self.down.forward(engine, g)

    def backward(self, engine, dout):
        # h = silu(g) * u，按乘法法则分两路回传。
        dh = self.down.backward(engine, dout)
        du = engine.clone(dh)
        engine.multiply(du, self._silu)
        dg = engine.clone(dh)
        engine.multiply(dg, self._u)
        dg = self.silu.backward(engine, dg)
        dgx = self.gate.backward(engine, dg)
        dux = self.up.backward(engine, du)
        engine.axpy(dgx, dux)
        return dgx


class RotaryEmbedding(Module):
    # 旋转位置编码，无参数，按行号旋转每对相邻维度。
    def __init__(self, dim, heads, base=10000.0):
        if dim % heads:
            raise ValueError("Embedding dimension must be divisible by heads.")
        if (dim // heads) % 2:
            raise ValueError("Head dimension must be even for rotary embedding.")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.base = float(base)

    def parameters(self):
        return []

    def forward(self, engine, x):
        return engine.rope(x, self.dim, self.heads, self.head_dim, self.base, backward=False)

    def backward(self, engine, dout):
        return engine.rope(dout, self.dim, self.heads, self.head_dim, self.base, backward=True)


class GroupedQueryAttention(Module):
    # 分组查询注意力：多个 query head 共享一组 key/value head。
    def __init__(self, engine, context, dim, heads, kv_heads, seed=0, rotary=None):
        _require_positive("context", context)
        _require_positive("dim", dim)
        _require_positive("heads", heads)
        _require_positive("kv_heads", kv_heads)
        if heads % kv_heads:
            raise ValueError("heads must be divisible by kv_heads.")
        if dim % heads:
            raise ValueError("dim must be divisible by heads.")
        self.context = context
        self.dim = dim
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = dim // heads
        self.rotary = rotary
        self.kv_dim = kv_heads * self.head_dim
        self.group = heads // kv_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        std = math.sqrt(1.0 / dim)
        self.wq = make_parameter(engine, dim, dim, std, seed)
        self.wk = make_parameter(engine, dim, self.kv_dim, std, seed + 1)
        self.wv = make_parameter(engine, dim, self.kv_dim, std, seed + 2)
        self.wo = make_parameter(engine, dim, dim, std, seed + 3)
        self.bq = make_parameter(engine, 1, dim, 0.0, seed + 4)
        self.bk = make_parameter(engine, 1, self.kv_dim, 0.0, seed + 5)
        self.bv = make_parameter(engine, 1, self.kv_dim, 0.0, seed + 6)
        self.bo = make_parameter(engine, 1, dim, 0.0, seed + 7)

    def parameters(self):
        return [self.wq, self.wk, self.wv, self.wo, self.bq, self.bk, self.bv, self.bo]

    def _projections(self, engine, x):
        q = engine.matmul(x, self.wq.value); engine.add_bias(q, self.bq.value)
        k = engine.matmul(x, self.wk.value); engine.add_bias(k, self.bk.value)
        v = engine.matmul(x, self.wv.value); engine.add_bias(v, self.bv.value)
        return q, k, v

    def _rotate(self, engine, head_tensor, backward=False):
        if self.rotary is None:
            return head_tensor
        # 每个 head 张量都是新分配的，旋转直接原地做。
        return engine.rope(
            head_tensor, self.head_dim, 1, self.head_dim,
            self.rotary.base, backward=backward, inplace=True,
        )

    def forward(self, engine, x):
        self._x = engine.clone(x)
        q, k, v = self._projections(engine, x)
        self._q_heads, self._k_heads, self._v_heads = [], [], []
        for head in range(self.heads):
            qo = head * self.head_dim
            qh = engine.zeros(self.context, self.head_dim)
            engine.copy_rect(q, 0, qo, qh, 0, 0, self.context, self.head_dim)
            self._q_heads.append(self._rotate(engine, qh))
        for head in range(self.kv_heads):
            ko = head * self.head_dim
            kh = engine.zeros(self.context, self.head_dim)
            vh = engine.zeros(self.context, self.head_dim)
            engine.copy_rect(k, 0, ko, kh, 0, 0, self.context, self.head_dim)
            engine.copy_rect(v, 0, ko, vh, 0, 0, self.context, self.head_dim)
            self._k_heads.append(self._rotate(engine, kh))
            self._v_heads.append(vh)
        self._probs = engine.zeros(self.heads * self.context, self.context)
        concat = engine.zeros(self.context, self.dim)
        for head in range(self.heads):
            kv = head // self.group
            qh, kh, vh = self._q_heads[head], self._k_heads[kv], self._v_heads[kv]
            scores = engine.matmul_nt(qh, kh)
            probs = engine.softmax_attn(scores, self.scale)
            engine.copy_rect(probs, 0, 0, self._probs, head * self.context, 0, self.context, self.context)
            out = engine.matmul(probs, vh)
            engine.copy_rect(out, 0, 0, concat, 0, head * self.head_dim, self.context, self.head_dim)
        result = engine.matmul(concat, self.wo.value)
        engine.add_bias(result, self.bo.value)
        self._concat = concat
        return result

    def backward(self, engine, dout):
        engine.axpy(self.wo.grad, engine.matmul_tn(self._concat, dout))
        engine.axpy(self.bo.grad, engine.bias_grad(dout))
        dconcat = engine.matmul_nt(dout, self.wo.value)
        dq = engine.zeros(self.context, self.dim)
        dk = engine.zeros(self.context, self.kv_dim)
        dv = engine.zeros(self.context, self.kv_dim)
        for head in range(self.heads):
            kv = head // self.group
            qh, kh, vh = self._q_heads[head], self._k_heads[kv], self._v_heads[kv]
            offset = head * self.head_dim
            doh = engine.zeros(self.context, self.head_dim)
            engine.copy_rect(dconcat, 0, offset, doh, 0, 0, self.context, self.head_dim)
            ph = engine.zeros(self.context, self.context)
            engine.copy_rect(self._probs, head * self.context, 0, ph, 0, 0, self.context, self.context)
            dp = engine.matmul_nt(doh, vh)
            ds = engine.softmax_attn_backward(ph, dp, self.scale)
            dvh = engine.matmul_tn(ph, doh)
            dqh = engine.matmul(ds, kh)
            dkh = engine.matmul_tn(ds, qh)
            dqh = self._rotate(engine, dqh, backward=True)
            dkh = self._rotate(engine, dkh, backward=True)
            engine.accum_rect(dqh, dq, 0, offset, self.context, self.head_dim)
            kv_offset = kv * self.head_dim
            engine.accum_rect(dkh, dk, 0, kv_offset, self.context, self.head_dim)
            engine.accum_rect(dvh, dv, 0, kv_offset, self.context, self.head_dim)
        engine.axpy(self.wq.grad, engine.matmul_tn(self._x, dq))
        engine.axpy(self.bq.grad, engine.bias_grad(dq))
        engine.axpy(self.wk.grad, engine.matmul_tn(self._x, dk))
        engine.axpy(self.bk.grad, engine.bias_grad(dk))
        engine.axpy(self.wv.grad, engine.matmul_tn(self._x, dv))
        engine.axpy(self.bv.grad, engine.bias_grad(dv))
        dx = engine.matmul_nt(dq, self.wq.value)
        engine.axpy(dx, engine.matmul_nt(dk, self.wk.value))
        engine.axpy(dx, engine.matmul_nt(dv, self.wv.value))
        return dx
