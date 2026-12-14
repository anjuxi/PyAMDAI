# 可训练参数与常用网络层，反向传播统一累加参数梯度并返回输入梯度。
import math;
import random;

from .module import Module;


class Parameter:
    def __init__(self, value, grad):
        # 功能：把参数值和同形梯度绑定在一起。
        # 参数：value 是参数张量，grad 是梯度张量。
        # 返回值：参数对象。
        self.value = value;
        self.grad = grad;


def make_parameter(engine, rows, cols, stddev, seed):
    # 功能：用正态分布创建参数，并分配全零梯度。
    # 参数：engine 是张量引擎，其余参数指定形状、标准差和随机种子。
    # 返回值：Parameter 对象。
    generator = random.Random(seed);
    values = [generator.gauss(0.0, stddev) for _ in range(rows * cols)] if stddev else [0.0] * (rows * cols);
    return Parameter(engine.from_host(values, rows, cols), engine.zeros(rows, cols));


class Linear(Module):
    def __init__(self, engine, in_dim, out_dim, stddev=None, seed=0):
        # 功能：创建 y=xW+b 线性层。
        # 参数：in_dim 和 out_dim 是输入输出宽度，stddev 可覆盖默认初始化标准差。
        # 返回值：线性层对象。
        self.in_dim = in_dim;
        self.out_dim = out_dim;
        weight_std = math.sqrt(1.0 / in_dim) if stddev is None else stddev;
        self.weight = make_parameter(engine, in_dim, out_dim, weight_std, seed);
        self.bias = make_parameter(engine, 1, out_dim, 0.0, seed + 1);

    def parameters(self):
        # 功能：按固定顺序列出本层参数。
        # 参数：无。
        # 返回值：权重和偏置组成的列表。
        return [self.weight, self.bias];

    def forward(self, engine, x):
        # 功能：执行线性变换并缓存输入。
        # 参数：x 为行数 x in_dim。
        # 返回值：行数 x out_dim 的输出。
        if x.cols != self.in_dim:
            raise ValueError("线性层输入宽度与权重不匹配。");
        self._x = x;
        result = engine.matmul(x, self.weight.value);
        engine.add_bias(result, self.bias.value);
        return result;

    def backward(self, engine, dout):
        # 功能：累加权重和偏置梯度，计算输入梯度。
        # 参数：dout 是输出梯度。
        # 返回值：输入梯度。
        engine.axpy(self.weight.grad, engine.matmul_tn(self._x, dout));
        engine.axpy(self.bias.grad, engine.bias_grad(dout));
        return engine.matmul_nt(dout, self.weight.value);


class LayerNorm(Module):
    def __init__(self, engine, dim):
        # 功能：创建层归一化，gamma 初始为一，beta 初始为零。
        # 参数：dim 是每行宽度。
        # 返回值：层归一化对象。
        self.gamma = Parameter(engine.from_host([1.0] * dim, 1, dim), engine.zeros(1, dim));
        self.beta = Parameter(engine.zeros(1, dim), engine.zeros(1, dim));

    def parameters(self):
        # 功能：列出 gamma 和 beta。
        # 参数：无。
        # 返回值：参数列表。
        return [self.gamma, self.beta];

    def forward(self, engine, x):
        # 功能：执行层归一化并缓存反向所需统计量。
        # 参数：x 是输入张量。
        # 返回值：归一化输出。
        self._x = engine.clone(x);
        result, self._mean, self._inv_std = engine.layernorm_forward(
            self._x, self.gamma.value, self.beta.value,
        );
        return result;

    def backward(self, engine, dout):
        # 功能：反向传播层归一化。
        # 参数：dout 是输出梯度。
        # 返回值：输入梯度，参数梯度原地累加。
        return engine.layernorm_backward(
            self._x, self.gamma.value, dout, self._mean, self._inv_std,
            self.gamma.grad, self.beta.grad,
        );


class Embedding(Module):
    def __init__(self, engine, num_embeddings, dim, stddev=0.02, seed=0):
        # 功能：创建通用嵌入查表层。
        # 参数：num_embeddings 是嵌入项数，dim 是每项维度。
        # 返回值：嵌入层对象。
        self.num_embeddings = num_embeddings;
        self.dim = dim;
        self.weight = make_parameter(engine, num_embeddings, dim, stddev, seed);

    def parameters(self):
        # 功能：返回嵌入表参数。
        # 参数：无。
        # 返回值：只含嵌入表的列表。
        return [self.weight];

    def forward(self, engine, indices):
        # 功能：按编号查询嵌入表。
        # 参数：indices 是 N x K 的编号浮点张量。
        # 返回值：N x (K*dim) 的嵌入张量。
        self._indices = indices;
        return engine.index_select(self.weight.value, indices);

    def backward(self, engine, dout):
        # 功能：把梯度散射回嵌入表。
        # 参数：dout 是嵌入输出梯度。
        # 返回值：None，因为离散编号不参与梯度传播。
        engine.index_select_backward(self.weight.grad, self._indices, dout);
        return None;


class CausalSelfAttention(Module):
    def __init__(self, engine, context, dim, heads, seed=0):
        # 功能：创建多头因果自注意力层。
        # 参数：context 是序列长度，dim 是总宽度，heads 是头数，seed 控制初始化。
        # 返回值：注意力层对象。
        if heads <= 0 or dim % heads:
            raise ValueError("注意力宽度必须能被头数整除。");
        self.context = context;
        self.dim = dim;
        self.heads = heads;
        self.head_dim = dim // heads;
        self.scale = 1.0 / math.sqrt(self.head_dim);
        stddev = math.sqrt(1.0 / dim);
        self.wq = make_parameter(engine, dim, dim, stddev, seed);
        self.wk = make_parameter(engine, dim, dim, stddev, seed + 1);
        self.wv = make_parameter(engine, dim, dim, stddev, seed + 2);
        self.wo = make_parameter(engine, dim, dim, stddev, seed + 3);
        self.bq = make_parameter(engine, 1, dim, 0.0, seed + 4);
        self.bk = make_parameter(engine, 1, dim, 0.0, seed + 5);
        self.bv = make_parameter(engine, 1, dim, 0.0, seed + 6);
        self.bo = make_parameter(engine, 1, dim, 0.0, seed + 7);

    def parameters(self):
        # 功能：按投影权重、投影偏置的顺序列出参数。
        # 参数：无。
        # 返回值：八个参数对象组成的列表。
        return [self.wq, self.wk, self.wv, self.wo, self.bq, self.bk, self.bv, self.bo];

    def forward(self, engine, x):
        # 功能：完成投影、分头注意力、拼接和输出投影。
        # 参数：x 为 context x dim。
        # 返回值：context x dim 的注意力输出。
        if x.shape != (self.context, self.dim):
            raise ValueError("注意力输入必须是 context x dim。");
        self._x = engine.clone(x);
        self._q = engine.matmul(x, self.wq.value);
        engine.add_bias(self._q, self.bq.value);
        self._k = engine.matmul(x, self.wk.value);
        engine.add_bias(self._k, self.bk.value);
        self._v = engine.matmul(x, self.wv.value);
        engine.add_bias(self._v, self.bv.value);
        self._probs = engine.zeros(self.heads * self.context, self.context);
        self._concat = engine.zeros(self.context, self.dim);
        self._q_heads = [];
        self._k_heads = [];
        self._v_heads = [];
        for head in range(self.heads):
            offset = head * self.head_dim;
            qh = engine.zeros(self.context, self.head_dim);
            kh = engine.zeros(self.context, self.head_dim);
            vh = engine.zeros(self.context, self.head_dim);
            engine.copy_rect(self._q, 0, offset, qh, 0, 0, self.context, self.head_dim);
            engine.copy_rect(self._k, 0, offset, kh, 0, 0, self.context, self.head_dim);
            engine.copy_rect(self._v, 0, offset, vh, 0, 0, self.context, self.head_dim);
            scores = engine.matmul_nt(qh, kh);
            head_probs = engine.softmax_attn(scores, self.scale);
            engine.copy_rect(head_probs, 0, 0, self._probs, head * self.context, 0, self.context, self.context);
            head_out = engine.matmul(head_probs, vh);
            engine.copy_rect(head_out, 0, 0, self._concat, 0, offset, self.context, self.head_dim);
            self._q_heads.append(qh);
            self._k_heads.append(kh);
            self._v_heads.append(vh);
        result = engine.matmul(self._concat, self.wo.value);
        engine.add_bias(result, self.bo.value);
        return result;

    def backward(self, engine, dout):
        # 功能：沿注意力计算图反向传播。
        # 参数：dout 为 context x dim 的输出梯度。
        # 返回值：输入梯度，所有参数梯度原地累加。
        engine.axpy(self.wo.grad, engine.matmul_tn(self._concat, dout));
        engine.axpy(self.bo.grad, engine.bias_grad(dout));
        dconcat = engine.matmul_nt(dout, self.wo.value);
        dq = engine.zeros(self.context, self.dim);
        dk = engine.zeros(self.context, self.dim);
        dv = engine.zeros(self.context, self.dim);
        for head in range(self.heads):
            offset = head * self.head_dim;
            doh = engine.zeros(self.context, self.head_dim);
            engine.copy_rect(dconcat, 0, offset, doh, 0, 0, self.context, self.head_dim);
            ph = engine.zeros(self.context, self.context);
            engine.copy_rect(self._probs, head * self.context, 0, ph, 0, 0, self.context, self.context);
            dp = engine.matmul_nt(doh, self._v_heads[head]);
            ds = engine.softmax_attn_backward(ph, dp, self.scale);
            dvh = engine.matmul_tn(ph, doh);
            dqh = engine.matmul(ds, self._k_heads[head]);
            dkh = engine.matmul_tn(ds, self._q_heads[head]);
            engine.accum_rect(dqh, dq, 0, offset, self.context, self.head_dim);
            engine.accum_rect(dkh, dk, 0, offset, self.context, self.head_dim);
            engine.accum_rect(dvh, dv, 0, offset, self.context, self.head_dim);
        engine.axpy(self.wq.grad, engine.matmul_tn(self._x, dq));
        engine.axpy(self.wk.grad, engine.matmul_tn(self._x, dk));
        engine.axpy(self.wv.grad, engine.matmul_tn(self._x, dv));
        engine.axpy(self.bq.grad, engine.bias_grad(dq));
        engine.axpy(self.bk.grad, engine.bias_grad(dk));
        engine.axpy(self.bv.grad, engine.bias_grad(dv));
        dx = engine.matmul_nt(dq, self.wq.value);
        engine.axpy(dx, engine.matmul_nt(dk, self.wk.value));
        engine.axpy(dx, engine.matmul_nt(dv, self.wv.value));
        return dx;


class TransformerBlock(Module):
    def __init__(self, engine, context, dim, heads, hidden, seed=0):
        # 功能：创建带两个残差分支的 Transformer 块。
        # 参数：hidden 是前馈层宽度，其余参数与注意力层一致。
        # 返回值：Transformer 块对象。
        self.ln1 = LayerNorm(engine, dim);
        self.attn = CausalSelfAttention(engine, context, dim, heads, seed);
        self.ln2 = LayerNorm(engine, dim);
        self.up = Linear(engine, dim, hidden, math.sqrt(2.0 / dim), seed + 10);
        self.down = Linear(engine, hidden, dim, math.sqrt(2.0 / hidden), seed + 20);

    def parameters(self):
        # 功能：按计算顺序收集块内全部参数。
        # 参数：无。
        # 返回值：参数列表。
        return self.ln1.parameters() + self.attn.parameters() + self.ln2.parameters() + self.up.parameters() + self.down.parameters();

    def forward(self, engine, x):
        # 功能：执行 LN-注意力-残差和 LN-前馈-残差。
        # 参数：x 为 context x dim。
        # 返回值：同形状输出。
        h1 = self.ln1.forward(engine, x);
        attn_out = self.attn.forward(engine, h1);
        r1 = engine.clone(x);
        engine.axpy(r1, attn_out);
        h2 = self.ln2.forward(engine, r1);
        self._pre_gelu = self.up.forward(engine, h2);
        gelu_out = engine.clone(self._pre_gelu);
        engine.gelu(gelu_out);
        ffn_out = self.down.forward(engine, gelu_out);
        result = engine.clone(r1);
        engine.axpy(result, ffn_out);
        return result;

    def backward(self, engine, dout):
        # 功能：反向穿过前馈、注意力和两条残差路径。
        # 参数：dout 是块输出梯度。
        # 返回值：块输入梯度。
        dh2 = self.down.backward(engine, engine.clone(dout));
        engine.gelu_backward(self._pre_gelu, dh2);
        dr1_ffn = self.up.backward(engine, dh2);
        dr1_ln2 = self.ln2.backward(engine, dr1_ffn);
        dr1 = engine.clone(dout);
        engine.axpy(dr1, dr1_ln2);
        dh1 = self.attn.backward(engine, dr1);
        dx_ln1 = self.ln1.backward(engine, dh1);
        dx = engine.clone(dr1);
        engine.axpy(dx, dx_ln1);
        return dx;
