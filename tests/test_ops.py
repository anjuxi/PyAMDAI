# 数值自检：对照 CPU 参考结果和中心差分，验证前向与反向传播。
import math;
import random;
import sys;
from pathlib import Path;

sys.path.insert(0, str(Path(__file__).resolve().parents[1]));

from notebook_loader import load_notebook_definitions;
from pyamdai.layers import CausalSelfAttention;
from pyamdai.tensor import Engine;

TransformerLM = load_notebook_definitions()["TransformerLM"];

failures = [];


def relative_error(got, want):
    return abs(got - want) / (abs(want) + 1e-4);


def check(name, error, tolerance):
    passed = math.isfinite(error) and error <= tolerance;
    print(f"[校验] {name:<30} 误差 {error:.3e} | 容差 {tolerance:.1e} | {'通过' if passed else '超差'}！");
    if not passed:
        failures.append(name);


def random_values(count, stddev, seed):
    generator = random.Random(seed);
    return [generator.gauss(0.0, stddev) for _ in range(count)];


def max_index(values):
    return max(range(len(values)), key=lambda index: abs(values[index]));


def test_gemm(engine):
    m, k, n = 8, 6, 5;
    a_values = random_values(m * k, 1.0, 1);
    b_values = random_values(k * n, 1.0, 2);
    a = engine.from_host(a_values, m, k);
    b = engine.from_host(b_values, k, n);
    got = engine.to_host(engine.matmul(a, b));
    want = [];
    for row in range(m):
        for col in range(n):
            want.append(sum(a_values[row * k + inner] * b_values[inner * n + col] for inner in range(k)));
    check("GEMM", max(relative_error(g, w) for g, w in zip(got, want)), 2e-3);


def test_gelu(engine):
    host = [index * 0.25 for index in range(-12, 13)];
    z = engine.from_host(host, 1, len(host));
    activated = engine.clone(z);
    engine.gelu(activated);
    got = engine.to_host(activated);
    want = [0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0))) for x in host];
    check("GELU 前向", max(relative_error(g, w) for g, w in zip(got, want)), 2e-3);
    dz = engine.from_host([1.0] * len(host), 1, len(host));
    engine.gelu_backward(z, dz);
    grads = engine.to_host(dz);
    step = 1e-3;
    numeric = [];
    for x in host:
        left = 0.5 * (x - step) * (1.0 + math.erf((x - step) / math.sqrt(2.0)));
        right = 0.5 * (x + step) * (1.0 + math.erf((x + step) / math.sqrt(2.0)));
        numeric.append((right - left) / (2.0 * step));
    check("GELU 反向", max(relative_error(g, w) for g, w in zip(grads, numeric)), 2e-2);


def test_layernorm(engine):
    rows, cols = 4, 8;
    x_values = random_values(rows * cols, 1.0, 3);
    gamma_values = random_values(cols, 0.5, 4);
    beta_values = random_values(cols, 0.2, 5);
    x = engine.from_host(x_values, rows, cols);
    gamma = engine.from_host(gamma_values, 1, cols);
    beta = engine.from_host(beta_values, 1, cols);
    y, mean, inv_std = engine.layernorm_forward(x, gamma, beta);
    got = engine.to_host(y);
    want = [];
    for row in range(rows):
        source = x_values[row * cols:(row + 1) * cols];
        average = sum(source) / cols;
        inv = 1.0 / math.sqrt(sum((value - average) ** 2 for value in source) / cols + 1e-5);
        want.extend((value - average) * inv * gamma_values[col] + beta_values[col] for col, value in enumerate(source));
    check("LayerNorm 前向", max(relative_error(g, w) for g, w in zip(got, want)), 2e-3);
    weights = [0.1 + 0.3 * row - 0.1 * col for row in range(rows) for col in range(cols)];
    dout = engine.from_host(weights, rows, cols);
    dgamma = engine.zeros(1, cols);
    dbeta = engine.zeros(1, cols);
    dx = engine.layernorm_backward(x, gamma, dout, mean, inv_std, dgamma, dbeta);

    def loss_of(xv, gv, bv):
        lx = engine.from_host(xv, rows, cols);
        lg = engine.from_host(gv, 1, cols);
        lb = engine.from_host(bv, 1, cols);
        ly, _, _ = engine.layernorm_forward(lx, lg, lb);
        return sum(value * weight for value, weight in zip(engine.to_host(ly), weights));

    dx_host = engine.to_host(dx);
    dx_index = max_index(dx_host);
    step = 1e-2;
    xp = list(x_values);
    xm = list(x_values);
    xp[dx_index] += step;
    xm[dx_index] -= step;
    numeric = (loss_of(xp, gamma_values, beta_values) - loss_of(xm, gamma_values, beta_values)) / (2.0 * step);
    check("LayerNorm 输入梯度", relative_error(dx_host[dx_index], numeric), 2e-2);
    gp = list(gamma_values);
    gm = list(gamma_values);
    gp[2] += step;
    gm[2] -= step;
    numeric = (loss_of(x_values, gp, beta_values) - loss_of(x_values, gm, beta_values)) / (2.0 * step);
    check("LayerNorm gamma 梯度", relative_error(engine.to_host(dgamma)[2], numeric), 2e-2);
    bp = list(beta_values);
    bm = list(beta_values);
    bp[4] += step;
    bm[4] -= step;
    numeric = (loss_of(x_values, gamma_values, bp) - loss_of(x_values, gamma_values, bm)) / (2.0 * step);
    check("LayerNorm beta 梯度", relative_error(engine.to_host(dbeta)[4], numeric), 2e-2);


def test_attention(engine):
    context, dim, heads = 4, 8, 2;
    layer = CausalSelfAttention(engine, context, dim, heads, 31);
    x_values = random_values(context * dim, 0.5, 32);

    def loss_of(values):
        x = engine.from_host(values, context, dim);
        out = layer.forward(engine, x);
        return sum(0.5 * value * value for value in engine.to_host(out));

    x = engine.from_host(x_values, context, dim);
    out = layer.forward(engine, x);
    dx = layer.backward(engine, engine.clone(out));

    def numeric_param(parameter, index):
        saved = engine.to_host(parameter.value);
        plus = list(saved);
        minus = list(saved);
        plus[index] += 1e-2;
        minus[index] -= 1e-2;
        parameter.value = engine.from_host(plus, parameter.value.rows, parameter.value.cols);
        right = loss_of(x_values);
        parameter.value = engine.from_host(minus, parameter.value.rows, parameter.value.cols);
        left = loss_of(x_values);
        parameter.value = engine.from_host(saved, parameter.value.rows, parameter.value.cols);
        return (right - left) / 2e-2;

    for name, parameter, index in [("注意力 Wq", layer.wq, 12), ("注意力 Wv", layer.wv, 19), ("注意力偏置", layer.bq, 5)]:
        analytic = engine.to_host(parameter.grad)[index];
        check(name, relative_error(analytic, numeric_param(parameter, index)), 3e-2);
    dx_host = engine.to_host(dx);
    dx_index = max_index(dx_host);
    xp = list(x_values);
    xm = list(x_values);
    xp[dx_index] += 1e-2;
    xm[dx_index] -= 1e-2;
    numeric = (loss_of(xp) - loss_of(xm)) / 2e-2;
    check("注意力输入梯度", relative_error(dx_host[dx_index], numeric), 3e-2);


def test_transformer(engine):
    model = TransformerLM(engine, 4, 8, 2, 1, 16, 10);
    index = engine.from_host([1.0, 2.0, 3.0, 4.0], 4, 1);
    target = engine.from_host([2.0, 3.0, 4.0, 5.0], 4, 1);

    def loss_of():
        logits = model.forward(engine, index);
        _, losses = engine.softmax_ce_forward(logits, target);
        return sum(engine.to_host(losses)) / model.context;

    for parameter in model.parameters():
        engine.fill(parameter.grad, 0.0);
    logits = model.forward(engine, index);
    probs, _ = engine.softmax_ce_forward(logits, target);
    model.backward(engine, engine.softmax_ce_backward(probs, target));

    def numeric(parameter, element):
        saved = engine.to_host(parameter.value);
        plus = list(saved);
        minus = list(saved);
        plus[element] += 1e-2;
        minus[element] -= 1e-2;
        parameter.value = engine.from_host(plus, parameter.value.rows, parameter.value.cols);
        right = loss_of();
        parameter.value = engine.from_host(minus, parameter.value.rows, parameter.value.cols);
        left = loss_of();
        parameter.value = engine.from_host(saved, parameter.value.rows, parameter.value.cols);
        return (right - left) / 2e-2;

    for name, parameter in [("词嵌入", model.embedding), ("位置表", model.position)]:
        grad = engine.to_host(parameter.grad);
        element = max_index(grad);
        check(f"Transformer {name}", relative_error(grad[element], numeric(parameter, element)), 5e-2);
    for name, parameter, element in [
        ("Transformer Wq", model.blocks[0].attn.wq, 12),
        ("Transformer 前馈", model.blocks[0].up.weight, 3),
        ("Transformer 末端归一化", model.lnf.gamma, 5),
        ("Transformer 输出头", model.head.weight, 27),
    ]:
        analytic = engine.to_host(parameter.grad)[element];
        check(name, relative_error(analytic, numeric(parameter, element)), 5e-2);


def main():
    with Engine() as engine:
        print(f"AMDAI 算子自检 | 设备 {engine.info.device_name}！");
        print("——" * 50);
        test_gemm(engine);
        test_gelu(engine);
        test_layernorm(engine);
        test_attention(engine);
        test_transformer(engine);
    print("——" * 50);
    if failures:
        print(f"[未通过] 共 {len(failures)} 项超差：{'、'.join(failures)}！");
        return 1;
    print("✅ 全部算子校验通过！");
    return 0;


if __name__ == "__main__":
    raise SystemExit(main());
