# 通用框架功能测试：激活、损失、组网、优化器、数据、指标和args读写。
import math;
import sys;
import tempfile;
from pathlib import Path;

sys.path.insert(0, str(Path(__file__).resolve().parents[1]));

from pyamdai import (
    SGD, AdamW, BCELoss, CrossEntropyLoss, DataLoader, Dropout, Embedding, GELU,
    Linear, MSELoss, Parameter, ReLU, Sequential, Sigmoid, Softmax, Tanh,
    TensorDataset, accuracy, clip_grad_norm, confusion_matrix, load_parameters,
    mean_absolute_error, mean_squared_error, save_parameters,
);
from pyamdai.tensor import Engine;


def require(condition, name):
    # 功能：断言一项功能检查并打印结果。
    # args：condition 是布尔结果，name 是检查name。
    # 返回值：无，failures时抛出 AssertionError。
    if not condition:
        raise AssertionError(f"{name} 未通过。");
    print(f"[校验] {name} 通过！");


def close_enough(got, want, tolerance=2e-5):
    # 功能：判断浮点结果是否足够接近。
    # args：got 和 want 是结果，tolerance 是绝对容差。
    # 返回值：布尔值。
    return abs(got - want) <= tolerance;


def test_activations(engine):
    # 功能：对新增激活层做中心差分梯度检查。
    # args：engine 是张量引擎。
    # 返回值：无。
    x_values = [-1.2, -0.3, 0.4, 0.7, 1.1, -0.8];
    dout_values = [0.2, -0.4, 0.7, 0.5, -0.1, 0.9];
    for layer in [ReLU(), GELU(), Sigmoid(), Tanh(), Softmax()]:
        x = engine.from_host(x_values, 2, 3);
        dout = engine.from_host(dout_values, 2, 3);
        layer.forward(engine, x);
        dx_host = engine.to_host(layer.backward(engine, dout));
        index = max(range(len(dx_host)), key=lambda item: abs(dx_host[item]));

        def loss_of(values):
            # 功能：计算激活输出与固定权重的点积。
            # args：values 是主机输入。
            # 返回值：标量损失。
            output = layer.forward(engine, engine.from_host(values, 2, 3));
            return sum(a * b for a, b in zip(engine.to_host(output), dout_values));

        xp = list(x_values);
        xm = list(x_values);
        xp[index] += 1e-2;
        xm[index] -= 1e-2;
        numeric = (loss_of(xp) - loss_of(xm)) / 2e-2;
        require(close_enough(dx_host[index], numeric, 3e-3), f"{type(layer).__name__} 反向梯度");
    sigmoid = Sigmoid();
    output = engine.to_host(sigmoid.forward(engine, engine.from_host([0.0], 1, 1)))[0];
    require(close_enough(output, 0.5), "Sigmoid 前向");


def test_losses(engine):
    # 功能：验证 MSE、BCE 和分类交叉熵的损失与梯度。
    # args：engine 是张量引擎。
    # 返回值：无。
    pred = engine.from_host([1.0, 2.0, 3.0, 4.0], 2, 2);
    target = engine.from_host([0.0, 2.5, 2.0, 5.0], 2, 2);
    mse = MSELoss();
    loss = mse.forward(engine, pred, target);
    require(close_enough(loss, 0.8125), "MSE 前向");
    expected = [0.5, -0.25, 0.5, -0.5];
    require(all(close_enough(a, b) for a, b in zip(engine.to_host(mse.backward(engine)), expected)), "MSE 反向");
    probs = engine.from_host([0.2, 0.8, 0.7, 0.4], 2, 2);
    labels = engine.from_host([0.0, 1.0, 1.0, 0.0], 2, 2);
    bce = BCELoss();
    loss = bce.forward(engine, probs, labels);
    expected_loss = -sum(math.log(value) for value in [0.8, 0.8, 0.7, 0.6]) / 4;
    require(close_enough(loss, expected_loss), "BCE 前向");
    expected = [(0.2 - 0.0) / (0.2 * 0.8) / 4, (0.8 - 1.0) / (0.8 * 0.2) / 4,
                (0.7 - 1.0) / (0.7 * 0.3) / 4, (0.4 - 0.0) / (0.4 * 0.6) / 4];
    require(all(close_enough(a, b) for a, b in zip(engine.to_host(bce.backward(engine)), expected)), "BCE 反向");
    logits = engine.from_host([1.0, 2.0, 0.5, 0.2, 1.5, 0.1], 2, 3);
    targets = engine.from_host([1.0, 0.0], 2, 1);
    ce = CrossEntropyLoss();
    loss = ce.forward(engine, logits, targets);
    require(math.isfinite(loss) and loss > 0, "交叉熵前向");
    grad = engine.to_host(ce.backward(engine));
    require(close_enough(sum(grad), 0.0), "交叉熵反向");


def test_module_and_dropout(engine):
    # 功能：验证顺序组网、状态切换和 Dropout 行为。
    # args：engine 是张量引擎。
    # 返回值：无。
    model = Sequential(Linear(engine, 3, 4, seed=1), Tanh(), Linear(engine, 4, 2, seed=2));
    x = engine.from_host([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 2, 3);
    output = model(engine, x);
    require(output.shape == (2, 2) and len(model.parameters()) == 4, "Sequential 组网");
    dout = engine.from_host([1.0] * 4, 2, 2);
    require(model.backward(engine, dout).shape == (2, 3), "Sequential 反向");
    dropout = Dropout(0.5, 7);
    ones = engine.from_host([1.0] * 32, 1, 32);
    dropped = engine.to_host(dropout(engine, ones));
    require(any(value == 0.0 for value in dropped) and any(value == 2.0 for value in dropped), "Dropout 训练状态");
    dropout.eval();
    require(engine.to_host(dropout(engine, ones)) == [1.0] * 32, "Dropout 评估状态");
    model.eval();
    require(not model.training and all(not layer.training for layer in model.layers), "模块评估状态传播");


def test_embedding_and_optimizers(engine):
    # 功能：验证嵌入层、SGD、AdamW 和梯度裁剪。
    # args：engine 是张量引擎。
    # 返回值：无。
    embedding = Embedding(engine, 5, 3, seed=4);
    indices = engine.from_host([1.0, 2.0], 2, 1);
    output = embedding.forward(engine, indices);
    require(output.shape == (2, 3), "Embedding 前向");
    embedding.backward(engine, engine.from_host([1.0] * 6, 2, 3));
    grad = engine.to_host(embedding.weight.grad);
    require(all(value == 0.0 for value in grad[:3]) and all(value == 1.0 for value in grad[3:9]), "Embedding 反向");
    parameter = Parameter(engine.from_host([1.0, 2.0], 1, 2), engine.from_host([0.5, -0.5], 1, 2));
    optimizer = SGD(engine, [parameter], momentum=0.9);
    optimizer.step(engine, 0.1, 1);
    require(all(close_enough(a, b) for a, b in zip(engine.to_host(parameter.value), [0.95, 2.05])), "SGD 动量更新");
    decayed = Parameter(engine.from_host([1.0], 1, 1), engine.zeros(1, 1));
    adamw = AdamW(engine, [decayed], weight_decay=0.1);
    adamw.step(engine, 0.1, 1);
    require(close_enough(engine.to_host(decayed.value)[0], 0.99), "AdamW 解耦衰减");
    clipped = Parameter(engine.zeros(1, 2), engine.from_host([3.0, 4.0], 1, 2));
    norm = clip_grad_norm(engine, [clipped], 1.0);
    require(close_enough(norm, 5.0), "梯度范数计算");
    require(all(close_enough(a, b) for a, b in zip(engine.to_host(clipped.grad), [0.6, 0.8])), "梯度裁剪");
    require(close_enough(engine.sum_squares(clipped.grad), 1.0), "平方和归约");


def test_data_metrics_and_serialization(engine):
    # 功能：验证数据批处理、指标和通用args文件。
    # args：engine 是张量引擎。
    # 返回值：无。
    dataset = TensorDataset([0, 1, 2, 3, 4], [0, 2, 4, 6, 8]);
    loader = DataLoader(dataset, 2, shuffle=False);
    batches = list(loader);
    require(len(batches) == 3 and batches[0] == ([0, 1], [0, 2]) and batches[-1] == ([4], [8]), "DataLoader 批处理");
    shuffled_a = list(DataLoader(dataset, 5, shuffle=True, seed=3));
    shuffled_b = list(DataLoader(dataset, 5, shuffle=True, seed=3));
    require(shuffled_a == shuffled_b, "DataLoader 可复现乱序");
    require(accuracy([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]], [1, 0, 0]) == 2 / 3, "准确率指标");
    require(mean_absolute_error([1.0, 2.0], [0.0, 4.0]) == 1.5, "MAE 指标");
    require(mean_squared_error([1.0, 2.0], [0.0, 4.0]) == 2.5, "MSE 指标");
    require(confusion_matrix([0, 1, 1], [0, 1, 0]) == [[1, 1], [0, 1]], "混淆矩阵");
    model = Linear(engine, 3, 2, seed=9);
    expected = [engine.to_host(item.value) for item in model.parameters()];
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "parameters.bin";
        save_parameters(engine, model, path);
        for parameter in model.parameters():
            engine.fill(parameter.value, 0.0);
        load_parameters(engine, model, path);
        restored = [engine.to_host(item.value) for item in model.parameters()];
    require(all(a == b for group_a, group_b in zip(expected, restored) for a, b in zip(group_a, group_b)), "通用args保存加载");


def main():
    # 功能：运行全部通用功能检查。
    # args：无。
    # 返回值：成功为零。
    with Engine() as engine:
        test_activations(engine);
        test_losses(engine);
        test_module_and_dropout(engine);
        test_embedding_and_optimizers(engine);
        test_data_metrics_and_serialization(engine);
    print("✅ 通用框架功能测试全部通过！");
    return 0;


if __name__ == "__main__":
    raise SystemExit(main());
