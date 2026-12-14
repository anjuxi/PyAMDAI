# 常用主机端评估指标，输入可以是列表或其他数值序列。


def _flatten(values):
    # 功能：递归展开嵌套数值序列。
    # 参数：values 是列表、元组或数值。
    # 返回值：扁平浮点列表。
    if isinstance(values, (list, tuple)):
        result = [];
        for value in values:
            result.extend(_flatten(value));
        return result;
    return [float(values)];


def accuracy(predictions, targets):
    # 功能：计算分类准确率。
    # 参数：predictions 可以是类别编号或逐样本概率行，targets 是类别编号。
    # 返回值：[0, 1] 范围内的准确率。
    if len(predictions) != len(targets) or not targets:
        raise ValueError("准确率的预测和目标必须非空且等长。");
    correct = 0;
    for prediction, target in zip(predictions, targets):
        if isinstance(prediction, (list, tuple)):
            prediction = max(range(len(prediction)), key=lambda index: prediction[index]);
        correct += int(prediction == target);
    return correct / len(targets);


def mean_absolute_error(predictions, targets):
    # 功能：计算平均绝对误差。
    # 参数：predictions 和 targets 是形状对应的数值序列。
    # 返回值：非负浮点误差。
    pred = _flatten(predictions);
    target = _flatten(targets);
    if len(pred) != len(target) or not target:
        raise ValueError("MAE 的预测和目标必须非空且等长。");
    return sum(abs(a - b) for a, b in zip(pred, target)) / len(target);


def mean_squared_error(predictions, targets):
    # 功能：计算主机序列的均方误差。
    # 参数：predictions 和 targets 是形状对应的数值序列。
    # 返回值：非负浮点误差。
    pred = _flatten(predictions);
    target = _flatten(targets);
    if len(pred) != len(target) or not target:
        raise ValueError("MSE 的预测和目标必须非空且等长。");
    return sum((a - b) ** 2 for a, b in zip(pred, target)) / len(target);


def confusion_matrix(predictions, targets, num_classes=None):
    # 功能：计算行是真实类别、列是预测类别的混淆矩阵。
    # 参数：predictions 和 targets 是类别编号，num_classes 可显式指定类别数。
    # 返回值：二维整数列表。
    if len(predictions) != len(targets) or not targets:
        raise ValueError("混淆矩阵的预测和目标必须非空且等长。");
    classes = num_classes if num_classes is not None else max(max(predictions), max(targets)) + 1;
    matrix = [[0 for _ in range(classes)] for _ in range(classes)];
    for prediction, target in zip(predictions, targets):
        if not 0 <= prediction < classes or not 0 <= target < classes:
            raise ValueError("类别编号超出混淆矩阵范围。");
        matrix[target][prediction] += 1;
    return matrix;
