"""主机侧评估指标：输入是 Python 列表，不访问显存。"""


def _flatten(values):
    # 指标只关心标量序列，先把嵌套列表摊平。
    if isinstance(values, (list, tuple)):
        result = []
        for value in values:
            result.extend(_flatten(value))
        return result
    return [float(values)]
def accuracy(predictions, targets):
    # 预测既可以是类别编号，也可以是每行一个概率分布，取最大者作类别。
    if len(predictions) != len(targets) or not targets:
        raise ValueError("Accuracy requires non-empty predictions and targets of equal length.")
    correct = 0
    for prediction, target in zip(predictions, targets):
        if isinstance(prediction, (list, tuple)):
            if not prediction:
                raise ValueError("Probability predictions must not be empty.")
            prediction = max(range(len(prediction)), key=lambda index: prediction[index])
        correct += int(prediction == target)
    return correct / len(targets)
def mean_absolute_error(predictions, targets):
    # 先摊平再逐项比对，避免嵌套结构导致长度误判。
    pred = _flatten(predictions)
    target = _flatten(targets)
    if len(pred) != len(target) or not target:
        raise ValueError("MAE requires non-empty predictions and targets of equal length.")
    return sum(abs(a - b) for a, b in zip(pred, target)) / len(target)
def mean_squared_error(predictions, targets):
    pred = _flatten(predictions)
    target = _flatten(targets)
    if len(pred) != len(target) or not target:
        raise ValueError("MSE requires non-empty predictions and targets of equal length.")
    return sum((a - b) ** 2 for a, b in zip(pred, target)) / len(target)
def confusion_matrix(predictions, targets, num_classes=None):
    # 行是真实类别、列是预测类别，类别数缺省时由数据最大值推出。
    if len(predictions) != len(targets) or not targets:
        raise ValueError("Confusion matrix requires non-empty predictions and targets of equal length.")
    if num_classes is not None and (
        isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes <= 0
    ):
        raise ValueError("num_classes must be a positive int.")
    classes = num_classes if num_classes is not None else max(max(predictions), max(targets)) + 1
    matrix = [[0 for _ in range(classes)] for _ in range(classes)]
    for prediction, target in zip(predictions, targets):
        if (isinstance(prediction, bool) or isinstance(target, bool)
                or prediction != int(prediction) or target != int(target)):
            raise ValueError("Class indices must be integers.")
        prediction = int(prediction)
        target = int(target)
        if not 0 <= prediction < classes or not 0 <= target < classes:
            raise ValueError("Class index is outside the confusion matrix.")
        matrix[target][prediction] += 1
    return matrix
