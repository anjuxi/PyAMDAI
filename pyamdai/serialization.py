# 通用参数保存和加载，只记录参数形状与数值，不绑定具体模型结构。
import struct;
from array import array;
from pathlib import Path;

V_参数魔数 = b"AMDAIWT1";
V_文件头格式 = "<8sI";
V_形状格式 = "<II";


def _parameter_list(parameters):
    # 功能：同时接受模块和参数可迭代对象。
    # 参数：parameters 是带 parameters() 的模块或参数序列。
    # 返回值：参数列表。
    return list(parameters.parameters() if hasattr(parameters, "parameters") else parameters);


def save_parameters(engine, parameters, path):
    # 功能：保存任意模块的参数形状和值。
    # 参数：parameters 是模块或参数序列，path 是目标文件。
    # 返回值：无，父目录不存在时自动创建。
    parameters = _parameter_list(parameters);
    target = Path(path);
    target.parent.mkdir(parents=True, exist_ok=True);
    with target.open("wb") as file:
        file.write(struct.pack(V_文件头格式, V_参数魔数, len(parameters)));
        for parameter in parameters:
            value = parameter.value;
            file.write(struct.pack(V_形状格式, value.rows, value.cols));
            file.write(array("f", engine.to_host(value)).tobytes());


def load_parameters(engine, parameters, path):
    # 功能：把通用参数文件加载到已有模块中。
    # 参数：parameters 必须与保存时的参数数量和形状一致。
    # 返回值：无，参数值原地替换，梯度保持不动。
    parameters = _parameter_list(parameters);
    data = Path(path).read_bytes();
    header_size = struct.calcsize(V_文件头格式);
    if len(data) < header_size:
        raise ValueError("参数文件过短。");
    magic, count = struct.unpack_from(V_文件头格式, data);
    if magic != V_参数魔数 or count != len(parameters):
        raise ValueError("参数文件格式或参数数量不匹配。");
    offset = header_size;
    for parameter in parameters:
        if offset + struct.calcsize(V_形状格式) > len(data):
            raise ValueError("参数文件缺少形状信息。");
        rows, cols = struct.unpack_from(V_形状格式, data, offset);
        offset += struct.calcsize(V_形状格式);
        if (rows, cols) != parameter.value.shape:
            raise ValueError("参数文件中的张量形状不匹配。");
        byte_count = rows * cols * 4;
        if offset + byte_count > len(data):
            raise ValueError("参数文件中的张量数据不完整。");
        values = array("f");
        values.frombytes(data[offset:offset + byte_count]);
        parameter.value = engine.from_host(values.tolist(), rows, cols);
        offset += byte_count;
    if offset != len(data):
        raise ValueError("参数文件末尾存在多余数据。");
