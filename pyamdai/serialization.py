"""通用参数文件：魔数 + 参数个数 + 每个张量的形状和 FP32 数据。"""

import struct
from array import array
from pathlib import Path
WEIGHTS_MAGIC = b"AMDAIWT1"
HEADER_FMT = "<8sI"
SHAPE_FMT = "<II"
def _parameter_list(parameters):
    # 既接受模型对象，也接受已经取好的 Parameter 列表。
    return list(parameters.parameters() if hasattr(parameters, "parameters") else parameters)
def save_parameters(engine, parameters, path):
    # 按参数顺序写入形状和数据，文件本身不记录网络结构。
    parameters = _parameter_list(parameters)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as file:
        file.write(struct.pack(HEADER_FMT, WEIGHTS_MAGIC, len(parameters)))
        for parameter in parameters:
            value = parameter.value
            file.write(struct.pack(SHAPE_FMT, value.rows, value.cols))
            file.write(array("f", engine.to_host(value)).tobytes())
def load_parameters(engine, parameters, path):
    # 读回时逐项校验魔数、个数、形状与字节长度，避免错位装载。
    parameters = _parameter_list(parameters)
    data = Path(path).read_bytes()
    header_size = struct.calcsize(HEADER_FMT)
    if len(data) < header_size:
        raise ValueError("Parameter file is too short.")
    magic, count = struct.unpack_from(HEADER_FMT, data)
    if magic != WEIGHTS_MAGIC or count != len(parameters):
        raise ValueError("Parameter file format or parameter count mismatch.")
    offset = header_size
    for parameter in parameters:
        if offset + struct.calcsize(SHAPE_FMT) > len(data):
            raise ValueError("Parameter file is missing shape information.")
        rows, cols = struct.unpack_from(SHAPE_FMT, data, offset)
        offset += struct.calcsize(SHAPE_FMT)
        if (rows, cols) != parameter.value.shape:
            raise ValueError("Tensor shape in the parameter file does not match.")
        byte_count = rows * cols * 4
        if offset + byte_count > len(data):
            raise ValueError("Tensor data in the parameter file is incomplete.")
        values = array("f")
        values.frombytes(data[offset:offset + byte_count])
        parameter.value = engine.from_host(values.tolist(), rows, cols)
        offset += byte_count
    if offset != len(data):
        raise ValueError("Trailing data in the parameter file.")
