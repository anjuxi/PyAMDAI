# 从字符项目 Notebook 读取标记单元，供回归测试复用同一份实现。
import json;
import os;
from pathlib import Path;


def load_notebook_definitions():
    # 功能：执行 Notebook 中带有 project_code 标记的代码单元。
    # args：无，优先读取 PYAMDAI_DEMO 环境变量，其次查找项目内和同级 demo 目录。
    # 返回值：包含文本工具和 TransformerLM 的定义字典。
    root = Path(__file__).resolve().parents[1];
    candidates = [];
    if os.environ.get("PYAMDAI_DEMO"):
        candidates.append(Path(os.environ["PYAMDAI_DEMO"]));
    candidates.extend([root / "demo", root.parent / "demo"]);
    for directory in candidates:
        path = directory / "character_transformer.ipynb";
        if path.is_file():
            break;
    else:
        raise FileNotFoundError("找不到 character_transformer.ipynb，请把 demo 放在项目同级目录。");
    notebook = json.loads(path.read_text(encoding="utf-8"));
    namespace = {};
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code" or "project_code" not in cell.get("metadata", {}).get("tags", []):
            continue;
        source = cell.get("source", "");
        if isinstance(source, list):
            source = "".join(source);
        exec(compile(source, f"{path}#cell-{index}", "exec"), namespace);
    return namespace;
