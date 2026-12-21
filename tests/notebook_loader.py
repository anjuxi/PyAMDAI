# 从字符项目 Notebook 读取定义单元，供回归测试复用同一份实现。
import ast;
import json;
import math;
import os;
import pickle;
import random;
import sys;
import time;
from array import array;
from pathlib import Path;


def _definition_only(source):
    # 只接受纯定义单元：导入、函数、类，以及字面量赋值。
    tree = ast.parse(source);
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            continue;
        if isinstance(node, ast.Assign):
            try:
                ast.literal_eval(node.value);
            except (ValueError, SyntaxError):
                return False;
            continue;
        return False;
    return True;


def _find_notebook():
    root = Path(__file__).resolve().parents[1];
    candidates = [];
    if os.environ.get("PYAMDAI_DEMO"):
        candidates.append(Path(os.environ["PYAMDAI_DEMO"]));
    candidates.extend([
        root / "demo",
        root.parent / "demo",
        root.parent / "项目" / "Clen1-char_LLM",
    ]);
    for directory in candidates:
        for name in ("Clen1-char_LLM.ipynb", "character_transformer.ipynb"):
            path = directory / name;
            if path.is_file():
                return path;
    raise FileNotFoundError("找不到字符模型示例 Notebook，可用 PYAMDAI_DEMO 指定目录。");


def load_notebook_definitions():
    path = _find_notebook();
    notebook = json.loads(path.read_text(encoding="utf-8"));
    # 依赖导入单元不带 project_code 标记，先把框架符号和常用标准库注入命名空间。
    import pyamdai;
    namespace = {name: getattr(pyamdai, name) for name in pyamdai.__all__};
    namespace.update({
        "math": math, "random": random, "json": json, "pickle": pickle,
        "time": time, "sys": sys, "Path": Path, "array": array,
    });
    cells = [];
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue;
        source = cell.get("source", "");
        if isinstance(source, list):
            source = "".join(source);
        cells.append((index, cell, source));
    tagged = [item for item in cells if "project_code" in item[1].get("metadata", {}).get("tags", [])];
    selected = tagged or [item for item in cells if _definition_only(item[2])];
    if not selected:
        raise RuntimeError("Notebook 里没有可执行的定义单元。");
    for index, _, source in selected:
        exec(compile(source, f"{path}#cell-{index}", "exec"), namespace);
    return namespace;
