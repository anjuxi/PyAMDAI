"""把同级 PyAMDC 挂到导入路径；切回包管理时删掉本文件即可。"""

import sys
from pathlib import Path

_SIBLING = "PyAMDC"
_PACKAGE = "pyamdc"
_bootstrapped = False


def ensure_sibling_pyamdc() -> None:
    """在依赖 pyamdc 的模块导入前，把同级后端加入 sys.path（幂等）。"""
    global _bootstrapped
    if _bootstrapped:
        return
    package_root = Path(__file__).resolve().parent
    workspace_root = package_root.parents[1]
    sibling = workspace_root / _SIBLING
    if not (sibling / _PACKAGE / "__init__.py").is_file():
        raise ImportError(
            "PyAMDC backend not found; expected sibling package at "
            f"'{sibling / _PACKAGE}'. Keep 'PyAMDC' next to 'PyAMDAI', "
            "or remove the local bootstrap to use an installed distribution."
        )
    entry = str(sibling)
    if entry not in sys.path:
        sys.path.insert(0, entry)
    _bootstrapped = True
