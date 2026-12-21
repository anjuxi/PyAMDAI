"""pytest 共享夹具：提供一个模块级 Engine。"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pyamdai import Engine


@pytest.fixture(scope="module")
def engine():
    instance = Engine()
    yield instance
    instance.close()
