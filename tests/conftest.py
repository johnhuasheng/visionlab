"""测试在独立的临时工作目录中运行，不触碰用户数据。"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["VISIONLAB_HOME"] = tempfile.mkdtemp(prefix="visionlab_test_")

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def demo() -> Path:
    from visionlab.demos.synthetic import ensure_demo_data

    return ensure_demo_data()
