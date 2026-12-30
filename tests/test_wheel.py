import sys
import zipfile
from pathlib import Path

import pytest
from poetry.core.masonry import api

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

import check_wheel  # noqa: E402


@pytest.fixture(scope='module')
def wheel(tmp_path_factory):
    folder = tmp_path_factory.mktemp('wheel')
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(ROOT)
        return folder / api.build_wheel(str(folder))


def test_wheel_is_complete_and_small_enough(wheel):
    assert check_wheel.problems(wheel) == []


def test_license_of_the_model_at_the_top_is_the_one_in_the_package():
    packaged = ROOT / 'src' / 'parakeet_110m' / 'models' / 'LICENSE'
    assert (ROOT / 'LICENSE.CC-BY-4.0').read_bytes() == packaged.read_bytes()


def test_wheel_that_is_too_big(wheel, monkeypatch):
    monkeypatch.setattr(check_wheel, 'LARGEST', wheel.stat().st_size - 1)
    assert 'PyPI allows' in check_wheel.problems(wheel)[0]


def test_wheel_without_model_and_licenses(tmp_path):
    path = tmp_path / 'parakeet_110m-0-py3-none-any.whl'
    with zipfile.ZipFile(path, 'w') as files:
        files.writestr('parakeet_110m/__init__.py', '')
    found = ' '.join(check_wheel.problems(path))
    assert all(name in found for name in ('models/LICENSE', 'models/NOTICE', '.gguf'))
