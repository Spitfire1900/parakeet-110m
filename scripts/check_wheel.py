"""Check that a wheel has the model and its license, and that PyPI would take it: `check_wheel.py dist/*.whl`."""

import hashlib
import sys
import zipfile
from pathlib import Path

from fetch_model import NAME
from fetch_model import SHA256

#: PyPI's limit for one file.
LARGEST = 100 * 1024 * 1024


def problems(wheel: Path) -> list[str]:
    found = []
    if not wheel.name.endswith('-py3-none-any.whl'):
        found.append('is not a py3-none-any wheel')
    if wheel.stat().st_size > LARGEST:
        found.append(f'has {wheel.stat().st_size:,} bytes, PyPI allows {LARGEST:,}')
    with zipfile.ZipFile(wheel) as files:
        names = files.namelist()
        for name in 'LICENSE', 'NOTICE':
            path = f'parakeet_110m/models/{name}'
            if path not in names or not files.read(path).strip():
                found.append(f'lacks {path}')
        if not any(name.endswith('.dist-info/licenses/LICENSE') for name in names):
            found.append('lacks the license of the code')
        model = f'parakeet_110m/models/{NAME}'
        if model not in names:
            found.append(f'lacks {model}')
        elif hashlib.sha256(files.read(model)).hexdigest() != SHA256:
            found.append(f'has another {model} than the pinned one')
    return found


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    failed = False
    for wheel in map(Path, sys.argv[1:]):
        found = problems(wheel)
        failed |= bool(found)
        for problem in found:
            print(f'{wheel.name} {problem}')
        if not found:
            print(f'{wheel.name} is fine: {wheel.stat().st_size:,} bytes')
    raise SystemExit(failed)


if __name__ == '__main__':
    main()
