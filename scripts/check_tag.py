"""Check that the tag in RELEASE_TAG is the version in pyproject.toml: `check_tag.py [--final]`.

With `--final`, a pre-release or development version fails too.
"""

import os
import sys
import tomllib
from pathlib import Path

from packaging.version import InvalidVersion
from packaging.version import Version

PROJECT = Path(__file__).parent.parent / 'pyproject.toml'


def problem(tag: str, version: str, final: bool) -> str | None:
    try:
        tagged = Version(tag.removeprefix('v'))
    except InvalidVersion:
        return f'The tag {tag!r} is not a version, such as v{version}.'
    if tagged != Version(version):
        return (
            f'The tag {tag!r} does not match the version {version!r} in pyproject.toml.'
        )
    if final and tagged.is_prerelease:
        return f'{version!r} is a pre-release or development version, which does not belong on PyPI.'
    return None


def main() -> None:
    if sys.argv[1:] not in ([], ['--final']):
        raise SystemExit(__doc__)
    tag = os.environ['RELEASE_TAG']
    version = tomllib.loads(PROJECT.read_text(encoding='utf-8'))['project']['version']
    if found := problem(tag, version, final='--final' in sys.argv):
        raise SystemExit(found)
    print(f'The tag {tag!r} matches the version {version!r}.')


if __name__ == '__main__':
    main()
