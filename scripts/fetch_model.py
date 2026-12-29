"""Download the model that goes into the wheel. Run once before `poetry build -f wheel`."""

import hashlib
import urllib.request
from pathlib import Path

NAME = 'parakeet-tdt_ctc-110m-Q4_K_M.gguf'
REVISION = '1c3f0d5378fdd358905cc410a93ed9e64f52d170'
SHA256 = '486414fd90185a8c8a4ced7c123cfb133ff4f7958426c6b8bd9049946b56b448'
URL = f'https://huggingface.co/handy-computer/parakeet-tdt_ctc-110m-gguf/resolve/{REVISION}/{NAME}'
TARGET = Path(__file__).parent.parent / 'src' / 'parakeet_110m' / 'models' / NAME


def main():
    if not TARGET.is_file():
        partial = TARGET.with_suffix('.part')
        urllib.request.urlretrieve(URL, partial)
        partial.replace(TARGET)
    if hashlib.sha256(TARGET.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(
            f'{TARGET} does not match the pinned checksum; delete it and retry.'
        )
    print(TARGET)


if __name__ == '__main__':
    main()
