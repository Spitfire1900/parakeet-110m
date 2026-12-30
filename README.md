# parakeet-110m

NVIDIA's Parakeet TDT-CTC 110M speech model in a Python wheel, and what is needed to call it. It turns
English speech into text on the CPU. The model is inside the wheel, so nothing is downloaded when it runs.

The model is NVIDIA's, under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), and was converted and
quantized; the code here is LGPL-3.0-or-later. See [Licenses](#licenses).

```sh
pip install parakeet-110m
```

```python
import parakeet_110m

text = parakeet_110m.transcribe(samples)
text = parakeet_110m.transcribe(samples, ['PostgreSQL', 'GraphQL'])
```

`samples` is a NumPy array with 16 kHz mono sound, as floats from -1 to 1. Other sample rates are not
converted or noticed. Silence, noise and clips that are too short to hold a word give `''`.

The second argument is the vocabulary: names and terms to prefer, the most important first. It is a
hint, not a rule. Terms with characters that the model can't write, such as digits, are skipped.

`transcribe()` loads the model for each call and frees it afterwards. To keep it loaded:

```python
from parakeet_110m import Parakeet

with Parakeet() as model:  # or call model.close() yourself
    for samples in recordings:
        print(model.transcribe(samples, ['PostgreSQL']))
```

`Parakeet(threads=2)` uses fewer threads than the usual 4. Several threads of your program may share one
`Parakeet`; their calls run one after the other. `model_path()` is where the GGUF file is.

What the engine logs goes to the logger `parakeet_110m`, at the level DEBUG.

## Limits

- English only.
- No streaming: the text comes when the recording is complete.
- No timestamps, and no speakers told apart.
- Recordings over 30 seconds are cut into pieces at quiet moments, since memory grows with the length of
  a piece. A sentence across such a cut may lose a comma or gain a capital.
- Numbers come as words.
- The engine, [transcribe-cpp](https://pypi.org/project/transcribe-cpp/), has wheels for Windows x86-64,
  Linux with glibc 2.28 or newer (x86-64 and ARM64) and macOS 11 or newer. It has none for Windows on ARM64
  or for Alpine Linux. On Windows it needs `MSVCP140.dll`, which Python doesn't bring along. Most computers have it;
  if not, install the [Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist).

## Building

The model is not in Git. Installing or building downloads it once and checks its hash.

For a development environment, run one of these:

```sh
poetry install
uv sync
pip install -e . --group dev  # in a virtual environment, pip 25.1 or newer
```

Then:

```sh
poetry run pytest
poetry run ruff check .
poetry build
python3 scripts/check_wheel.py dist/*.whl
```

`uv run` and `uv build` work in place of the Poetry commands. The check fails if the wheel lacks the model,
`LICENSE` or `NOTICE`, or is over 100 MiB, which is PyPI's limit for a file. The source distribution does not
hold the model; building from it downloads it.

If you delete the downloaded model, `poetry install` fetches it again, but `uv sync` does not notice.
Run `python3 scripts/fetch_model.py`.

## Licenses

- **The model** is [Parakeet TDT-CTC 110M](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) by NVIDIA,
  jointly developed by the NVIDIA NeMo and Suno.ai teams, and licensed under
  [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), which disclaims warranties and limits liability
  (Section 5). It is modified:
  [handy-computer](https://huggingface.co/handy-computer/parakeet-tdt_ctc-110m-gguf) converted it to GGUF,
  dropping the auxiliary CTC head, and quantized it (Q4_K_M). The weights were not retrained or fine-tuned.
  Neither NVIDIA nor handy-computer endorses this package. The wheel has the license text and the notice in
  `parakeet_110m/models/` (in the repository, `src/parakeet_110m/models/`).
- **The code** here is licensed under LGPL-3.0-or-later: see `LICENSE`, which adds to the GPL in
  `LICENSE.GPL`.
- **The engine** is [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp), licensed under MIT. It is installed as a
  dependency and is not in this wheel.
- **The recordings** in `tests/` are in the public domain: President Kennedy's inaugural address, and the
  start of a [LibriVox](https://librivox.org) recording.
