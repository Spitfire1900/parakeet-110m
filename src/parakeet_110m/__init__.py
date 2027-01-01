"""NVIDIA's Parakeet TDT-CTC 110M speech model, and what is needed to call it. English only, offline, on the CPU."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterable
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

__all__ = ['SAMPLE_RATE', 'Parakeet', 'model_path', 'transcribe']
__version__ = '0.1.0.post1'

SAMPLE_RATE = 16_000
#: The model attends over the whole clip, so time and memory grow fast with its length.
_LONGEST = 30 * SAMPLE_RATE
#: No word is shorter, and the engine refuses less than 10 ms.
_SHORTEST = SAMPLE_RATE // 10
#: Three steps of 16-bit audio. For half a second of nothing at all, the model hears "Thank you."
_SILENT = 1e-4

_log = logging.getLogger(__name__)
_importing = threading.Lock()


def model_path() -> Path:
    """The model file (GGUF, Q4_K_M) inside this package."""
    return Path(__file__).parent / 'models' / 'parakeet-tdt_ctc-110m-Q4_K_M.gguf'


def _engine():
    """transcribe-cpp, without the graphics driver that it would otherwise load on import and never use here."""
    with _importing:
        before = os.environ.get('TRANSCRIBE_BACKENDS')
        os.environ.setdefault('TRANSCRIBE_BACKENDS', 'cpu')
        try:
            import transcribe_cpp
        finally:
            if before is None:
                del os.environ['TRANSCRIBE_BACKENDS']
    # Without this, it writes several lines to stderr for every clip.
    transcribe_cpp.set_log_callback(lambda level, text: _log.debug(text.rstrip()))
    return transcribe_cpp


def _checked(samples) -> NDArray[np.float32]:
    pcm = np.asarray(samples)
    if pcm.ndim != 1:
        raise ValueError(f'samples must be mono (one dimension), not {pcm.shape}')
    if pcm.size and pcm.dtype.kind != 'f':
        raise TypeError(f'samples must be floats from -1 to 1, not {pcm.dtype}')
    pcm = np.ascontiguousarray(pcm, dtype=np.float32)
    if not np.isfinite(pcm).all():
        raise ValueError('samples must not contain NaN or infinity')
    return pcm


def _pieces(
    pcm: NDArray[np.float32], longest: int = _LONGEST
) -> Iterator[NDArray[np.float32]]:
    """Long audio in pieces, cut at the quietest 100 ms of the second half of each."""
    window = SAMPLE_RATE // 10
    while len(pcm) > longest:
        start = longest // 2
        # Leaves the last piece long enough to understand.
        end = min(longest, len(pcm) - longest // 4)
        tail = pcm[start : start + (end - start) // window * window]
        loudness = np.square(tail.reshape(-1, window)).mean(axis=1)
        cut = start + int(loudness.argmin()) * window + window // 2
        yield pcm[:cut]
        pcm = pcm[cut:]
    yield pcm


class Parakeet:
    """The loaded model. Threads may share one; their calls run one after the other."""

    def __init__(self, threads: int = 4) -> None:
        self._threads = threads
        self._model = _engine().Model(model_path(), backend='cpu')

    def transcribe(self, samples, vocabulary: Iterable[str] = ()) -> str:
        """What is said in 16 kHz mono float samples from -1 to 1, or '' if nothing is.

        `vocabulary` are names and terms to prefer, the most important first.
        """
        if isinstance(vocabulary, str):
            raise TypeError('vocabulary must be a list of words, not one string')
        words = [word.strip() for word in vocabulary if word.strip()]
        texts = []
        with self._model.session(n_threads=self._threads) as session:
            for piece in _pieces(_checked(samples)):
                if len(piece) < _SHORTEST or np.abs(piece).max() < _SILENT:
                    continue
                texts.append(session.run(piece, vocabulary=words or None).text.strip())
        return ' '.join(filter(None, texts))

    def close(self) -> None:
        """Free the memory. The model can't be used afterwards."""
        self._model.close()

    def __enter__(self) -> Parakeet:
        return self

    def __exit__(self, *_) -> None:
        self.close()


def transcribe(samples, vocabulary: Iterable[str] = ()) -> str:
    """Load the model, transcribe as `Parakeet.transcribe` does, and free it again."""
    with Parakeet() as model:
        return model.transcribe(samples, vocabulary)
