import re
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import parakeet_110m
from parakeet_110m import Parakeet

SAID = 'and so my fellow americans ask not what your country can do for you ask what you can do for your country'


def words(text):
    return ' '.join(re.findall(r"[a-z']+", text.lower()))


@pytest.fixture(scope='module')
def model():
    with Parakeet() as model:
        yield model


def recording(name):
    with wave.open(str(Path(__file__).parent / name)) as file:
        data = file.readframes(file.getnframes())
    return np.frombuffer(data, dtype='<i2').astype(np.float32) / 32768


@pytest.fixture(scope='module')
def speech():
    """President Kennedy's inaugural address, 1961 (public domain)."""
    return recording('jfk.wav')


def test_speech(model, speech):
    assert words(model.transcribe(speech)) == SAID
    assert words(model.transcribe(speech.astype(np.float64))) == SAID


def test_function_loads_the_model_itself(speech):
    assert words(parakeet_110m.transcribe(speech, ['ThreadYard'])) == SAID


def test_vocabulary(model):
    clip = recording('librivox.wav')
    assert 'LibriVox' not in model.transcribe(clip)
    heard = model.transcribe(clip, ['LibriVox', '', ' '])
    assert heard == 'All LibriVox recordings are in the public domain.'


@pytest.mark.parametrize('vocabulary', [(), ['ThreadYard', 'Codex']])
@pytest.mark.parametrize('seconds', [0, 1 / 16000, 0.005, 0.05, 0.2, 0.5, 3, 31])
def test_nothing_said(model, seconds, vocabulary):
    silence = np.zeros(round(seconds * 16000), dtype=np.float32)
    noise = np.random.default_rng(0).normal(0, 0.01, len(silence)).astype(np.float32)
    assert model.transcribe(silence, vocabulary) == ''
    assert model.transcribe(noise, vocabulary) == ''


def test_empty_list(model):
    assert model.transcribe([]) == ''


def test_what_is_not_mono_float_audio(model):
    with pytest.raises(ValueError, match='mono'):
        model.transcribe(np.zeros((16000, 2), dtype=np.float32))
    with pytest.raises(TypeError, match='floats'):
        model.transcribe(np.zeros(16000, dtype=np.int16))
    with pytest.raises(ValueError, match='NaN'):
        model.transcribe(np.full(16000, np.nan, dtype=np.float32))
    with pytest.raises(TypeError, match='list of words'):
        model.transcribe(np.zeros(16000, dtype=np.float32), 'ThreadYard')


def test_long_audio(model, speech):
    pause = np.zeros(8000, dtype=np.float32)
    text = model.transcribe(np.concatenate([speech, pause] * 4))
    assert words(text) == ' '.join([SAID] * 4)


@pytest.mark.parametrize('length', [47999, 48000, 48001, 60000, 160000, 480001])
def test_pieces_lose_nothing(length):
    pcm = np.random.default_rng(0).normal(size=length).astype(np.float32)
    pieces = list(parakeet_110m._pieces(pcm, longest=48000))
    assert np.array_equal(np.concatenate(pieces), pcm)
    assert all(10000 < len(piece) <= 48000 for piece in pieces)


def test_cut_is_in_the_pause():
    pcm = np.ones(80000, dtype=np.float32)
    pcm[32000:33600] = 0
    first, *_ = parakeet_110m._pieces(pcm, longest=48000)
    assert len(first) == 32800


def test_threads_can_share_a_model(model, speech):
    with ThreadPoolExecutor(3) as pool:
        texts = list(pool.map(model.transcribe, [speech] * 3))
    assert [words(text) for text in texts] == [SAID] * 3


def test_quiet_and_without_the_graphics_driver():
    code = (
        'import os, numpy, parakeet_110m; parakeet_110m.transcribe(numpy.ones(16000) / 9);'
        'import transcribe_cpp; print([d.kind for d in transcribe_cpp.backends()], "TRANSCRIBE_BACKENDS" in os.environ)'
    )
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert done.stdout.strip() == "['cpu'] False"
    # One line about the CPU library comes from the import itself.
    assert 'ulkan' not in done.stderr and len(done.stderr.splitlines()) <= 1
