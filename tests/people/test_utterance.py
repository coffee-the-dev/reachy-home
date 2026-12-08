import io
import wave

import numpy as np

from reachy_home.people.utterance import MAX_UTTERANCE_S, UtteranceRecorder, encode_wav


RATE = 16000
FRAME = np.full(512, 1000, dtype=np.int16)  # 32 ms
FRAMES_PER_S = RATE / len(FRAME)


def _record(
    *, quiet_s: float = 1.0, speech_s: float = 1.5, speaking_at: float | None = None
) -> list[tuple[int, np.ndarray]]:
    """Feed quiet, then speech, then quiet again; return the utterances handed over."""
    heard: list[tuple[int, np.ndarray]] = []
    recorder = UtteranceRecorder(lambda rate, samples: heard.append((rate, samples)))
    for _ in range(int(quiet_s * FRAMES_PER_S)):
        recorder.feed(RATE, FRAME, False, False)
    for index in range(int(speech_s * FRAMES_PER_S)):
        speaking = speaking_at is not None and index / FRAMES_PER_S >= speaking_at
        recorder.feed(RATE, FRAME, True, speaking)
    for _ in range(3):
        recorder.feed(RATE, FRAME, False, False)
    return heard


def test_an_utterance_runs_from_speech_start_to_stop_with_a_short_pre_roll() -> None:
    """The clip holds the speech and the 0.3 s before it, not the whole quiet before that."""
    ((rate, samples),) = _record(quiet_s=2.0, speech_s=1.5)

    assert rate == RATE
    assert 1.5 + 0.25 <= len(samples) / RATE <= 1.5 + 0.35


def test_less_than_a_second_of_speech_is_skipped() -> None:
    """The service needs a second of speech; a cough or a short word is not worth the call."""
    assert _record(speech_s=0.6) == []


def test_speech_while_the_robot_talks_is_skipped() -> None:
    """The robot's own voice, and the user talking over it, are never identified."""
    assert _record(speech_s=2.0, speaking_at=1.0) == []


def test_a_long_utterance_is_cut_at_the_cap() -> None:
    """Only the first seconds are kept."""
    ((_, samples),) = _record(speech_s=25.0)

    assert MAX_UTTERANCE_S <= len(samples) / RATE <= MAX_UTTERANCE_S + 0.1


def test_wav_encoding_keeps_rate_and_samples() -> None:
    """The service reads the clip back at the rate it was recorded."""
    with wave.open(io.BytesIO(encode_wav(RATE, FRAME)), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, RATE)
        assert wav.readframes(len(FRAME)) == FRAME.tobytes()
