from __future__ import annotations

import contextlib
import datetime as dt
import gc
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from pandas import Timedelta, Timestamp
from scipy.signal import ShortTimeFFT
from scipy.signal.windows import hamming

from osekit.config import (
    TIMESTAMP_FORMAT_EXPORTED_FILES_UNLOCALIZED,
    TIMESTAMP_FORMATS_EXPORTED_FILES,
)
from osekit.core.audio_data import AudioData
from osekit.core.audio_dataset import AudioDataset
from osekit.core.audio_file import AudioFile
from osekit.core.base_data import BaseData
from osekit.core.event import Event
from osekit.core.frequency_scale import Scale, ScalePart
from osekit.core.instrument import Instrument
from osekit.core.ltas_data import LTASData
from osekit.core.ltas_dataset import LTASDataset
from osekit.core.spectro_data import SpectroData
from osekit.core.spectro_dataset import SpectroDataset
from osekit.core.spectro_file import SpectroFile
from osekit.core.spectro_item import SpectroItem
from osekit.utils.audio import Normalization, generate_sample_audio
from tests.helpers.audio import MockedAudioData, MockedAudioFile
from tests.helpers.dummy import DummyFile


@pytest.mark.parametrize(
    ("audio_files", "original_audio_data", "sft"),
    [
        pytest.param(
            {
                "duration": 1,
                "sample_rate": 48_000,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            generate_sample_audio(1, 48_000, dtype=np.float64),
            ShortTimeFFT(hamming(1_024), 1024, 48_000),
            id="short_spectrogram",
        ),
        pytest.param(
            {
                "duration": 1,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            generate_sample_audio(1, 1_024, dtype=np.float64),
            ShortTimeFFT(hamming(1_024), 1024, 1_024),
            id="data_is_one_window_long",
        ),
    ],
    indirect=["audio_files"],
)
def test_spectrogram_shape(
    tmp_path: Path,
    audio_files: tuple[list[Path], pytest.fixtures.Subrequest],
    original_audio_data: list[np.ndarray],
    sft: ShortTimeFFT,
) -> None:
    dataset = AudioDataset.from_folder(
        tmp_path,
        strptime_format=TIMESTAMP_FORMAT_EXPORTED_FILES_UNLOCALIZED,
    )
    spectro_dataset = SpectroDataset.from_audio_dataset(dataset, sft)
    for audio, spectro in zip(dataset.data, spectro_dataset.data, strict=False):
        assert spectro.shape == spectro.get_value().shape
        assert spectro.shape == (sft.f.shape[0], sft.p_num(audio.length))

        nb_points = sft.f.shape[0] * sft.p_num(audio.length)
        assert spectro.nb_bytes == nb_points * 16
        spectro.sx_dtype = float
        assert spectro.nb_bytes == nb_points * 8


def test_spectro_data_sx_dtype() -> None:
    sd = SpectroData.from_audio_data(
        data=MockedAudioData(mocked_value=[0.0 for _ in range(48_000)]),
        fft=ShortTimeFFT(hamming(1024), 512, 48_000),
    )
    assert sd.sx_dtype is complex
    with pytest.raises(ValueError, match=r"dtype must be complex or float."):
        sd.sx_dtype = int
    sd.sx_dtype = float
    assert sd.sx_dtype is float


def test_spectro_data_db_ref(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sd = SpectroData.from_audio_data(
        data=MockedAudioData(mocked_value=[0.0 for _ in range(48_000)]),
        fft=ShortTimeFFT(hamming(1024), 512, 48_000),
    )

    def set_db_type(return_value: str) -> None:
        monkeypatch.setattr(SpectroData, "db_type", return_value)

    db_ref = 120.0
    sd.db_ref = db_ref
    sd.audio_data.instrument = Instrument(end_to_end_db=150.0)

    set_db_type("FS")
    assert np.isclose(sd.db_ref, 1.0)

    set_db_type("SPL_parameter")
    assert np.isclose(sd.db_ref, db_ref)

    set_db_type("SPL_instrument")
    assert np.isclose(sd.db_ref, sd.audio_data.instrument.P_REF)


def test_empty_spectro_data_error() -> None:
    sd = SpectroData(
        begin=Timestamp("02-24-2009 00:00:00"),
        end=Timestamp("02-24-2009 00:01:00"),
    )
    with pytest.raises(
        ValueError,
        match=r"SpectroData should have either items or audio_data.",
    ):
        sd.get_value()


@pytest.mark.parametrize(
    ("audio_files", "date_begin", "sft"),
    [
        pytest.param(
            {
                "duration": 1,
                "sample_rate": 48_000,
                "nb_files": 1,
            },
            pd.Timestamp("2024-01-01 12:00:00"),
            ShortTimeFFT(hamming(1_024), 1024, 48_000),
            id="second_precision",
        ),
        pytest.param(
            {
                "duration": 1,
                "sample_rate": 1_024,
                "nb_files": 1,
            },
            pd.Timestamp("2024-01-01 12:00:00.123"),
            ShortTimeFFT(hamming(512), 512, 1_024),
            id="millisecond_precision",
        ),
        pytest.param(
            {
                "duration": 1,
                "sample_rate": 48_000,
                "nb_files": 1,
            },
            pd.Timestamp("2024-01-01 12:00:00.123456"),
            ShortTimeFFT(hamming(1_024), 1_024, 48_000),
            id="microsecond_precision",
        ),
        pytest.param(
            {
                "duration": 1,
                "sample_rate": 48_000,
                "nb_files": 1,
            },
            pd.Timestamp("2024-01-01 12:00:00.123456789"),
            ShortTimeFFT(hamming(1_024), 1_024, 48_000),
            id="nanosecond_precision",
        ),
        pytest.param(
            {
                "duration": 1.123456789,
                "sample_rate": 48_000,
                "nb_files": 1,
            },
            pd.Timestamp("2024-01-01 12:00:00.123456789"),
            ShortTimeFFT(hamming(1_024), 1_024, 48_000),
            id="nanosecond_precision_end",
        ),
        pytest.param(
            {
                "duration": 1,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00+0200"),
            },
            pd.Timestamp("2024-01-01 12:00:00.123+0200"),
            ShortTimeFFT(hamming(512), 512, 1_024),
            id="localized_spectro",
        ),
    ],
    indirect=["audio_files"],
)
def test_spectro_parameters_in_npz_files(
    tmp_path: Path,
    audio_files: tuple[list[AudioFile], pytest.fixtures.Subrequest],
    date_begin: pd.Timestamp,
    sft: ShortTimeFFT,
) -> None:
    afs, _ = audio_files

    ad = AudioData.from_files(afs)
    sd = SpectroData.from_audio_data(ad, sft)
    sd.write(tmp_path / "npz")
    file = tmp_path / "npz" / f"{sd}.npz"
    sf = SpectroFile(file, strptime_format=TIMESTAMP_FORMATS_EXPORTED_FILES)

    assert sf.begin == ad.begin
    assert sf.end == ad.end
    assert np.array_equal(sf.freq, sft.f)
    assert sf.hop == sft.hop
    assert sf.mfft == sft.mfft
    assert sf.sample_rate == sft.fs
    nb_time_bins = sft.t(ad.length).shape[0]
    assert np.array_equal(
        sf.time,
        np.arange(nb_time_bins) * ad.duration.total_seconds() / nb_time_bins,
    )


@pytest.mark.parametrize(
    ("audio_files", "instrument", "normalization", "nb_chunks", "sft"),
    [
        pytest.param(
            {
                "duration": 6,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            None,
            None,
            3,
            ShortTimeFFT(hamming(1_024), 1_024, 1_024),
            id="6_seconds_split_in_3",
        ),
        pytest.param(
            {
                "duration": 1,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            None,
            None,
            1,
            ShortTimeFFT(hamming(1_024), 100, 1_024),
            id="1_npz_file",
        ),
        pytest.param(
            {
                "duration": 6,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            None,
            None,
            3,
            ShortTimeFFT(hamming(1_024), 100, 1_024),
            id="6_seconds_split_in_3_with_overlap",
        ),
        pytest.param(
            {
                "duration": 8,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            None,
            None,
            4,
            ShortTimeFFT(hamming(1_024), 100, 1_024),
            id="8_seconds_split_in_4",
        ),
        pytest.param(
            {
                "duration": 4,
                "sample_rate": 48_000,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            None,
            None,
            4,
            ShortTimeFFT(hamming(12_000), 12_000, 48_000),
            id="high_sr_no_overlap",
        ),
        pytest.param(
            {
                "duration": 2,
                "sample_rate": 48_000,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            None,
            None,
            3,
            ShortTimeFFT(hamming(12_000), 10_000, 48_000),
            id="high_sr_overlap",
        ),
        pytest.param(
            {
                "duration": 6,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            None,
            None,
            6,
            ShortTimeFFT(hamming(1_024), 1_024, 1_024),
            id="6_seconds_split_in_6",
        ),
        pytest.param(
            {
                "duration": 6,
                "sample_rate": 28_000,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            None,
            None,
            6,
            ShortTimeFFT(hamming(1_024), 100, 28_000),
            id="6_seconds_split_in_6_with_overlap",
        ),
        pytest.param(
            {
                "duration": 6,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            Instrument(end_to_end_db=150.0),
            None,
            6,
            ShortTimeFFT(hamming(1_024), 1_024, 1_024),
            id="audio_data_with_instrument",
        ),
        pytest.param(
            {
                "duration": 6,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            None,
            Normalization.ZSCORE,
            6,
            ShortTimeFFT(hamming(1_024), 1_024, 1_024),
            id="audio_data_with_normalization",
        ),
    ],
    indirect=["audio_files"],
)
def test_spectrogram_from_npz_files(
    tmp_path: Path,
    audio_files: tuple[list[Path], pytest.fixtures.Subrequest],
    instrument: Instrument | None,
    normalization: Normalization | None,
    nb_chunks: int,
    sft: ShortTimeFFT,
) -> None:
    afs = [
        AudioFile(f, strptime_format=TIMESTAMP_FORMAT_EXPORTED_FILES_UNLOCALIZED)
        for f in tmp_path.glob("*.wav")
    ]

    ad = AudioData.from_files(files=afs, instrument=instrument)
    if normalization:
        ad.normalization = normalization
    sd = SpectroData.from_audio_data(ad, sft)

    sd_split = sd.split(nb_chunks)

    import soundfile as sf

    for spectro in sd_split:
        spectro.write(tmp_path / "output")
        centered_data = spectro.audio_data.get_value()
        (tmp_path / "audio").mkdir(exist_ok=True)
        sf.write(
            file=tmp_path / "audio" / f"{spectro.audio_data}.wav",
            data=centered_data,
            samplerate=spectro.audio_data.sample_rate,
            subtype="DOUBLE",
        )

    assert len(list((tmp_path / "output").glob("*.npz"))) == nb_chunks

    afs = [
        AudioFile(f, strptime_format=TIMESTAMP_FORMAT_EXPORTED_FILES_UNLOCALIZED)
        for f in (tmp_path / "audio").glob("*.wav")
    ]
    ad = AudioData.from_files(afs, instrument=instrument)
    if normalization:
        ad.normalization = normalization
    sd = SpectroData.from_audio_data(ad, sft)

    sds = SpectroDataset.from_folder(
        tmp_path / "output",
        TIMESTAMP_FORMAT_EXPORTED_FILES_UNLOCALIZED,
    )

    assert sds.begin == ad.begin

    # Beats me, but Timedelta.round() raises a DivideByZeroException if done
    # directly on the duration properties.

    dt1, dt2 = (Timedelta(str(dt)) for dt in (sds.duration, ad.duration))

    assert dt1.round(freq="ms") == dt2.round(freq="ms")
    assert len(sds.data) == 1
    assert sds.data[0].shape == sds.data[0].get_value().shape

    assert sds.data[0].shape == (
        sft.f.shape[0],
        sft.p_num(int(ad.duration.total_seconds() * ad.sample_rate)),
    )

    assert np.allclose(sd.get_value(), sds.data[0].get_value())


@pytest.mark.parametrize(
    ("audio_files", "origin_dtype", "target_dtype", "expected_value_dtype"),
    [
        pytest.param(
            {
                "duration": 1,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            complex,
            complex,
            complex,
            id="complex_to_complex",
        ),
        pytest.param(
            {
                "duration": 1,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            complex,
            float,
            float,
            id="complex_to_float",
        ),
        pytest.param(
            {
                "duration": 1,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            complex,
            float,
            float,
            id="float_to_float",
        ),
        pytest.param(
            {
                "duration": 1,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            float,
            complex,
            pytest.raises(
                TypeError,
                match="Cannot convert absolute npz values to complex sx values.",
            ),
            id="float_to_complex_raises_exception",
        ),
    ],
    indirect=["audio_files"],
)
def test_spectrogram_sx_dtype(
    tmp_path: Path,
    audio_files: tuple[list[AudioFile], pytest.fixtures.Subrequest],
    origin_dtype: type[complex],
    target_dtype: type[complex],
    expected_value_dtype: type[complex],
) -> None:
    audio_files, _ = audio_files
    ad = AudioData.from_files(audio_files)
    sft = ShortTimeFFT(hamming(128), 128, 1_024)
    sd = SpectroData.from_audio_data(ad, sft)

    sd.sx_dtype = origin_dtype
    ltas = LTASData.from_spectro_data(sd, 4)
    assert ltas.sx_dtype is float  # Default LTASData behaviour

    assert sd.get_value().dtype == origin_dtype

    sd.write(tmp_path / "npz")

    sf = SpectroFile(
        tmp_path / "npz" / f"{sd}.npz",
        strptime_format=TIMESTAMP_FORMAT_EXPORTED_FILES_UNLOCALIZED,
    )

    assert sf.sx_dtype is origin_dtype

    sd2 = SpectroData.from_files([sf])

    assert sd2.sx_dtype is origin_dtype  # Default SpectroData behaviour

    assert ltas.get_value().dtype == float

    sd2.sx_dtype = target_dtype

    if type(expected_value_dtype) is type:
        assert sd2.get_value().dtype == expected_value_dtype
    else:
        with expected_value_dtype:
            assert sd2.get_value().dtype == expected_value_dtype

    sd2.sx_dtype = origin_dtype

    assert sd2.get_value().dtype == origin_dtype


@pytest.mark.parametrize(
    ("audio_files", "ad1", "ad1_sr", "ad2", "ad2_sr", "expected_exception"),
    [
        pytest.param(
            {
                "duration": 1,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            Event(
                begin=pd.Timestamp("2024-01-01 12:00:00"),
                end=pd.Timestamp("2024-01-01 12:00:01"),
            ),
            1_024,
            Event(
                begin=pd.Timestamp("2024-01-01 12:00:00"),
                end=pd.Timestamp("2024-01-01 12:00:01"),
            ),
            1_024,
            nullcontext(),
            id="equal_audio_data",
        ),
        pytest.param(
            {
                "duration": 1,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00+0200"),
            },
            Event(
                begin=pd.Timestamp("2024-01-01 12:00:00+0200"),
                end=pd.Timestamp("2024-01-01 12:00:01+0200"),
            ),
            1_024,
            Event(
                begin=pd.Timestamp("2024-01-01 12:00:00+0200"),
                end=pd.Timestamp("2024-01-01 12:00:01+0200"),
            ),
            1_024,
            nullcontext(),
            id="equal_localized_audio_data",
        ),
        pytest.param(
            {
                "duration": 1,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00+0200"),
            },
            Event(
                begin=pd.Timestamp("2024-01-01 12:00:00+0200"),
                end=pd.Timestamp("2024-01-01 12:00:01+0200"),
            ),
            1_024,
            Event(
                begin=pd.Timestamp("2024-01-01 12:00:00+0000"),
                end=pd.Timestamp("2024-01-01 12:00:01+0000"),
            ),
            1_024,
            pytest.raises(
                ValueError,
                match="The begin of the audio data doesn't match.",
            ),
            id="different_timezones",
        ),
        pytest.param(
            {
                "duration": 2,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            Event(
                begin=pd.Timestamp("2024-01-01 12:00:00"),
                end=pd.Timestamp("2024-01-01 12:00:02"),
            ),
            1_024,
            Event(
                begin=pd.Timestamp("2024-01-01 12:00:01"),
                end=pd.Timestamp("2024-01-01 12:00:02"),
            ),
            1_024,
            pytest.raises(
                ValueError,
                match="The begin of the audio data doesn't match.",
            ),
            id="different_begin",
        ),
        pytest.param(
            {
                "duration": 2,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            Event(
                begin=pd.Timestamp("2024-01-01 12:00:00"),
                end=pd.Timestamp("2024-01-01 12:00:02"),
            ),
            1_024,
            Event(
                begin=pd.Timestamp("2024-01-01 12:00:00"),
                end=pd.Timestamp("2024-01-01 12:00:01"),
            ),
            1_024,
            pytest.raises(ValueError, match="The end of the audio data doesn't match."),
            id="different_end",
        ),
        pytest.param(
            {
                "duration": 1,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            Event(
                begin=pd.Timestamp("2024-01-01 12:00:00"),
                end=pd.Timestamp("2024-01-01 12:00:01"),
            ),
            1_024,
            Event(
                begin=pd.Timestamp("2024-01-01 12:00:00"),
                end=pd.Timestamp("2024-01-01 12:00:01"),
            ),
            2_048,
            pytest.raises(
                ValueError,
                match="The sample rate of the audio data doesn't match.",
            ),
            id="different_sample_rate",
        ),
        pytest.param(
            {
                "duration": 2,
                "sample_rate": 1_024,
                "nb_files": 1,
                "date_begin": pd.Timestamp("2024-01-01 12:00:00"),
            },
            Event(
                begin=pd.Timestamp("2024-01-01 12:00:00"),
                end=pd.Timestamp("2024-01-01 12:00:01"),
            ),
            1_024,
            Event(
                begin=pd.Timestamp("2024-01-01 12:00:01"),
                end=pd.Timestamp("2024-01-01 12:00:02"),
            ),
            1_024,
            pytest.raises(
                ValueError,
                match="The begin of the audio data doesn't match.",
            ),
            id="different_timespan",
        ),
    ],
    indirect=["audio_files"],
)
def test_link_audio_data(
    audio_files: pytest.fixture,
    tmp_path: Path,
    ad1: Event,
    ad1_sr: float,
    ad2: Event,
    ad2_sr: float,
    expected_exception: type[Exception],
) -> None:
    audio_files, _ = audio_files

    ad1 = AudioData.from_files(audio_files, begin=ad1.begin, end=ad1.end)
    ad1.sample_rate = ad1_sr

    ad2 = AudioData.from_files(audio_files, begin=ad2.begin, end=ad2.end)
    ad2.sample_rate = ad2_sr

    sd = SpectroData.from_audio_data(
        ad1,
        ShortTimeFFT(hamming(128), 128, ad1.sample_rate),
    )

    assert sd.audio_data is ad1
    assert sd.audio_data is not ad2

    with expected_exception as e:
        assert sd.link_audio_data(ad2) == e

    if type(expected_exception) is not nullcontext:
        return

    assert sd.audio_data is not ad1
    assert sd.audio_data is ad2


@pytest.mark.parametrize(
    (
        "audio_data_params",
        "spectro_data_params",
        "start_index",
        "stop_index",
        "expected_relinked_data_idxs",
        "expected_exception",
    ),
    [
        pytest.param(
            [
                (
                    Timestamp("1994-02-27 00:00:00"),
                    Timestamp("1994-02-27 00:00:01"),
                    100.0,
                ),
                (
                    Timestamp("1994-02-27 00:00:01"),
                    Timestamp("1994-02-27 00:00:02"),
                    100.0,
                ),
            ],
            [
                (
                    Timestamp("1994-02-27 00:00:00"),
                    Timestamp("1994-02-27 00:00:01"),
                    100.0,
                ),
                (
                    Timestamp("1994-02-27 00:00:01"),
                    Timestamp("1994-02-27 00:00:02"),
                    100.0,
                ),
            ],
            None,
            None,
            [0, 1],
            nullcontext(),
            id="default_indexes_is_full_dataset",
        ),
        pytest.param(
            [
                (
                    Timestamp("1994-02-27 00:00:00"),
                    Timestamp("1994-02-27 00:00:01"),
                    100.0,
                ),
                (
                    Timestamp("1994-02-27 00:00:01"),
                    Timestamp("1994-02-27 00:00:02"),
                    100.0,
                ),
                (
                    Timestamp("1994-02-27 00:00:02"),
                    Timestamp("1994-02-27 00:00:03"),
                    100.0,
                ),
            ],
            [
                (
                    Timestamp("1994-02-27 00:00:00"),
                    Timestamp("1994-02-27 00:00:01"),
                    100.0,
                ),
                (
                    Timestamp("1994-02-27 00:00:01"),
                    Timestamp("1994-02-27 00:00:02"),
                    100.0,
                ),
                (
                    Timestamp("1994-02-27 00:00:02"),
                    Timestamp("1994-02-27 00:00:03"),
                    100.0,
                ),
            ],
            1,
            2,
            [1],
            nullcontext(),
            id="link_a_part_of_the_data",
        ),
        pytest.param(
            [
                (
                    Timestamp("1994-02-27 00:00:00"),
                    Timestamp("1994-02-27 00:00:01"),
                    100.0,
                ),
            ],
            [
                (
                    Timestamp("1994-02-27 00:00:00"),
                    Timestamp("1994-02-27 00:00:01"),
                    150.0,
                ),
            ],
            None,
            None,
            [],
            pytest.raises(
                ValueError,
                match=r"The sample rate of the audio data doesn't match.",
            ),
            id="different_sample_rate",
        ),
        pytest.param(
            [
                (
                    Timestamp("1994-02-27 00:00:00"),
                    Timestamp("1994-02-27 00:00:01"),
                    100.0,
                ),
                (
                    Timestamp("1994-02-27 00:00:01"),
                    Timestamp("1994-02-27 00:00:02"),
                    100.0,
                ),
            ],
            [
                (
                    Timestamp("1994-02-27 00:00:01"),
                    Timestamp("1994-02-27 00:00:02"),
                    100.0,
                ),
            ],
            None,
            None,
            [0],
            nullcontext(),
            id="fewer_spectro_data_should_be_ok",
        ),
        pytest.param(
            [
                (
                    Timestamp("1994-02-27 00:00:00"),
                    Timestamp("1994-02-27 00:00:01"),
                    100.0,
                ),
                (
                    Timestamp("1994-02-27 00:00:02"),
                    Timestamp("1994-02-27 00:00:03"),
                    100.0,
                ),
            ],
            [
                (
                    Timestamp("1994-02-27 00:00:01"),
                    Timestamp("1994-02-27 00:00:02"),
                    100.0,
                ),
            ],
            None,
            None,
            [],
            pytest.raises(
                ValueError,
                match=rf"No AudioData found for SpectroData "
                rf"{
                    Timestamp('1994-02-27 00:00:01').strftime(
                        TIMESTAMP_FORMAT_EXPORTED_FILES_UNLOCALIZED
                    )
                }",
            ),
            id="not_found_spectrodata_should_raise",
        ),
        pytest.param(
            [
                (
                    Timestamp("1994-02-27 00:00:00"),
                    Timestamp("1994-02-27 00:00:01"),
                    100.0,
                ),
                (
                    Timestamp("1994-02-27 00:00:01"),
                    Timestamp("1994-02-27 00:00:03"),
                    100.0,
                ),
            ],
            [
                (
                    Timestamp("1994-02-27 00:00:01"),
                    Timestamp("1994-02-27 00:00:02"),
                    100.0,
                ),
            ],
            None,
            None,
            [],
            pytest.raises(
                ValueError,
                match=rf"No AudioData found for SpectroData "
                rf"{
                    Timestamp('1994-02-27 00:00:01').strftime(
                        TIMESTAMP_FORMAT_EXPORTED_FILES_UNLOCALIZED
                    )
                }",
            ),
            id="found_begin_but_not_end_should_raise",
        ),
        pytest.param(
            [
                (
                    Timestamp("1994-02-27 00:00:00"),
                    Timestamp("1994-02-27 00:00:01"),
                    100.0,
                ),
                (
                    Timestamp("1994-02-27 00:00:01"),
                    Timestamp("1994-02-27 00:00:02"),
                    100.0,
                ),
            ],
            [
                (
                    Timestamp("1994-02-27 00:00:00"),
                    Timestamp("1994-02-27 00:00:02"),
                    100.0,
                ),
            ],
            None,
            None,
            [],
            pytest.raises(
                ValueError,
                match=rf"No AudioData found for SpectroData "
                rf"{
                    Timestamp('1994-02-27 00:00:00').strftime(
                        TIMESTAMP_FORMAT_EXPORTED_FILES_UNLOCALIZED
                    )
                }",
            ),
            id="found_end_but_not_begin_should_raise",
        ),
        pytest.param(
            [
                (
                    Timestamp("1994-02-27 00:00:00"),
                    Timestamp("1994-02-27 00:00:01"),
                    100.0,
                ),
            ],
            [
                (
                    Timestamp("1994-02-27 00:00:00"),
                    Timestamp("1994-02-27 00:00:01"),
                    100.0,
                ),
                (
                    Timestamp("1994-02-27 00:00:01"),
                    Timestamp("1994-02-27 00:00:02"),
                    100.0,
                ),
            ],
            None,
            1,  # Excludes the sd that doesn't have an ad counterpart in ads
            [0],
            nullcontext(),
            id="missing_audiodata_counterparts_of_excluded_spectrodata_shouldnt_raise",
        ),
    ],
)
def test_link_audio_dataset(
    audio_data_params: list[
        tuple[Timestamp, Timestamp, float]
    ],  # begin, end, sample_rate
    spectro_data_params: list[
        tuple[Timestamp, Timestamp, float]
    ],  # begin, end, sample_rate
    start_index: int,
    stop_index: int,
    expected_relinked_data_idxs: list[int],
    expected_exception: contextlib.AbstractContextManager,
) -> None:
    ads_origin = AudioDataset(
        [
            MockedAudioData(
                begin=sd_params[0],
                end=sd_params[1],
                sample_rate=sd_params[2],
                mocked_value=[1.0],
            )
            for sd_params in spectro_data_params
        ],
    )

    ads_dest = AudioDataset(
        [
            MockedAudioData(
                begin=ad_params[0],
                end=ad_params[1],
                sample_rate=ad_params[2],
                mocked_value=[1.0],
            )
            for ad_params in audio_data_params
        ],
    )

    sds = SpectroDataset.from_audio_dataset(
        audio_dataset=ads_origin,
        fft=ShortTimeFFT(hamming(16), 16, ads_origin.sample_rate),
    )

    origin_ids = {id(ad) for ad in ads_origin.data}
    dest_ids = {id(ad) for ad in ads_dest.data}

    assert all(id(sd.audio_data) in origin_ids for sd in sds.data)
    assert not any(id(sd.audio_data) in dest_ids for sd in sds.data)

    with expected_exception:
        sds.link_audio_dataset(
            audio_dataset=ads_dest,
            first=start_index,
            last=stop_index,
        )

    relinked_sd = [sds.data[idx] for idx in expected_relinked_data_idxs]
    not_relinked_sd = [sd for sd in sds.data if sd not in relinked_sd]

    assert all(id(sd.audio_data) in origin_ids for sd in not_relinked_sd)
    assert not any(id(sd.audio_data) in dest_ids for sd in not_relinked_sd)
    assert all(id(sd.audio_data) in dest_ids for sd in relinked_sd)
    assert not any(id(sd.audio_data) in origin_ids for sd in relinked_sd)


@pytest.mark.parametrize(
    ("v_lim1", "v_lim2"),
    [
        pytest.param(
            None,
            (0.0, 150.0),
            id="none_to_tuple",
        ),
        pytest.param(
            (0.0, 150.0),
            (-120.0, 0.0),
            id="tuple_to_tuple",
        ),
    ],
)
def test_spectrodataset_vlim(
    audio_files: pytest.fixture,
    tmp_path: pytest.fixture,
    v_lim1: tuple[float, float] | None,
    v_lim2: tuple[float, float] | None,
) -> None:
    afs, _ = audio_files
    sft = ShortTimeFFT(hamming(128), 128, afs[0].sample_rate)
    ads = AudioDataset.from_files(afs, data_duration=afs[0].duration / 10)

    if v_lim1 is None:
        sds = SpectroDataset.from_audio_dataset(
            ads,
            sft,
        )
    else:
        sds = SpectroDataset.from_audio_dataset(
            ads,
            sft,
            v_lim=v_lim1,
        )

    default_v_lim = SpectroData.from_audio_data(ads.data[0], sft).v_lim
    if v_lim1 is None:
        v_lim1 = default_v_lim

    assert all(sd.v_lim == v_lim1 for sd in sds.data)

    sds.v_lim = v_lim2

    assert all(sd.v_lim == v_lim2 for sd in sds.data)

    sds.write_json(tmp_path / "json")

    sds2 = SpectroDataset.from_json(next((tmp_path / "json").iterdir()))

    assert all(sd.v_lim == v_lim2 for sd in sds2.data)

    # Different v_lim in the SpectroDataset
    sd1, sd2 = sds.data[:2]

    sd1.v_lim = v_lim1
    sd2.v_lim = v_lim2

    sds3 = SpectroDataset([sd1, sd2])

    assert sds3.data[0].v_lim == v_lim1
    assert sds3.data[1].v_lim == v_lim2

    sds3.v_lim = None

    assert sds3.data[0].v_lim == default_v_lim
    assert sds3.data[1].v_lim == default_v_lim


@pytest.mark.parametrize(
    ("audio_files", "sft", "parts", "v_lim", "colormap"),
    [
        pytest.param(
            {},
            ShortTimeFFT(
                hamming(1024),
                1024,
                48_000,
            ),
            1,
            None,
            None,
            id="default_parameters_one_subdata",
        ),
        pytest.param(
            {},
            ShortTimeFFT(
                hamming(1024),
                1024,
                48_000,
            ),
            5,
            None,
            None,
            id="default_parameters_5_subdata",
        ),
        pytest.param(
            {},
            ShortTimeFFT(
                hamming(1024),
                1024,
                48_000,
            ),
            5,
            (0.0, 150.0),
            None,
            id="specified_v_lim",
        ),
        pytest.param(
            {},
            ShortTimeFFT(
                hamming(1024),
                1024,
                48_000,
            ),
            5,
            None,
            "inferno",
            id="specified_colormap",
        ),
        pytest.param(
            {},
            ShortTimeFFT(
                hamming(1024),
                1024,
                48_000,
            ),
            5,
            (0.0, 150.0),
            "inferno",
            id="specified_all",
        ),
    ],
    indirect=["audio_files"],
)
def test_spectrodata_split(
    audio_files: pytest.fixture,
    sft: ShortTimeFFT,
    parts: int,
    v_lim: tuple[float, float],
    colormap: str,
) -> None:
    files, _ = audio_files
    ad = AudioData.from_files(files)
    sd = SpectroData.from_audio_data(
        data=ad,
        fft=sft,
        v_lim=v_lim,
        colormap=colormap,
    )
    sd_parts = sd.split(parts)
    for idx, sd_part in enumerate(sd_parts):
        assert sd_part.fft is sd.fft
        assert sd_part.v_lim == sd.v_lim
        assert sd_part.colormap == sd.colormap
        if idx > 0:
            assert sd_part.previous_data == sd_parts[idx - 1]
        if idx < len(sd_parts) - 1:
            assert sd_part.next_data == sd_parts[idx + 1]
    assert sd_parts[0].begin == sd.begin
    assert sd_parts[-1].end == sd.end
    assert np.allclose(
        np.hstack([part.get_value() for part in sd_parts]),
        sd.get_value(),
    )


@pytest.mark.parametrize(
    ("audio_files", "sft", "parts", "v_lim", "colormap"),
    [
        pytest.param(
            {},
            ShortTimeFFT(
                hamming(1024),
                1024,
                48_000,
            ),
            1,
            None,
            None,
            id="default_parameters_one_subdata",
        ),
        pytest.param(
            {},
            ShortTimeFFT(
                hamming(1024),
                1024,
                48_000,
            ),
            5,
            None,
            None,
            id="default_parameters_5_subdata",
        ),
        pytest.param(
            {},
            ShortTimeFFT(
                hamming(1024),
                1024,
                48_000,
            ),
            5,
            (0.0, 150.0),
            None,
            id="specified_v_lim",
        ),
        pytest.param(
            {},
            ShortTimeFFT(
                hamming(1024),
                1024,
                48_000,
            ),
            5,
            None,
            "inferno",
            id="specified_colormap",
        ),
        pytest.param(
            {},
            ShortTimeFFT(
                hamming(1024),
                1024,
                48_000,
            ),
            5,
            (0.0, 150.0),
            "inferno",
            id="specified_all",
        ),
    ],
    indirect=["audio_files"],
)
def test_spectrodata_split_from_files(
    audio_files: pytest.fixture,
    tmp_path: Path,
    sft: ShortTimeFFT,
    parts: int,
    v_lim: tuple[float, float],
    colormap: str,
) -> None:
    files, _ = audio_files
    ad = AudioData.from_files(files)
    sd = SpectroData.from_audio_data(
        data=ad,
        fft=sft,
        v_lim=v_lim,
        colormap=colormap,
    )
    sd.write(tmp_path)
    sd = SpectroData.from_files(
        [SpectroFile(tmp_path / f"{sd.name}.npz", begin=sd.begin)],
    )
    sd_parts = sd.split(parts)
    for idx, sd_part in enumerate(sd_parts):
        assert sd_part.fft is sd.fft
        assert sd_part.v_lim == sd.v_lim
        assert sd_part.colormap == sd.colormap
    assert sd_parts[0].begin == sd.begin
    assert sd_parts[-1].end == sd.end
    assert np.allclose(
        np.hstack([part.get_value() for part in sd_parts]),
        sd.get_value(),
    )


def test_ltas_from_ad(
    audio_files: tuple[list[AudioFile], None], tmp_path: Path
) -> None:
    audio_files, _ = audio_files
    ad = AudioData.from_files(audio_files)

    fft = ShortTimeFFT(hamming(1024), 512, ad.sample_rate)
    adapted_fft = ShortTimeFFT(fft.win, len(fft.win), fft.fs)

    v_lim = (0.0, 120.0)
    colormap = "inferno"
    nb_time_bins = 1000
    name = "cool"

    ltas = LTASData.from_audio_data(
        data=ad,
        fft=fft,
        v_lim=v_lim,
        colormap=colormap,
        nb_time_bins=nb_time_bins,
        name=name,
    )

    assert ltas.audio_data is ad
    assert np.array_equal(ltas.fft.win, adapted_fft.win)
    assert ltas.fft.hop == adapted_fft.hop
    assert ltas.fft.fs == adapted_fft.fs
    assert ltas.v_lim == v_lim
    assert ltas.colormap == colormap
    assert ltas.nb_time_bins == nb_time_bins
    assert ltas.name == name


def test_ltas(audio_files: tuple[list[AudioFile], None], tmp_path: Path) -> None:
    audio_files, _ = audio_files
    ad = AudioData.from_files(audio_files)
    sd = SpectroData.from_audio_data(
        data=ad,
        fft=ShortTimeFFT(hamming(1024), 512, ad.sample_rate),
        name="cool_spectro",
    )

    nb_time_bins = 4
    ltas = LTASData.from_spectro_data(spectro_data=sd, nb_time_bins=nb_time_bins)

    assert ltas.name == sd.name

    assert ltas.fft.hop == ltas.fft.win.shape[0]
    assert ltas.shape == (sd.shape[0], nb_time_bins)
    sx = ltas.get_value()
    assert sx.shape == ltas.shape

    ltas2 = LTASData.from_dict(dictionary=ltas.to_dict())
    assert np.array_equal(sx, ltas2.get_value())

    ltas_ds = LTASDataset([ltas])
    ltas_ds.write_json(tmp_path)
    ltas_ds2 = LTASDataset.from_json(tmp_path / f"{ltas_ds.name}.json")

    assert type(ltas_ds2) is LTASDataset
    assert type(ltas_ds2.data[0]) is LTASData
    assert np.array_equal(ltas_ds.data[0].get_value(), ltas_ds2.data[0].get_value())


def test_ltas_dataset() -> None:
    ads = AudioDataset(
        [
            MockedAudioData(mocked_value=[0] * 48_000),
            MockedAudioData(mocked_value=[0] * 48_000),
        ],
    )

    sft = ShortTimeFFT(hamming(512), 256, ads.sample_rate)

    sds = SpectroDataset.from_audio_dataset(
        audio_dataset=ads,
        fft=sft,
        colormap="inferno",
        v_lim=(0.0, 120.0),
        name="coolzy",
    )
    nb_time_bins = 100

    ltas_ds = LTASDataset.from_spectro_dataset(sds, nb_time_bins=nb_time_bins)
    ltas_ds2 = LTASDataset.from_audio_dataset(
        audio_dataset=ads,
        fft=sft,
        colormap="inferno",
        v_lim=(0.0, 120.0),
        nb_time_bins=nb_time_bins,
        name="coolzy",
    )

    assert ltas_ds2.name == ltas_ds.name == sds.name

    for ltas_dataset in (ltas_ds, ltas_ds2):
        for ltas, sd in zip(ltas_dataset.data, sds.data, strict=True):
            assert np.array_equal(ltas.fft.win, sd.fft.win)
            assert ltas.fft.hop == len(ltas.fft.win)
            assert ltas.fft.fs == sd.fft.fs
            assert ltas.nb_time_bins == nb_time_bins
            assert ltas.colormap == sd.colormap
            assert ltas.v_lim == sd.v_lim

        new_nb_time_bins = 200

        ltas_dataset.data[0].nb_time_bins = new_nb_time_bins

        assert ltas_dataset.nb_time_bins == new_nb_time_bins


def test_ltas_from_files(
    tmp_path: Path,
    audio_files: tuple[list[AudioFile], ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio_files, _ = audio_files
    ad = AudioData.from_files(audio_files)

    fft = ShortTimeFFT(hamming(1024), 512, ad.sample_rate)
    adapted_fft = ShortTimeFFT(fft.win, len(fft.win), fft.fs)

    v_lim = (0.0, 120.0)
    nb_time_bins = 1000
    name = "cool"

    ltas = LTASData.from_audio_data(
        data=ad,
        fft=fft,
        v_lim=v_lim,
        nb_time_bins=nb_time_bins,
        name=name,
    )

    def mocked_get_value(*args, **kwargs) -> np.ndarray:
        return np.empty(ltas.shape)

    monkeypatch.setattr(LTASData, "get_value", mocked_get_value)

    ltas.write(folder=tmp_path)

    ltas_file = SpectroFile(tmp_path / f"{ltas.name}.npz", begin=ltas.begin)

    ltas_recovered = LTASData.from_files(files=[ltas_file], name=ltas.name)

    assert ltas.audio_data == ad
    assert np.array_equal(ltas_recovered.fft.win, adapted_fft.win)
    assert ltas_recovered.fft.hop == adapted_fft.hop
    assert ltas_recovered.fft.fs == adapted_fft.fs
    assert ltas_recovered.v_lim == v_lim
    assert ltas_recovered.name == name
    assert ltas_recovered.nb_time_bins == nb_time_bins


@pytest.mark.parametrize(
    "audio_files",
    [{"date_begin": Timestamp("2020-01-01 00:00:00", tz="UTC")}],
    indirect=True,
)
def test_spectro_axis(
    audio_files: tuple[list[AudioFile], ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio_files, _ = audio_files
    ad = AudioData.from_files(audio_files)
    sd = SpectroData.from_audio_data(
        data=ad,
        fft=ShortTimeFFT(hamming(1024), 512, ad.sample_rate),
    )

    plot_kwargs = {}

    def mock_imshow(
        self: plt.Axes,
        sx: np.ndarray,
        **kwargs: str,
    ) -> None:
        plot_kwargs["sx"] = sx

        for k, v in kwargs.items():
            plot_kwargs[k] = v

    monkeypatch.setattr(plt.Axes, "imshow", mock_imshow)

    _, ax = plt.subplots()
    sd_ax = sd.plot(ax=ax)

    assert (plot_kwargs["vmin"], plot_kwargs["vmax"]) == sd.v_lim
    assert plot_kwargs["cmap"] == sd.colormap
    assert plot_kwargs["origin"] == "lower"
    assert plot_kwargs["aspect"] == "auto"
    assert plot_kwargs["interpolation"] == "none"

    t1, t2, f1, f2 = plot_kwargs["extent"]
    t1, t2 = map(Timestamp, (t1, t2))
    assert t1 == sd.begin
    assert t2 == sd.end
    assert f1 == sd.fft.f[0]
    assert f2 == sd.fft.f[-1]

    assert sd_ax == ax


@pytest.mark.parametrize(
    "audio_files",
    [
        {"date_begin": Timestamp("2026-01-01 00:00:00", tz="Europe/Paris")},
        {"date_begin": Timestamp("2025-12-31 23:59:59", tz="+0300")},
        {"date_begin": Timestamp("2025-12-31 23:59:59")},
    ],
    indirect=True,
    ids=["%Z", "%z", "naive"],
)
def test_plot_timezone(
    audio_files: tuple[list[AudioFile], ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio_files, _ = audio_files
    ad = AudioData.from_files(audio_files)
    sd = SpectroData.from_audio_data(
        data=ad,
        fft=ShortTimeFFT(hamming(1024), 512, ad.sample_rate),
    )

    called_ax = set()

    def mock_imshow(
        self: plt.Axes,
        sx: np.ndarray,
        **kwargs: str,
    ) -> None:
        called_ax.add(self)

    monkeypatch.setattr(plt.Axes, "imshow", mock_imshow)

    _, ax = plt.subplots()
    sd.plot(ax=ax)
    spectro_data_axes = called_ax.pop()

    if sd.begin.tz:
        assert isinstance(spectro_data_axes.xaxis.units, dt.tzinfo)
    else:
        assert spectro_data_axes.xaxis.units is None


def test_spectro_default_v_lim(audio_files: pytest.fixture) -> None:
    files, _ = audio_files
    ad = AudioData.from_files(files)
    ad_inst = AudioData.from_files(files, instrument=Instrument(end_to_end_db=150.0))

    sft = ShortTimeFFT(win=hamming(1024), hop=128, fs=ad.sample_rate)

    sd = SpectroData.from_audio_data(ad, sft)
    sd_inst = SpectroData.from_audio_data(ad_inst, sft)

    assert sd.v_lim == (-120.0, 0.0)
    assert sd_inst.v_lim == (0.0, 170.0)


def test_garbage_collection_after_save_spectrogram(
    tmp_path: Path,
    audio_files: tuple[list[AudioFile], pytest.fixtures.Subrequest],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files, _ = audio_files
    ad = AudioData.from_files(files)
    sft = ShortTimeFFT(win=hamming(1024), hop=128, fs=ad.sample_rate)

    sd = SpectroData.from_audio_data(ad, sft)
    ltas = LTASData.from_spectro_data(spectro_data=sd, nb_time_bins=4)

    collect_calls = [0]

    def patch_collect() -> None:
        collect_calls[0] += 1

    monkeypatch.setattr(gc, "collect", patch_collect)
    monkeypatch.setattr(SpectroData, "plot", lambda *args, **kwargs: None)
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: None)

    sd.save_spectrogram(tmp_path / "output")

    assert collect_calls[0] == 1

    ltas.save_spectrogram(tmp_path / "output")

    assert collect_calls[0] == 2

    sds = SpectroDataset(sd.split(5))
    sds.save_spectrogram(tmp_path / "output")

    assert collect_calls[0] == 7

    ltass = LTASDataset(
        [
            LTASData.from_spectro_data(sd, nb_time_bins=ltas.nb_time_bins)
            for sd in ltas.split(5)
        ],
    )
    ltass.save_spectrogram(tmp_path / "output")

    assert collect_calls[0] == 12


def test_spectrodataset_scale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ad = MockedAudioData(
        mocked_value=np.linspace(0.0, 1.0, 1000),
    )

    fft = ShortTimeFFT(win=hamming(512), hop=128, fs=ad.sample_rate)
    scale = Scale(
        [
            ScalePart(0.0, 0.25, 0.0, 500.0),
            ScalePart(0.25, 1.0, 500.0, 20_000.0, scale_type="log"),
        ],
    )

    sd = SpectroData.from_audio_data(data=ad, fft=fft)

    sds = SpectroDataset(data=[sd], scale=scale)

    def mock_plot(*args: list, **kwargs: dict) -> None:
        assert kwargs["scale"] == scale

    def mock_empty_method(*args: list, **kwargs: dict) -> None:
        return

    monkeypatch.setattr(SpectroData, "plot", mock_plot)
    monkeypatch.setattr(SpectroData, "write", mock_empty_method)
    monkeypatch.setattr(plt, "savefig", mock_empty_method)
    sds.save_spectrogram(tmp_path)
    sds.save_all(tmp_path, tmp_path)

    ltas = LTASData.from_spectro_data(sd, nb_time_bins=50)
    ltas_ds = LTASDataset([ltas])
    ltas_ds.scale = scale

    ltas_ds.save_spectrogram(tmp_path)
    ltas_ds.save_all(tmp_path, tmp_path)


def test_spectro_dataset_properties_propagate() -> None:
    ad1, ad2 = MockedAudioData(
        mocked_value=[0.0 for _ in range(48_000)],
    ).split()

    fft = ShortTimeFFT(win=hamming(512), hop=128, fs=ad1.sample_rate)

    sd1 = SpectroData.from_audio_data(ad1, fft)
    sd2 = SpectroData.from_audio_data(ad2, fft)

    sds = SpectroDataset([sd1, sd2])

    fft2 = ShortTimeFFT(win=hamming(1024), hop=512, fs=12_000)

    sds.fft = fft2
    for sd in (sd1, sd2):
        assert sd.fft == fft2

    sds.colormap = "inferno"
    for sd in (sd1, sd2):
        assert sd.colormap == "inferno"


def test_spectro_dataset_folder_moves_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ad1, ad2 = MockedAudioData(
        mocked_value=[0.0 for _ in range(48_000)],
    ).split()

    fft = ShortTimeFFT(win=hamming(512), hop=128, fs=ad1.sample_rate)

    sd1 = SpectroData.from_audio_data(ad1, fft)
    sd2 = SpectroData.from_audio_data(ad2, fft)

    sds = SpectroDataset([sd1, sd2])

    def patch_read_metadata(self: SpectroFile, *args: list, **kwargs: dict) -> None:
        return

    monkeypatch.setattr(SpectroFile, "_read_metadata", patch_read_metadata)

    sfs = [
        SpectroFile(
            "foo.npz",
            begin=Timestamp("08-17-1943 00:00:00"),
        ),
        SpectroFile(
            "bar.npz",
            begin=Timestamp("08-17-1943 00:00:00"),
        ),
    ]

    def patch_sds_files(
        self: SpectroDataset,
        *args: list,
        **kwargs: dict,
    ) -> list[SpectroFile]:
        return sfs

    monkeypatch.setattr(SpectroDataset, "files", property(patch_sds_files))

    move_calls = {}

    def patch_spectrofile_move(
        self: SpectroFile,
        folder: Path,
        *args: list,
        **kwargs: dict,
    ) -> None:
        move_calls[self] = folder

    monkeypatch.setattr(SpectroFile, "move", patch_spectrofile_move)

    sds.folder = Path(r"cool")

    assert move_calls[sfs[0]] == sds.folder
    assert move_calls[sfs[1]] == sds.folder


def test_spectro_dataset_data_from_dict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sd_from_dict_calls = {}

    def patch_sd_from_dict(dictionary: dict, *args: list, **kwargs: dict) -> str:
        for k, v in dictionary.items():
            sd_from_dict_calls[k] = v
            return k
        return ""

    monkeypatch.setattr(SpectroData, "from_dict", patch_sd_from_dict)

    output = SpectroDataset._data_from_dict(
        {"data1": {"cool": "fonz"}, "data2": {"top": "hype"}},
    )

    assert sd_from_dict_calls["cool"] == "fonz"
    assert sd_from_dict_calls["top"] == "hype"
    assert np.array_equal(output, ["cool", "top"])


def test_spectro_begin_and_end(monkeypatch: pytest.MonkeyPatch) -> None:
    def mocked_ad_init(
        self: AudioData | SpectroData,
        *args: list,
        **kwargs: dict,
    ) -> None:
        begin: Timestamp = kwargs["begin"]
        end: Timestamp = kwargs["end"]

        self.items = [Event(begin=begin, end=end)]
        self.begin = kwargs["begin"]
        self.end = kwargs["end"]

    monkeypatch.setattr(AudioData, "__init__", mocked_ad_init)
    monkeypatch.setattr(SpectroData, "__init__", mocked_ad_init)

    ad = AudioData(
        begin=Timestamp("2020-01-01 00:00:00"),
        end=Timestamp("2020-01-01 00:01:00"),
    )
    sd = SpectroData(
        begin=Timestamp("2020-01-01 00:00:00"),
        end=Timestamp("2020-01-01 00:01:00"),
    )

    sd.audio_data = ad

    sd.begin = Timestamp("2020-01-01 00:00:15")
    sd.end = Timestamp("2020-01-01 00:00:30")

    assert ad.begin == sd.begin
    assert ad.end == sd.end


def test_spectro_write_welch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_dir_calls = []

    def mocked_mkdir(self: Path, *args: list, **kwargs: dict) -> None:
        created_dir_calls.append(self)

    monkeypatch.setattr(Path, "mkdir", mocked_mkdir)

    mocked_welch = np.array(range(100))

    def mocked_get_welch(self: SpectroData, *args: list, **kwargs: dict) -> np.ndarray:
        return mocked_welch

    monkeypatch.setattr(SpectroData, "get_welch", mocked_get_welch)

    savez_call = {}

    def mocked_savez(**kwargs: dict) -> None:
        for key, value in kwargs.items():
            savez_call[key] = value

    monkeypatch.setattr(np, "savez", mocked_savez)

    sd = SpectroData.from_audio_data(
        data=MockedAudioData(mocked_value=[0.0 for _ in range(48_000)]),
        fft=ShortTimeFFT(win=hamming(512), hop=128, fs=48_000),
    )

    target_folder = Path(r"foo/bar/cool")

    sd.write_welch(target_folder)

    assert target_folder in created_dir_calls
    assert savez_call["file"] == target_folder / f"{sd}.npz"
    assert savez_call["timestamps"] == f"{sd.begin}_{sd.end}"
    assert np.array_equal(savez_call["freq"], sd.fft.f)
    assert np.array_equal(savez_call["px"], mocked_welch)


def test_spectro_get_value_from_items_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def mocked_read_metadata(self: SpectroFile, *args: list, **kwargs: dict) -> None:
        sft = ShortTimeFFT(win=hamming(512), hop=128, fs=48_000)
        self.sample_rate = sft.fs
        self.mfft = sft.mfft
        self.begin, self.end = (
            Timestamp("09-18-1990 00:00:00"),
            Timestamp("09-18-1990 00:01:00"),
        )
        shape = sft.p_num(int(self.duration.total_seconds() * sft.fs))
        self.time = np.arange(shape) * self.duration.total_seconds() / shape
        self.time_resolution = (self.end - self.begin) / len(self.time)
        self.freq = sft.f
        self.window = sft.win
        self.hop = sft.hop
        self.sx_dtype = complex
        self.db_ref = 1.0
        self.v_lim = (0.0, 120.0)

    monkeypatch.setattr(SpectroFile, "_read_metadata", mocked_read_metadata)

    sf1 = SpectroFile(path=r"foo.npz", begin=Timestamp("09-18-1990 00:00:00"))
    sf2 = SpectroFile(path=r"bar.npz", begin=Timestamp("09-18-1990 00:00:00"))
    sf3 = SpectroFile(path=r"baz.npz", begin=Timestamp("09-18-1990 00:00:00"))

    sf2.freq /= 2
    sf3.hop *= 2

    si1, si2, si3 = (
        SpectroItem(
            file=sf,
            begin=sf.begin,
            end=sf.end,
        )
        for sf in (sf1, sf2, sf3)
    )

    with pytest.raises(ValueError, match=r"Items don't have the same frequency bins."):
        SpectroData([si1, si2]).get_value()

    with pytest.raises(ValueError, match=r"Items don't have the same time resolution."):
        SpectroData([si1, si3]).get_value()


def test_spectro_populated_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ad_sentinel = object()
    bd_sentinel = object()

    monkeypatch.setattr(
        AudioData,
        "populated_duration",
        property(lambda _: ad_sentinel),
    )
    monkeypatch.setattr(BaseData, "populated_duration", property(lambda _: bd_sentinel))

    sft = ShortTimeFFT(hamming(512), hop=128, fs=48_000)

    # SD with file(s) should return the file population
    monkeypatch.setattr(
        SpectroData,
        "files",
        property(
            lambda _: [DummyFile(path="foo", begin=Timestamp("2009-02-24 00:00:00"))],
        ),
    )
    assert (
        SpectroData.from_audio_data(
            data=MockedAudioData(mocked_value=[0, 1, 2]),
            fft=sft,
        ).populated_duration
        == bd_sentinel
    )

    # SD without files should return the file population
    monkeypatch.setattr(SpectroData, "files", property(lambda _: None))
    assert (
        SpectroData.from_audio_data(
            data=MockedAudioData(mocked_value=[0, 1, 2]),
            fft=sft,
        ).populated_duration
        == ad_sentinel
    )

    # SD With no files or audio data return 0.
    sd = SpectroData.from_audio_data(
        data=MockedAudioData(mocked_value=[0, 1, 2]),
        fft=sft,
    )
    sd.audio_data = None
    assert sd.populated_duration == Timedelta(0.0)


def test_spectro_get_db_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    get_value_calls = []

    def mock_get_value(self, *args, **kwargs) -> np.ndarray:
        get_value_calls.append(self)
        return np.array([1, 2, 3])

    def mock_to_db(self: SpectroData | None, sx: np.ndarray) -> np.ndarray:
        return sx * 10

    monkeypatch.setattr(SpectroData, "get_value", mock_get_value)
    monkeypatch.setattr(SpectroData, "_to_db", mock_to_db)

    sd = SpectroData.from_audio_data(
        data=MockedAudioData(mocked_value=[0, 1, 2]),
        fft=ShortTimeFFT(hamming(512), hop=128, fs=48_000),
    )

    # Passing the Sx should not call get_value()
    vs = np.array([1, 2, 3, 4, 5])
    sx_db = sd.get_db_value(sx=vs)
    assert len(get_value_calls) == 0
    assert np.array_equal(sx_db, mock_to_db(None, sx=vs))

    # Not passing the Sx should call get_value()
    sx_db = sd.get_db_value()
    assert len(get_value_calls) == 1
    assert get_value_calls[0] == sd
    assert np.array_equal(sx_db, mock_to_db(None, sx=sd.get_value()))


def test_duplicate_data_check(monkeypatch: pytest.monkeypatch) -> None:
    check_calls = [0]

    def mock_check_duplicate_data_names(
        *args,
        **kwargs,
    ) -> None:
        check_calls[0] += 1

    monkeypatch.setattr(
        SpectroDataset,
        "_check_duplicate_data_names",
        mock_check_duplicate_data_names,
    )

    sds = SpectroDataset([])

    sds.save_spectrogram(folder=Path("bantam"))

    assert check_calls[0] == 1

    sds.save_all(spectrum_folder=Path("bantam"), spectrogram_folder=Path("lyons"))

    assert check_calls[0] == 2


def test_spectro_data_get_audio_data_value() -> None:
    af = MockedAudioFile(
        mocked_value=np.array([[0.0, 1.0, 2.0, 3.0] for _ in range(10)]),
    )
    ad = AudioData.from_files([af], channels=[1, 3])
    sd = SpectroData.from_audio_data(
        data=ad,
        fft=ShortTimeFFT(win=hamming(16), hop=16, fs=ad.sample_rate),
    )

    sd.audio_channel = 1  # Should target the second channel of the file
    assert np.array_equal(sd.get_audio_data_value(), af.mocked_value[:, 1])


def test_spectro_data_with_multichannel_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    mocked_audio_value = np.array([[0.0, 1.0, 2.0] for _ in range(100)])

    ad = MockedAudioData(
        mocked_value=mocked_audio_value,
    )

    # By default, SpectroData targets channel 0
    sd = SpectroData.from_audio_data(
        data=ad,
        fft=ShortTimeFFT(win=hamming(16), hop=16, fs=ad.sample_rate),
    )
    assert sd.audio_channel == 0

    last_fetched_audio = []
    fft_stft = ShortTimeFFT.stft

    def mock_stft(*args, **kwargs) -> np.ndarray:
        last_fetched_audio.clear()
        last_fetched_audio[:] = kwargs["x"]
        return fft_stft(self=sd.fft, *args, **kwargs)

    monkeypatch.setattr(sd.fft, "stft", mock_stft)

    sd.get_value()
    assert np.array_equal(last_fetched_audio, [m[0] for m in mocked_audio_value])

    # Set the audio_channel to the second channel
    sd.audio_channel = 1
    sd.get_value()
    assert np.array_equal(last_fetched_audio, [m[1] for m in mocked_audio_value])

    # SpectroData.audio_channel is the index of the channel of the audio **file**
    # (not the index of the channel in the AudioData.channels list)
    sd.audio_data.channels = [1, 2]
    sd.audio_channel = 1
    sd.get_value()
    assert np.array_equal(last_fetched_audio, [m[1] for m in mocked_audio_value])


def test_spectrodata_audio_channel_raises_if_not_in_audio_data_channels() -> None:
    ad = MockedAudioData(
        mocked_value=np.ones(shape=(10, 3)),
    )
    ad.channels = [0, 2]

    sd = SpectroData.from_audio_data(
        data=ad,
        fft=ShortTimeFFT(win=hamming(48), hop=48, fs=ad.sample_rate),
    )

    with pytest.raises(
        ValueError,
        match=r"channel 1: AudioData only targets channels \[0, 2\]",
    ):
        sd.audio_channel = 1
