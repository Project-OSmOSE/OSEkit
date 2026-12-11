import logging
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from _pytest.logging import LogCaptureFixture
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
from pandas import DataFrame, Timedelta, Timestamp

from osekit.core.detection import (
    ConfidenceIndicator,
    Detection,
    DetectionMetaData,
    DetectorInfo,
    FrequencyBounds,
    Label,
    SignalParameters,
    Verification,
)


@pytest.fixture
def sample_detection() -> Detection:
    return Detection(
        metadata=DetectionMetaData(
            detection_id=35173,
            base_id=None,
            comments="He's a sneaky, sneaky dog friend",
            filename="its_teasy",
            phase="ANNOTATION",
            project="mockasin",
        ),
        begin=Timestamp("2013-11-05 00:00:00"),
        end=Timestamp("2013-11-05 00:00:10"),
        frequency_bounds=FrequencyBounds(
            min=1_000,
            max=3_000,
        ),
        label="Connan",
        detector_info=DetectorInfo(
            name="Mockasin",
            expertise="EXPERT",
        ),
        detection_type="BOX",
        confidence_indicator=ConfidenceIndicator(
            label="Sure",
            level=2,
            maximum_level=2,
        ),
        signal_quantity="SINGLE",
        signal_parameters=SignalParameters(
            does_overlap_other_signals=False,
            frequency_jumps=True,
            has_deterministic_chaos=True,
            has_harmonics=True,
            has_sidebands=True,
            has_subharmonics=False,
            is_intensity_too_low=False,
            max_frequency=2_800,
            min_frequency=1_300,
            nb_relative_maxes=2,
            nb_relative_mins=3,
            nb_steps=4,
            trend="MODULATED",
        ),
        verifications={
            Verification(
                verificator="soft_hair",
                is_validated=True,
            ),
        },
    )


@pytest.mark.parametrize(
    ("min_frequency", "max_frequency", "expectation"),
    [
        pytest.param(
            0,
            1000,
            nullcontext(1000),
            id="box_from_bottom",
        ),
        pytest.param(
            300,
            1000,
            nullcontext(700),
            id="box_bandwidth_from_higher_than_0",
        ),
        pytest.param(
            -10,
            1000,
            pytest.raises(ValueError, match=r"Min frequency.*-10"),
            id="negative_min_frequency_raises",
        ),
        pytest.param(
            0,
            -5,
            pytest.raises(ValueError, match=r"Max frequency.*-5"),
            id="negative_max_frequency_raises",
        ),
        pytest.param(
            80,
            50,
            pytest.raises(
                ValueError,
                match=r"Max frequency.*greater.*min frequency.*\(80,50\)",
            ),
            id="min_greater_than_max_raises",
        ),
        pytest.param(
            -20,
            -30,
            pytest.raises(
                ValueError,
                match=r"(?s)"  # Activates the DOTALL mode: includes \n in regex .*
                r"(?=.*Min frequency.*got -20)"
                r"(?=.*Max frequency.*got -30)"
                r"(?=.*Max frequency.*greater.*min frequency.*\(-20,-30\))",
            ),
            id="errors_concatenation",
        ),
    ],
)
def test_frequency_bounds(
    min_frequency: int,
    max_frequency: int,
    expectation: AbstractContextManager,
) -> None:
    with expectation as e:
        frequency_bounds = FrequencyBounds(min=min_frequency, max=max_frequency)
        assert frequency_bounds.bandwidth == e


def test_annotator_info() -> None:
    annotators = [
        DetectorInfo(name="ruby", expertise="NOVICE"),
        DetectorInfo(name="ruby", expertise="NOVICE"),
        DetectorInfo(name="haunt", expertise="EXPERT"),
        DetectorInfo(name="haunt", expertise="EXPERT"),
        DetectorInfo(name="nevada", expertise="EXPERT"),
        DetectorInfo(name="nevada", expertise="EXPERT"),
        DetectorInfo(name="haunt", expertise=None),
    ]

    nb_unique_annotators = 4

    assert sum(1 for _ in set(annotators)) == nb_unique_annotators


@pytest.mark.parametrize(
    ("label", "level", "max_level", "expectation"),
    [
        pytest.param(
            "Sure",
            1,
            1,
            nullcontext(),
            id="max_level_is_ok",
        ),
        pytest.param(
            "Not sure",
            0,
            1,
            nullcontext(),
            id="level_0_is_ok",
        ),
        pytest.param(
            "Moderate",
            1,
            2,
            nullcontext(),
            id="between_0_and_max_is_ok",
        ),
        pytest.param(
            "Moderate",
            3,
            2,
            pytest.raises(ValueError, match=r"level 3.*higher.*maximum level 2"),
            id="higher_than_max_raises",
        ),
    ],
)
def test_confidence_indicator_value_check(
    label: str,
    level: int,
    max_level: int,
    expectation: AbstractContextManager,
) -> None:
    with expectation:
        ConfidenceIndicator(
            label=label,
            level=level,
            maximum_level=max_level,
        )


@pytest.mark.parametrize(
    ("label", "relative_level_string", "expectation"),
    [
        pytest.param(
            "cool",
            "1/6",
            nullcontext(
                ConfidenceIndicator(
                    label="cool",
                    level=1,
                    maximum_level=6,
                ),
            ),
            id="correct_levels",
        ),
        pytest.param(
            "",
            "0.2",
            nullcontext(
                ConfidenceIndicator(
                    label=None,
                    level=0.2,
                    maximum_level=1,
                ),
            ),
            id="float_level",
        ),
        pytest.param(
            "cool",
            "4/2",
            pytest.raises(ValueError, match=r"level 4.*higher.*maximum level 2"),
            id="incorrect_levels_should_raise",
        ),
    ],
)
def test_confidence_indicator_from_string(
    label: str,
    relative_level_string: str,
    expectation: AbstractContextManager,
) -> None:
    with expectation as e:
        ci = ConfidenceIndicator.from_string(
            label=label,
            level=relative_level_string,
        )

        assert ci.label == e.label
        assert ci.level == e.level
        assert ci.maximum_level == e.maximum_level


def test_confidence_level_from_relative_str() -> None:
    assert ConfidenceIndicator.level_from_relative_level_string("3/9") == (3.0, 9.0)


def test_detections_from_csv(caplog: LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        detections = Detection.from_csv(
            csv=Path(__file__).parent / "_static" / "aplose_result.csv",
        )

    # Failed parsed line should be logged (weak comment at idx 10)
    assert "[11]" in caplog.text

    minimal_detection = next(d for d in detections if d.label is None)
    detections = [d for d in detections if d is not minimal_detection]

    # All records should be loaded
    assert minimal_detection is not None
    assert len(detections) == 10
    assert all(a.metadata.project == "great_tit" for a in detections)

    # Two distinct annotated files
    filenames = {a.metadata.filename for a in detections}
    assert filenames == {"990694", "994410"}

    # Types
    types = {a.type for a in detections}
    assert types == {"WEAK", "BOX"}

    # Phases
    phases = {a.metadata.phase for a in detections}
    assert phases == {"ANNOTATION", "VERIFICATION"}

    # Single signal parameters
    single = next(a for a in detections if a.metadata.detection_id == 586657)
    assert single.signal_quantity == "SINGLE"
    assert single.signal_parameters is not None
    assert not single.signal_parameters.is_intensity_too_low
    assert not single.signal_parameters.does_overlap_other_signals
    assert single.signal_parameters.min_frequency == 12000
    assert single.signal_parameters.max_frequency == 13000
    assert single.signal_parameters.nb_relative_mins == 3
    assert single.signal_parameters.nb_relative_maxes == 2
    assert single.signal_parameters.nb_steps == 4
    assert single.signal_parameters.trend == "MOD"
    assert single.signal_parameters.frequency_jumps
    assert single.signal_parameters.has_harmonics
    assert single.signal_parameters.has_sidebands
    assert not single.signal_parameters.has_subharmonics
    assert single.signal_parameters.has_deterministic_chaos

    # Multiple signal quantity: parameters should be None
    multiple = next(a for a in detections if a.metadata.detection_id == 586654)
    assert multiple.signal_quantity == "MULTIPLE"
    assert multiple.signal_parameters is None

    # Detection update
    update = next(a for a in detections if a.metadata.detection_id == 586669)
    assert update.metadata.base_id == 586655

    # Detection without base
    base = next(a for a in detections if a.metadata.detection_id == 586655)
    assert base.metadata.base_id is None

    # Annotator parsing
    annotators = {
        DetectorInfo(name="vashti", expertise="NOVICE"),
        DetectorInfo(name="heartleap", expertise=None),
        DetectorInfo(name="bunyan", expertise="EXPERT"),
        DetectorInfo(name="lookaftering", expertise="EXPERT"),
    }
    assert np.array_equal(
        annotators,
        {a.detector_info for a in detections},
    )

    # Verification parsing
    verificated = next(a for a in detections if a.metadata.detection_id == 586654)
    verification = {
        Verification(
            verificator="lookaftering",
            is_validated=True,
        ),
        Verification(
            verificator="bunyan",
            is_validated=False,
        ),
    }
    assert np.array_equal(verification, verificated.verifications)

    # Repr should be the detection ID
    detection = detections[0]
    assert str(detection) == str(detection.metadata.detection_id)

    # Non-specified confidence indicator should be None
    detection = next(d for d in detections if d.metadata.detection_id == 586673)
    assert detection.confidence_indicator is None

    # Confidence level parsed as n/MAX
    detection = next(d for d in detections if d.metadata.detection_id == 586656)
    assert detection.confidence_indicator.level == 1
    assert detection.confidence_indicator.maximum_level == 1

    # Confidence level parsed as a float
    detection = next(d for d in detections if d.metadata.detection_id == 586658)
    assert detection.confidence_indicator.level == 0.2
    assert detection.confidence_indicator.maximum_level == 1

    # Minimum required parameters detection
    assert minimal_detection.metadata is None
    assert minimal_detection.label is None
    assert minimal_detection.detector_info is None
    assert minimal_detection.type is None
    assert minimal_detection.confidence_indicator is None
    assert minimal_detection.signal_quantity is None
    assert minimal_detection.signal_parameters is None
    assert len(minimal_detection.verifications) == 0


def test_detections_from_csv_raises_if_no_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def mock_from_dict(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
        msg = r"Mock a TypeError while trying to parse a Detection object."
        raise TypeError(msg)

    monkeypatch.setattr(Detection, "from_dict", mock_from_dict)

    with pytest.raises(ValueError, match="No valid Detection was found"):
        Detection.from_csv(
            csv=Path(__file__).parent / "_static/minimal_detector_result.csv",
        )


def test_detections_to_dict(tmp_path: Path) -> None:
    for result_file in ("aplose_result.csv", "minimal_detector_result.csv"):
        detections = Detection.from_csv(
            csv=Path(__file__).parent / "_static" / result_file,
        )

        for detection in detections:
            assert Detection.from_dict(detection.to_dict()) == detection

        # Output dict should be formatted as an APLOSE output dict
        DataFrame([d.to_dict() for d in detections]).to_csv(tmp_path / "export.csv")
        assert np.array_equal(
            sorted(detections, key=str),
            sorted(Detection.from_csv(tmp_path / "export.csv"), key=str),
        )


def test_detection_to_rectangle(sample_detection: Detection) -> None:
    rectangle = sample_detection.to_rectangle()

    t1, t2 = sample_detection.begin, sample_detection.end

    f_box = sample_detection.frequency_bounds
    f1, f2 = f_box.min, f_box.max

    x, y = rectangle.xy

    assert x == t1
    assert y == f1

    assert x + rectangle.get_width() == t2
    assert y + rectangle.get_height() == f2

    assert not rectangle.fill
    assert sample_detection.to_rectangle(fill=True).fill


def test_detection_required_parameters() -> None:
    # only time and frequency bounds are required
    Detection(
        begin=Timestamp("1991-04-08 00:00:00"),
        end=Timestamp("1991-04-08 00:45:09"),
        frequency_bounds=FrequencyBounds(
            min=1991,
            max=2010,
        ),
    )


def test_minimal_detector_result_file() -> None:
    detections = Detection.from_csv(
        csv=Path(__file__).parent / "_static" / "minimal_detector_result.csv",
    )

    assert len(detections) == 2


def test_retro_compatibility() -> None:
    detections = Detection.from_csv(
        csv=Path(__file__).parent / "_static/retro_compatibility_result.csv",
    )

    assert detections[0].label == "bird"


def test_detections_from_csv_list() -> None:
    detections = Detection.from_csv(
        [
            Path(__file__).parent / "_static" / "minimal_detector_result.csv",
            Path(__file__).parent / "_static" / "minimal_detector_result.csv",
        ],
    )

    assert len(detections) == 4


def test_label_init() -> None:
    text = "cool"
    anchor = "bottom_left"
    inner_text = True
    text_kwargs = {
        "fontsize": 12,
        "color": "red",
    }
    background_kwargs = {"fill": True, "color": "blue"}

    label = Label(
        text=text,
        anchor=anchor,
        inner_text=inner_text,
        text_kwargs=text_kwargs,
        background_kwargs=background_kwargs,
    )

    assert label.text == text
    assert label.anchor == anchor
    assert label.inner_text == inner_text
    assert label.text_kwargs == text_kwargs
    assert label.background_kwargs == background_kwargs


def test_label_get_text_size_is_positive(custom_axes: Axes) -> None:
    label = Label("cool")

    width, height = label.get_text_size(ax=custom_axes)

    assert isinstance(width, Timedelta)

    assert width > Timedelta(0)
    assert height > 0


def test_label_get_size_longer_for_longer_text(custom_axes: Axes) -> None:
    short_label = Label("cool")
    long_label = Label("ultra cool stuff")

    width1, height1 = short_label.get_text_size(ax=custom_axes)
    width2, height2 = long_label.get_text_size(ax=custom_axes)

    assert width1 < width2
    assert height1 == pytest.approx(height2)


def test_label_get_size_depends_on_text_size(custom_axes: Axes) -> None:
    small_text = Label("cool", text_kwargs={"fontsize": 12})
    large_text = Label("cool", text_kwargs={"fontsize": 24})

    small_width, small_height = small_text.get_text_size(ax=custom_axes)
    large_width, large_height = large_text.get_text_size(ax=custom_axes)

    assert small_width < large_width
    assert small_height < large_height


def test_get_size_removes_text_from_ax(custom_axes: Axes) -> None:
    initial_artists = len(custom_axes.texts)

    Label("cool").get_text_size(ax=custom_axes)

    assert len(custom_axes.texts) == initial_artists


@pytest.mark.parametrize(
    ("anchor", "inner", "expected_x", "expected_y"),
    [
        pytest.param(
            "bottom_left",
            True,
            Timestamp("2020-01-01 00:00:00"),
            100,
            id="bottom_left_inner",
        ),
        pytest.param(
            "bottom_left",
            False,
            Timestamp("2020-01-01 00:00:00"),
            80,
            id="bottom_left_outer",
        ),
        pytest.param(
            "top_left",
            True,
            Timestamp("2020-01-01 00:00:00"),
            130,
            id="top_left_inner",
        ),
        pytest.param(
            "top_left",
            False,
            Timestamp("2020-01-01 00:00:00"),
            150,
            id="top_left_outer",
        ),
        pytest.param(
            "bottom_right",
            True,
            Timestamp("2020-01-01 00:00:20"),
            100,
            id="bottom_right_inner",
        ),
        pytest.param(
            "bottom_right",
            False,
            Timestamp("2020-01-01 00:00:20"),
            80,
            id="bottom_right_outer",
        ),
        pytest.param(
            "top_right",
            True,
            Timestamp("2020-01-01 00:00:20"),
            130,
            id="top_right_inner",
        ),
        pytest.param(
            "top_right",
            False,
            Timestamp("2020-01-01 00:00:20"),
            150,
            id="top_right_outer",
        ),
    ],
)
def test_label_get_coordinates(
    monkeypatch: pytest.MonkeyPatch,
    anchor: Literal["top_left", "top_right", "bottom_right", "bottom_left"],
    inner: bool,
    expected_x: Timestamp,
    expected_y: float,
) -> None:
    monkeypatch.setattr(
        Label,
        "get_text_size",
        lambda self, ax: (Timedelta(seconds=10), 20),
    )

    detection_rectangle = Rectangle(
        xy=(Timestamp("2020-01-01 00:00:00"), 100),
        width=Timedelta(seconds=30),
        height=50,
    )

    x, y = Label("", anchor=anchor, inner_text=inner).get_coordinates(
        ax=None,
        labelled_rect=detection_rectangle,
    )

    assert x == expected_x
    assert y == expected_y


def test_label_get_rectangle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        Label,
        "get_coordinates",
        lambda self, ax, labelled_rect: (Timestamp("2020-01-01 00:00:00"), 100),
    )

    monkeypatch.setattr(
        Label,
        "get_text_size",
        lambda self, ax: (Timedelta(seconds=10), 20),
    )

    label = Label(
        text="cool",
        background_kwargs={"color": (0.0, 0.0, 1.0), "alpha": 0.3},
    )

    detection_rectangle = Rectangle(
        xy=(Timestamp("2020-01-01 00:00:00"), 100),
        width=Timedelta(seconds=30),
        height=50,
    )

    rectangle = label.get_rectangle(ax=None, labelled_rect=detection_rectangle)

    assert rectangle.xy == (Timestamp("2020-01-01 00:00:00"), 100)
    assert rectangle.get_width() == Timedelta(seconds=10)
    assert rectangle.get_height() == 20

    assert rectangle.get_facecolor()[:-1] == (0.0, 0.0, 1.0)
    assert rectangle.get_alpha() == 0.3


def test_detection_plot_passes_rect_kwargs(
    custom_axes: Axes,
    sample_detection: Detection,
) -> None:
    sample_detection.plot(
        ax=custom_axes,
        detection_rect_kwargs={"color": (0.0, 1.0, 0.0)},
    )

    assert len(custom_axes.patches) == 1

    rectangle: Rectangle = custom_axes.patches[0]
    assert rectangle.get_facecolor()[:-1] == (0.0, 1.0, 0.0)


def test_detection_plot_doesnt_plot_label_if_parameter_is_false(
    custom_axes: Axes,
    sample_detection: Detection,
) -> None:
    sample_detection.plot(ax=custom_axes, plot_label=False)
    assert len(custom_axes.patches) == 1
    assert len(custom_axes.texts) == 0


def test_detection_plot_doesnt_plot_label_if_no_label(
    custom_axes: Axes,
    sample_detection: Detection,
) -> None:
    sample_detection.label = None
    sample_detection.plot(ax=custom_axes, plot_label=True)
    assert len(custom_axes.patches) == 1
    assert len(custom_axes.texts) == 0


def test_detection_plot_passes_label_kwargs(
    custom_axes: Axes,
    sample_detection: Detection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    label_kwargs = {
        "anchor": "bottom_right",
        "inner_text": True,
        "text_kwargs": {
            "fontsize": 42,
            "color": "red",
        },
        "background_kwargs": {
            "color": "blue",
            "alpha": 0.3,
        },
    }

    initialized_labels_kwargs = []
    label_init = Label.__init__

    def mock_label_init(*args: Any, **kwargs: Any) -> None:
        initialized_labels_kwargs.append(kwargs)
        label_init(*args, **kwargs)

    monkeypatch.setattr(Label, "__init__", mock_label_init)

    sample_detection.plot(
        ax=custom_axes,
        plot_label=True,
        label_kwargs=label_kwargs,
    )

    assert len(initialized_labels_kwargs) == 1

    # Check that all label_kwargs have been passed to the Label init
    assert label_kwargs.items() <= initialized_labels_kwargs[0].items()
    assert initialized_labels_kwargs[0]["text"] == sample_detection.label


@pytest.mark.parametrize(
    "label_kwargs",
    [
        pytest.param(
            {
                "anchor": "bottom_right",
                "inner_text": True,
                "text_kwargs": {
                    "fontsize": 42,
                    "color": "red",
                },
            },
            id="without_background_kwargs",
        ),
        pytest.param(
            {
                "anchor": "bottom_right",
                "inner_text": True,
                "text_kwargs": {
                    "fontsize": 42,
                    "color": "red",
                },
                "background_kwargs": {
                    "alpha": 0.3,
                },
            },
            id="with_background_kwargs",
        ),
    ],
)
def test_default_label_color_is_detection_color(
    custom_axes: Axes,
    sample_detection: Detection,
    monkeypatch: pytest.MonkeyPatch,
    label_kwargs: dict,
) -> None:
    detection_rect_kwargs = {
        "color": (0.0, 1.0, 0.0),
    }

    label_get_rectangle = Label.get_rectangle
    spied_label_rectangles = []

    def spy_label_rectangle(*args: Any, **kwargs: Any) -> Rectangle:
        output = label_get_rectangle(*args, **kwargs)
        spied_label_rectangles.append(output)
        return output

    monkeypatch.setattr(Label, "get_rectangle", spy_label_rectangle)

    sample_detection.plot(
        ax=custom_axes,
        detection_rect_kwargs=detection_rect_kwargs,
        label_kwargs=label_kwargs,
        plot_label=True,
    )

    assert len(spied_label_rectangles) == 1

    spied_rectangle = spied_label_rectangles[0]
    assert spied_rectangle.get_facecolor()[:-1] == detection_rect_kwargs["color"]


def test_detection_plot_with_label_adds_patch_and_text(
    custom_axes: Axes,
    sample_detection: Detection,
) -> None:
    label_kwargs = {
        "anchor": "bottom_right",
        "inner_text": True,
        "text_kwargs": {
            "fontsize": 42,
            "color": "red",
        },
        "background_kwargs": {
            "alpha": 0.3,
            "color": (0.0, 0.0, 1.0),
        },
    }

    detection_rect_kwargs = {
        "color": (0.0, 1.0, 0.0),
    }

    sample_detection.plot(
        ax=custom_axes,
        detection_rect_kwargs=detection_rect_kwargs,
        label_kwargs=label_kwargs,
        plot_label=True,
    )

    assert len(custom_axes.patches) == 2  # Detection rect + label background
    assert len(custom_axes.texts) == 1  # Label text

    detection_rect, label_background = custom_axes.patches

    assert detection_rect.get_facecolor()[:-1] == detection_rect_kwargs["color"]
    assert (
        label_background.get_facecolor()[:-1]
        == label_kwargs["background_kwargs"]["color"]
    )

    text = custom_axes.texts[0]
    assert text.get_fontsize() == label_kwargs["text_kwargs"]["fontsize"]


def test_detection_metadata_parameters_are_optional() -> None:
    empty_mt = DetectionMetaData()
    for field in (
        "project",
        "filename",
        "detection_id",
        "base_id",
        "comments",
        "phase",
    ):
        assert getattr(empty_mt, field) is None
