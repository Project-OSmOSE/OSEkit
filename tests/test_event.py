from __future__ import annotations

from contextlib import nullcontext, AbstractContextManager

import numpy as np
import pytest
from pandas import Timedelta, Timestamp

from osekit.core.event import Event


@pytest.mark.parametrize(
    ("event1", "event2", "expected"),
    [
        pytest.param(
            Event(
                begin=Timestamp("2024-01-01 00:00:00"),
                end=Timestamp("2024-01-02 00:00:00"),
            ),
            Event(
                begin=Timestamp("2024-01-01 00:00:00"),
                end=Timestamp("2024-01-02 00:00:00"),
            ),
            True,
            id="same_event",
        ),
        pytest.param(
            Event(
                begin=Timestamp("2024-01-01 00:00:00"),
                end=Timestamp("2024-01-02 00:00:00"),
            ),
            Event(
                begin=Timestamp("2024-01-01 12:00:00"),
                end=Timestamp("2024-01-02 12:00:00"),
            ),
            True,
            id="overlapping_events",
        ),
        pytest.param(
            Event(
                begin=Timestamp("2024-01-01 12:00:00"),
                end=Timestamp("2024-01-02 12:00:00"),
            ),
            Event(
                begin=Timestamp("2024-01-01 00:00:00"),
                end=Timestamp("2024-01-02 00:00:00"),
            ),
            True,
            id="overlapping_events_reversed",
        ),
        pytest.param(
            Event(
                begin=Timestamp("2024-01-01 00:00:00"),
                end=Timestamp("2024-01-02 00:00:00"),
            ),
            Event(
                begin=Timestamp("2024-01-01 12:00:00"),
                end=Timestamp("2024-01-01 12:01:00"),
            ),
            True,
            id="embedded_events",
        ),
        pytest.param(
            Event(
                begin=Timestamp("2024-01-01 0:00:00"),
                end=Timestamp("2024-01-01 12:00:00"),
            ),
            Event(
                begin=Timestamp("2024-01-02 00:00:00"),
                end=Timestamp("2024-01-02 12:00:00"),
            ),
            False,
            id="non_overlapping_events",
        ),
        pytest.param(
            Event(
                begin=Timestamp("2024-01-02 0:00:00"),
                end=Timestamp("2024-01-02 12:00:00"),
            ),
            Event(
                begin=Timestamp("2024-01-01 00:00:00"),
                end=Timestamp("2024-01-01 12:00:00"),
            ),
            False,
            id="non_overlapping_events_reversed",
        ),
        pytest.param(
            Event(
                begin=Timestamp("2024-01-01 00:00:00"),
                end=Timestamp("2024-01-01 12:00:00"),
            ),
            Event(
                begin=Timestamp("2024-01-01 12:00:00"),
                end=Timestamp("2024-01-02 00:00:00"),
            ),
            False,
            id="border_sharing_isnt_overlapping",
        ),
        pytest.param(
            Event(
                begin=Timestamp("2024-01-01 00:00:00"),
                end=Timestamp("2024-01-01 00:00:00"),
            ),
            Event(
                begin=Timestamp("2024-01-01 00:00:00"),
                end=Timestamp("2024-01-01 00:00:00"),
            ),
            False,
            id="instantaneous_events_dont_overlap",
        ),
    ],
)
def test_overlapping_events(
    event1: Event,
    event2: Event,
    expected: bool,
) -> None:
    assert event1.overlaps(event2) is expected


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        pytest.param(
            [Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10"))],
            [Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10"))],
            id="only_one_event_is_unchanged",
        ),
        pytest.param(
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
            ],
            [Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10"))],
            id="doubled_event_is_removed",
        ),
        pytest.param(
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:15")),
                Event(begin=Timestamp("00:00:10"), end=Timestamp("00:00:20")),
            ],
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
                Event(begin=Timestamp("00:00:10"), end=Timestamp("00:00:20")),
            ],
            id="overlapping_event_is_truncated",
        ),
        pytest.param(
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:15")),
                Event(begin=Timestamp("00:00:10"), end=Timestamp("00:00:15")),
                Event(begin=Timestamp("00:00:10"), end=Timestamp("00:00:20")),
            ],
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
                Event(begin=Timestamp("00:00:10"), end=Timestamp("00:00:20")),
            ],
            id="longest_event_is_prioritized",
        ),
        pytest.param(
            [
                Event(begin=Timestamp("00:00:10"), end=Timestamp("00:00:25")),
                Event(begin=Timestamp("00:00:0"), end=Timestamp("00:00:15")),
                Event(begin=Timestamp("00:00:20"), end=Timestamp("00:00:35")),
            ],
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
                Event(begin=Timestamp("00:00:10"), end=Timestamp("00:00:20")),
                Event(begin=Timestamp("00:00:20"), end=Timestamp("00:00:35")),
            ],
            id="events_are_reordered",
        ),
    ],
)
def test_remove_overlaps(events: list[Event], expected: list[Event]) -> None:
    cleaned_events = Event.remove_overlaps(events)
    assert cleaned_events == expected


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        pytest.param(
            [Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10"))],
            [Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10"))],
            id="only_one_event_is_unchanged",
        ),
        pytest.param(
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
                Event(begin=Timestamp("00:00:10"), end=Timestamp("00:00:20")),
            ],
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
                Event(begin=Timestamp("00:00:10"), end=Timestamp("00:00:20")),
            ],
            id="consecutive_events_are_unchanged",
        ),
        pytest.param(
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
                Event(begin=Timestamp("00:00:20"), end=Timestamp("00:00:30")),
            ],
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
                Event(begin=Timestamp("00:00:10"), end=Timestamp("00:00:20")),
                Event(begin=Timestamp("00:00:20"), end=Timestamp("00:00:30")),
            ],
            id="one_gap_is_filled",
        ),
        pytest.param(
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
                Event(begin=Timestamp("00:00:20"), end=Timestamp("00:00:30")),
                Event(begin=Timestamp("00:00:35"), end=Timestamp("00:00:45")),
                Event(begin=Timestamp("00:01:00"), end=Timestamp("00:02:00")),
            ],
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
                Event(begin=Timestamp("00:00:10"), end=Timestamp("00:00:20")),
                Event(begin=Timestamp("00:00:20"), end=Timestamp("00:00:30")),
                Event(begin=Timestamp("00:00:30"), end=Timestamp("00:00:35")),
                Event(begin=Timestamp("00:00:35"), end=Timestamp("00:00:45")),
                Event(begin=Timestamp("00:00:45"), end=Timestamp("00:01:00")),
                Event(begin=Timestamp("00:01:00"), end=Timestamp("00:02:00")),
            ],
            id="multiple_gaps_are_filled",
        ),
    ],
)
def test_fill_event_gaps(events: list[Event], expected: list[Event]) -> None:
    filled_events = Event.fill_gaps(events, Event)
    assert filled_events == expected


@pytest.mark.parametrize(
    ("event", "events", "expected"),
    [
        pytest.param(
            Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
            [],
            [],
            id="no_event",
        ),
        pytest.param(
            Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
            ],
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
            ],
            id="one_identical_event",
        ),
        pytest.param(
            Event(begin=Timestamp("00:00:05"), end=Timestamp("00:00:15")),
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
            ],
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
            ],
            id="one_overlapping_from_start",
        ),
        pytest.param(
            Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
            [
                Event(begin=Timestamp("00:00:05"), end=Timestamp("00:00:15")),
            ],
            [
                Event(begin=Timestamp("00:00:05"), end=Timestamp("00:00:15")),
            ],
            id="one_overlapping_from_end",
        ),
        pytest.param(
            Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:10")),
            [
                Event(begin=Timestamp("00:00:15"), end=Timestamp("00:00:20")),
            ],
            [],
            id="one_not_overlapping",
        ),
        pytest.param(
            Event(begin=Timestamp("00:00:05"), end=Timestamp("00:00:10")),
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:05")),
                Event(begin=Timestamp("00:00:10"), end=Timestamp("00:00:15")),
            ],
            [],
            id="direct_following_is_not_overlapping",
        ),
        pytest.param(
            Event(
                begin=Timestamp("00:02:00"),
                end=Timestamp("00:02:30"),
            ),
            [
                Event(
                    begin=Timestamp("00:00:00"),
                    end=Timestamp("00:04:00"),
                ),
                Event(
                    begin=Timestamp("00:01:00"),
                    end=Timestamp("00:01:30"),
                ),
                Event(
                    begin=Timestamp("00:02:00"),
                    end=Timestamp("00:03:00"),
                ),
            ],
            [
                Event(
                    begin=Timestamp("00:00:00"),
                    end=Timestamp("00:04:00"),
                ),
                Event(
                    begin=Timestamp("00:02:00"),
                    end=Timestamp("00:03:00"),
                ),
            ],
            id="unsorted-ends",
        ),
        pytest.param(
            Event(begin=Timestamp("00:00:10"), end=Timestamp("00:00:20")),
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:05")),
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:07")),
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:12")),
                Event(begin=Timestamp("00:00:05"), end=Timestamp("00:00:10")),
                Event(begin=Timestamp("00:00:08"), end=Timestamp("00:00:15")),
                Event(begin=Timestamp("00:00:12"), end=Timestamp("00:00:18")),
                Event(begin=Timestamp("00:00:16"), end=Timestamp("00:00:24")),
                Event(begin=Timestamp("00:00:18"), end=Timestamp("00:00:30")),
                Event(begin=Timestamp("00:00:20"), end=Timestamp("00:00:25")),
                Event(begin=Timestamp("00:00:30"), end=Timestamp("00:00:35")),
            ],
            [
                Event(begin=Timestamp("00:00:00"), end=Timestamp("00:00:12")),
                Event(begin=Timestamp("00:00:08"), end=Timestamp("00:00:15")),
                Event(begin=Timestamp("00:00:12"), end=Timestamp("00:00:18")),
                Event(begin=Timestamp("00:00:16"), end=Timestamp("00:00:24")),
                Event(begin=Timestamp("00:00:18"), end=Timestamp("00:00:30")),
            ],
            id="full_mix",
        ),
    ],
)
def test_get_overlapping_events(
    event: Event,
    events: list[Event],
    expected: list[Event],
) -> None:
    events = sorted(events, key=lambda e: (e.begin, e.end))

    overlap_result = sorted(event.get_overlapping_events(events), key=lambda e: e.begin)
    expected_result = sorted(expected, key=lambda e: e.begin)

    assert all(
        result == expected
        for result, expected in zip(overlap_result, expected_result, strict=False)
    )

    assert len(overlap_result) == len(expected_result)

    # event instance that is in the events list should be excluded
    events.append(event)
    events = sorted(events, key=lambda e: (e.begin, e.end))
    overlap_result = sorted(event.get_overlapping_events(events), key=lambda e: e.begin)
    assert all(
        result == expected
        for result, expected in zip(overlap_result, expected_result, strict=False)
    )

    assert len(overlap_result) == len(expected_result)


@pytest.mark.parametrize(
    ("event", "updated_begin", "updated_end", "expected"),
    [
        pytest.param(
            Event(
                begin=Timestamp("2024-01-01 00:00:00"),
                end=Timestamp("2024-01-02 00:00:00"),
            ),
            Timestamp("2024-01-01 12:00:00"),
            None,
            nullcontext(
                Event(
                    begin=Timestamp("2024-01-01 12:00:00"),
                    end=Timestamp("2024-01-02 00:00:00"),
                ),
            ),
            id="valid_begin",
        ),
        pytest.param(
            Event(
                begin=Timestamp("2024-01-01 00:00:00"),
                end=Timestamp("2024-01-02 00:00:00"),
            ),
            None,
            Timestamp("2024-01-02 12:00:00"),
            nullcontext(
                Event(
                    begin=Timestamp("2024-01-01 00:00:00"),
                    end=Timestamp("2024-01-02 12:00:00"),
                ),
            ),
            id="valid_end",
        ),
        pytest.param(
            Event(
                begin=Timestamp("2024-01-01 00:00:00"),
                end=Timestamp("2024-01-02 00:00:00"),
            ),
            Timestamp("2024-01-03 00:00:00"),
            None,
            pytest.raises(ValueError, match="`end`.*must be greater than `begin`.*"),
            id="invalid_begin_after_end",
        ),
        pytest.param(
            Event(
                begin=Timestamp("2024-01-01 00:00:00"),
                end=Timestamp("2024-01-02 00:00:00"),
            ),
            None,
            Timestamp("2023-12-31 23:59:59"),
            pytest.raises(ValueError, match="`end`.*must be greater than `begin`.*"),
            id="invalid_end_before_begin",
        ),
        pytest.param(
            Event(
                begin=Timestamp("2024-01-01 00:00:00"),
                end=Timestamp("2024-01-01 01:00:00"),
            ),
            Timestamp("2024-01-01 01:00:00"),
            None,
            nullcontext(
                Event(
                    begin=Timestamp("2024-01-01 01:00:00"),
                    end=Timestamp("2024-01-01 01:00:00"),
                ),
            ),
            id="begin_equals_end",
        ),
    ],
)
def test_event_begin_end_updates(
    event: Event,
    updated_begin: Timestamp | None,
    updated_end: Timestamp | None,
    expected: AbstractContextManager[Event],
) -> None:
    def update_event(
        cool_event: Event,
        begin: Timestamp | None,
        end: Timestamp | None,
    ) -> Event:
        if begin:
            cool_event.begin = begin
        if end:
            cool_event.end = end
        return cool_event

    with expected as e:
        assert update_event(event, updated_begin, updated_end) == e


@pytest.mark.parametrize(
    ("begin", "end", "expected"),
    [
        pytest.param(
            Timestamp("00:01"),
            Timestamp("00:00"),
            pytest.raises(ValueError, match=r"`end`.*must be greater than `begin`.*"),
            id="begin_after_end",
        ),
        pytest.param(
            "00:00:00",
            "00:00:10",
            pytest.raises(TypeError, match=r"forget to cast"),
            id="non_timestamp_parameters",
        ),
    ],
)
def test_event_errors(
    begin: Timestamp, end: Timestamp, expected: AbstractContextManager
) -> None:
    with expected:
        Event(begin=begin, end=end)


def test_repr() -> None:
    assert (
        repr(
            Event(
                begin=Timestamp("1990-09-12 12:00:00"),
                end=Timestamp("1990-09-12 12:00:10"),
            ),
        )
        == "1990-09-12 12:00:00 - 1990-09-12 12:00:10"
    )


@pytest.mark.parametrize(
    ("event", "expected_duration"),
    [
        pytest.param(
            Event(
                begin=Timestamp("1990-09-12 12:00:00"),
                end=Timestamp("1990-09-12 12:00:10"),
            ),
            Timedelta(seconds=10),
            id="non-instantaneous_event",
        ),
        pytest.param(
            Event(
                begin=Timestamp("1990-09-12 12:00:10"),
                end=Timestamp("1990-09-12 12:00:10"),
            ),
            Timedelta(seconds=0),
            id="instantaneous_event",
        ),
    ],
)
def test_duration(event: Event, expected_duration: Timedelta) -> None:
    assert event.duration == expected_duration


@pytest.mark.parametrize(
    ("event", "timezone", "expected"),
    [
        pytest.param(
            Event(
                begin=Timestamp("18-02-1954 00:00:00"),
                end=Timestamp("26-05-2022 00:00:00"),
            ),
            "UTC+0100",
            Event(
                begin=Timestamp("18-02-1954 00:00:00+0100"),
                end=Timestamp("26-05-2022 00:00:00+0100"),
            ),
            id="naive_to_aware",
        ),
        pytest.param(
            Event(
                begin=Timestamp("18-02-1954 00:00:00+0100"),
                end=Timestamp("26-05-2022 00:00:00+0100"),
            ),
            None,
            Event(
                begin=Timestamp("18-02-1954 00:00:00"),
                end=Timestamp("26-05-2022 00:00:00"),
            ),
            id="aware_to_naive",
        ),
        pytest.param(
            Event(
                begin=Timestamp("18-02-1954 00:00:00+0100"),
                end=Timestamp("26-05-2022 00:00:00+0100"),
            ),
            "UTC+0300",
            Event(
                begin=Timestamp("18-02-1954 02:00:00+0300"),
                end=Timestamp("26-05-2022 02:00:00+0300"),
            ),
            id="aware_to_aware_converts_timezones",
        ),
    ],
)
def test_localize(event: Event, timezone: str | None, expected: Event) -> None:
    event.localize(timezone)
    assert event == expected


def tuple_to_event(value: tuple[str, str]) -> Event:
    return Event(*map(Timestamp, value))


def test_tuple_to_event() -> None:
    assert tuple_to_event(value=("00:00", "01:00")) == Event(
        begin=Timestamp("00:00"), end=Timestamp("01:00")
    )


@pytest.mark.parametrize(
    ("begin", "end", "overlap", "duration", "expected"),
    [
        pytest.param(
            "00:00",
            "00:10",
            0.0,
            None,
            [
                ("00:00", "00:10"),
            ],
            id="no_duration_is_full_range",
        ),
        pytest.param(
            "01:00",
            "00:00",
            0.0,
            None,
            [],
            id="end_before_begin_returns_empty",
        ),
        pytest.param(
            "01:00",
            "01:00",
            0.0,
            None,
            [],
            id="end_at_begin_returns_empty",
        ),
        pytest.param(
            "00:00",
            "00:10",
            0.0,
            Timedelta(minutes=5),
            [
                ("00:00", "00:05"),
                ("00:05", "00:10"),
            ],
            id="end_timestamp_on_event_end",
        ),
        pytest.param(
            "00:00",
            "00:08",
            0.0,
            Timedelta(minutes=5),
            [
                ("00:00", "00:05"),
                ("00:05", "00:10"),
            ],
            id="end_timestamp_within_event",
        ),
        pytest.param(
            "00:00",
            "00:10",
            1 / 3,
            Timedelta(minutes=3),
            [
                ("00:00", "00:03"),
                ("00:02", "00:05"),
                ("00:04", "00:07"),
                ("00:06", "00:09"),
                ("00:08", "00:11"),
            ],
            id="overlapping_events",
        ),
    ],
)
def test_generate(
    begin: str,
    end: str,
    overlap: float,
    duration: Timedelta | None,
    expected: list[tuple[str, str]],
) -> None:
    begin = Timestamp(begin)
    end = Timestamp(end)
    expected = list(map(tuple_to_event, expected))

    assert np.array_equal(
        Event.generate(begin=begin, end=end, overlap=overlap, duration=duration),
        expected,
    )


@pytest.mark.parametrize(
    ("begin", "end", "overlap", "duration", "error_msg"),
    [
        pytest.param(
            Timestamp("00:00"),
            Timestamp("00:10"),
            -1,
            None,
            "Overlap must be",
            id="negative_overlap_raises",
        ),
        pytest.param(
            Timestamp("00:00"),
            Timestamp("00:10"),
            2,
            None,
            "Overlap must be",
            id="higher_than_one_overlap_raises",
        ),
        pytest.param(
            Timestamp("00:00"),
            Timestamp("00:10"),
            1,
            None,
            "Overlap must be",
            id="exactly_one_overlap_raises",
        ),
        pytest.param(
            Timestamp("00:00+0100"),
            Timestamp("00:10+0200"),
            0.0,
            None,
            "same UTC offset",
            id="mismatching_UTC_offsets",
        ),
    ],
)
def test_generate_errors(
    begin: Timestamp,
    end: Timestamp,
    overlap: float,
    duration: Timedelta | None,
    error_msg: str,
) -> None:
    with pytest.raises(ValueError, match=error_msg):
        Event.generate(begin=begin, end=end, overlap=overlap, duration=duration)


@pytest.mark.parametrize(
    (
        "begin",
        "end",
        "duration",
        "overlap",
        "lock_to_base_events",
        "base_events",
        "expected",
    ),
    [
        pytest.param(
            "00:00",
            "01:00",
            None,
            0.0,
            False,
            [
                ("00:00", "01:00"),
            ],
            {("00:00", "01:00"): [("00:00", "01:00")]},
            id="generate_around_one_full_file",
        ),
        pytest.param(
            "00:00",
            "01:00",
            None,
            0.0,
            False,
            [
                ("00:20", "00:40"),
            ],
            {("00:00", "01:00"): [("00:20", "00:40")]},
            id="generate_oustide_range",
        ),
        pytest.param(
            "00:00",
            "01:00",
            Timedelta(minutes=20),
            0.0,
            False,
            [
                ("00:25", "00:35"),
            ],
            {
                ("00:00", "00:20"): [],
                ("00:20", "00:40"): [
                    ("00:25", "00:35"),
                ],
                ("00:40", "01:00"): [],
            },
            id="generate_multiple_events_oustide_range",
        ),
        pytest.param(
            "00:00",
            "01:00",
            Timedelta(minutes=10),
            0.0,
            False,
            [
                ("00:05", "00:15"),
                ("00:45", "00:55"),
            ],
            {
                ("00:00", "00:10"): [("00:05", "00:15")],
                ("00:10", "00:20"): [("00:05", "00:15")],
                ("00:20", "00:30"): [],
                ("00:30", "00:40"): [],
                ("00:40", "00:50"): [("00:45", "00:55")],
                ("00:50", "01:00"): [("00:45", "00:55")],
            },
            id="generate_with_gap_between_events",
        ),
        pytest.param(
            "00:00",
            "02:20",
            Timedelta(minutes=30),
            1 / 3,
            False,
            [
                ("00:35", "00:42"),
                ("00:45", "00:55"),
                ("01:35", "01:45"),
            ],
            {
                ("00:00", "00:30"): [],
                ("00:20", "00:50"): [("00:35", "00:42"), ("00:45", "00:55")],
                ("00:40", "01:10"): [("00:35", "00:42"), ("00:45", "00:55")],
                ("01:00", "01:30"): [],
                ("01:20", "01:50"): [("01:35", "01:45")],
                ("01:40", "02:10"): [("01:35", "01:45")],
                ("02:00", "02:30"): [],
            },
            id="generate_with_overlap",
        ),
        pytest.param(
            "00:00",
            "01:30",
            Timedelta(hours=1),
            0.0,
            False,
            [
                ("00:00", "01:00"),
                ("01:40", "02:40"),
            ],
            {
                ("00:00", "01:00"): [("00:00", "01:00")],
                ("01:00", "02:00"): [("01:40", "02:40")],
            },
            id="base_file_that_starts_after_end_is_included",
        ),
        pytest.param(
            "00:00",
            "01:00",
            None,
            0.0,
            True,
            [
                ("00:00", "01:00"),
            ],
            {("00:00", "01:00"): [("00:00", "01:00")]},
            id="generate_around_one_full_file_locked",
        ),
        pytest.param(
            "00:00",
            "01:00",
            None,
            0.0,
            True,
            [
                ("00:20", "00:40"),
            ],
            {("00:20", "01:00"): [("00:20", "00:40")]},
            id="generate_oustide_range_locked",
        ),
        pytest.param(
            "00:00",
            "01:00",
            Timedelta(minutes=20),
            0.0,
            True,
            [
                ("00:25", "00:35"),
            ],
            {
                ("00:25", "00:45"): [("00:25", "00:35")],
            },
            id="generate_multiple_events_oustide_range_locked",
        ),
        pytest.param(
            "00:00",
            "01:00",
            Timedelta(minutes=10),
            0.0,
            True,
            [
                ("00:05", "00:20"),
                ("00:45", "00:55"),
            ],
            {
                ("00:05", "00:15"): [("00:05", "00:20")],
                ("00:15", "00:25"): [("00:05", "00:20")],
                ("00:45", "00:55"): [("00:45", "00:55")],
            },
            id="generate_with_gap_between_events_locked",
        ),
        pytest.param(
            "00:00",
            "02:20",
            Timedelta(minutes=30),
            2 / 3,
            True,
            [
                ("00:35", "00:42"),
                ("00:45", "00:55"),
                ("01:35", "01:45"),
            ],
            {
                ("00:35", "01:05"): [("00:35", "00:42"), ("00:45", "00:55")],
                ("00:45", "01:15"): [("00:45", "00:55")],
                ("01:35", "02:05"): [("01:35", "01:45")],
            },
            id="generate_with_overlap_locked",
        ),
        pytest.param(
            "00:00",
            "01:30",
            Timedelta(hours=1),
            0.0,
            True,
            [
                ("00:00", "01:00"),
                ("01:40", "02:40"),
            ],
            {
                ("00:00", "01:00"): [("00:00", "01:00")],
            },
            id="base_file_that_starts_after_end_is_excluded_locked",
        ),
    ],
)
def test_generate_around(
    begin: str,
    end: str,
    duration: Timedelta | None,
    overlap: float,
    lock_to_base_events: bool,
    base_events: list[tuple[str, str]],
    expected: dict[tuple[str, str], list[tuple[str, str]]],
) -> None:
    begin, end = map(Timestamp, (begin, end))
    base_events = list(map(tuple_to_event, base_events))
    expected = [
        (tuple_to_event(key), list(map(tuple_to_event, value)))
        for key, value in expected.items()
    ]

    result = Event.generate_around(
        begin=begin,
        end=end,
        duration=duration,
        overlap=overlap,
        base_events=base_events,
        lock_to_base_events=lock_to_base_events,
    )

    for r, e in zip(result, expected, strict=True):
        result_event, result_base_events = r
        expected_event, expected_base_events = e

        assert result_event == expected_event
        assert np.array_equal(result_base_events, expected_base_events)
