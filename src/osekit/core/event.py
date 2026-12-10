"""Event class."""

from __future__ import annotations

import bisect
import copy
import os
from dataclasses import dataclass, field
from itertools import accumulate
from operator import attrgetter
from typing import TYPE_CHECKING, TypeVar

from pandas import date_range
from tqdm import tqdm

from osekit.utils.timestamp import (
    last_window_end,
    localize_timestamp,
)

if TYPE_CHECKING:
    from pandas import Timedelta, Timestamp


@dataclass
class Event:
    """Events are bounded between begin an end attributes.

    Classes that have a beginning and an end should inherit from Event.
    """

    _begin: Timestamp = field(init=False, repr=False, compare=True)
    _end: Timestamp = field(init=False, repr=False, compare=True)

    def __init__(
        self,
        begin: Timestamp,
        end: Timestamp,
    ) -> None:
        """Initialize an Event instance with a beginning and an end."""
        self.begin = begin
        self.end = end
        self._validate()

    @property
    def begin(self) -> Timestamp:
        """Beginning of the event."""
        return self._begin

    @begin.setter
    def begin(self, value: Timestamp) -> None:
        if hasattr(self, "_end") and value > self._end:
            msg = f"Invalid Event: `end` ({self._end}) must be greater than `begin` ({value})."
            raise ValueError(msg)
        self._begin = value

    @property
    def end(self) -> Timestamp:
        """End of the event."""
        return self._end

    @end.setter
    def end(self, value: Timestamp) -> None:
        if hasattr(self, "_begin") and value < self._begin:
            msg = f"Invalid Event: `end` ({value}) must be greater than `begin` ({self._begin})."
            raise ValueError(msg)
        self._end = value

    @property
    def duration(self) -> Timedelta:
        """Duration of the event."""
        return self.end - self.begin

    def _validate(self) -> None:
        try:
            _ = self.duration
        except TypeError as e:
            msg = (
                "Did you forget to cast the begin and end parameters "
                "to pandas.Timestamp?"
            )
            e.add_note(msg)
            raise

    @property
    def key(self) -> int:
        """Hashed key used for storing events in hashmaps."""
        return hash((self.begin, self.end))

    def __repr__(self) -> str:
        """Overwrite repr."""
        return f"{self.begin} - {self.end}"

    def localize(self, timezone: str | None) -> None:
        """Localize the event begin and end in a timezone.

        If the event is already tz-aware, it will be converted
        to the target timezone.

        Parameters
        ----------
        timezone: str | None
            Target timezone

        """
        # We use the private fields here because we can't compare
        # naive and aware timestamps in the begin and end setters
        self._begin = localize_timestamp(timestamp=self._begin, timezone=timezone)
        self._end = localize_timestamp(timestamp=self._end, timezone=timezone)

    def overlaps(self, other: type[Event] | Event) -> bool:
        """Return ``True`` if the other event shares time with the current event.

        Parameters
        ----------
        other: type[Event] | Event
            The other event.

        Returns
        -------
        bool:
            ``True`` if the two events are overlapping, ``False`` otherwise.
            Two events overlapping means that any timestamp is shared between the two events.

        Examples
        --------
        >>> from pandas import Timestamp
        >>> Event(begin=Timestamp("2024-01-01 00:00:00"),end=Timestamp("2024-01-02 00:00:00")).overlaps(Event(begin=Timestamp("2024-01-01 12:00:00"),end=Timestamp("2024-01-02 12:00:00")))
        True
        >>> Event(begin=Timestamp("2024-01-01 00:00:00"),end=Timestamp("2024-01-02 00:00:00")).overlaps(Event(begin=Timestamp("2024-01-02 00:00:00"),end=Timestamp("2024-01-02 12:00:00")))
        False

        """
        return self.begin < other.end and self.end > other.begin

    def get_overlapping_events(self, events: list[TEvent]) -> list[TEvent]:
        """Return a list of events that overlap with the current event.

        The events input list must be sorted by ``begin`` and ``end`` Timestamps.

        Parameters
        ----------
        events: list[TEvent]
            The list of events to be filtered by overlap.
            It must be sorted by ``begin`` and ``end`` Timestamps.

        Returns
        -------
        list[TEvent]:
            The events from the events input list that overlap with the current event.

        """
        output = []
        stop_index = bisect.bisect(a=events, x=self.end, key=attrgetter("begin"))

        for i in range(stop_index):
            event = events[i]
            if event is not self and self.overlaps(event):
                output.append(event)

        return output

    @staticmethod
    def associate(
        events: list[TEvent],
        base_events: list[TEvent],
    ) -> list[tuple[TEvent, list[TEvent]]]:
        """Associate events from a list with the overlapping events from another list.

        Parameters
        ----------
        events: list[TEvent]
            The events that should be associated with ``base_events``.
        base_events: list[TEvent]
            The events ``events`` should be associated with.

        Returns
        -------
        list[tuple[TEvent, list[TEvent]]]:
            A list of tuples containing each Event from the ``event`` list and
            a lis of all Event from ``base_events`` this event overlaps with.

        """
        sorted_base_events = sorted(base_events, key=attrgetter("begin", "end"))
        base_begins = [event.begin for event in sorted_base_events]

        base_ends_cumulative_max = list(
            accumulate((event.end for event in sorted_base_events), max)
        )

        output = []

        for event in events:
            low = bisect.bisect_right(base_ends_cumulative_max, event.begin)
            high = bisect.bisect_right(base_begins, event.end)
            output.append(
                (
                    event,
                    [
                        base
                        for base in sorted_base_events[low:high]
                        if base is not event and event.overlaps(base)
                    ],
                ),
            )
        return output

    @classmethod
    def remove_overlaps(cls, events: list[TEvent]) -> list[TEvent]:
        """Resolve overlaps between events.

        If two events overlap within the whole events collection
        (that is if one event begins before the end of another event),
        the earliest event's end is set to the begin of the latest object.
        If multiple events overlap with one earlier event, only one is chosen as next.
        The chosen next event is the one that ends the latest.

        Parameters
        ----------
        events: list
            List of events in which to remove the overlaps.

        Returns
        -------
        list:
            The list of events with no overlap.

        Examples
        --------
        >>> from pandas import Timestamp
        >>> events = [Event(begin=Timestamp("00:00:00"),end=Timestamp("00:00:15")), Event(begin=Timestamp("00:00:10"),end=Timestamp("00:00:20"))]
        >>> events[0].end == events[1].begin
        False
        >>> events = Event.remove_overlaps(events)
        >>> events[0].end == events[1].begin
        True

        """
        if not events:
            return []

        events = sorted(
            events,
            key=lambda event: (event.begin, -1 * event.duration),
        )
        nb_events = len(events)

        result = []
        current = events[0]
        next_idx = 1

        while current:
            result.append(current)
            current_begin, current_end = current.begin, current.end

            kept = None
            kept_end = current_end
            idx = next_idx

            while idx < nb_events and (other := events[idx]).begin < current_end:
                other_end = other.end
                if other_end > current_begin:
                    if other_end > kept_end:
                        kept, kept_end = other, other_end
                else:
                    result.append(other)
                idx += 1

            next_idx = idx

            if kept:
                current.end = kept.begin
                current = kept
            elif next_idx < nb_events:
                current = events[next_idx]
                next_idx += 1
            else:
                current = None

        return result

    @classmethod
    def fill_gaps(
        cls,
        events: list[TEvent],
        filling_class: type[TEvent],
        **kwargs,
    ) -> list[TEvent]:
        """Return a list with empty events added in the gaps between items.

        The created empty events are instantiated from the ``filling_class`` class.

        Parameters
        ----------
        events: list[TEvent]
            List of events to fill.
        filling_class: type[TEvent]
            The class used for instantiating empty events in the gaps.
        kwargs
            Additional parameters to pass to the filling instance constructor.

        Returns
        -------
        list[TEvent]:
            List of events with no gaps.

        Examples
        --------
        >>> from pandas import Timestamp
        >>> events = [Event(begin = Timestamp("00:00:00"), end = Timestamp("00:00:10")), Event(begin = Timestamp("00:00:15"), end = Timestamp("00:00:25"))]
        >>> events = Event.fill_gaps(events, Event)
        >>> [(event.begin.second, event.end.second) for event in events]
        [(0, 10), (10, 15), (15, 25)]

        """
        events = sorted(
            [copy.copy(event) for event in events],
            key=lambda event: event.begin,
        )
        filled_event_list = []
        for index, event in enumerate(events[:-1]):
            next_event = events[index + 1]
            filled_event_list.append(event)
            if next_event.begin > event.end:
                filled_event_list.append(
                    filling_class(begin=event.end, end=next_event.begin, **kwargs),
                )
        filled_event_list.append(events[-1])
        return filled_event_list

    @staticmethod
    def generate(
        begin: Timestamp,
        end: Timestamp,
        overlap: float = 0.0,
        duration: Timedelta | None = None,
    ) -> list[TEvent]:
        r"""Generate a list of Events of given duration between two timestamps.

        Parameters
        ----------
        begin: Timestamp
            Beginning timestamp of the first event.
        end: Timestamp
            Timestamp after which no more event is returned.
        overlap: float
            Overlap between two successive events.
            Expressed in percentage, must be in the ``[0., 1.[`` range.
        duration: Timedelta|None
            Duration of the returned events.
            If ``None``, a single event is returned ranging from ``begin`` to ``end``.

        Returns
        -------
        List[TEvent]
            The list of events.

        """
        if begin.utcoffset() != end.utcoffset():
            msg = "Begin and end timestamps must have the same UTC offset."
            raise ValueError(msg)
        begin = localize_timestamp(timestamp=begin, timezone=end.tz)

        if end <= begin:
            return []

        duration, hop = Event._validate_generate_parameters(
            begin=begin,
            end=end,
            overlap=overlap,
            duration=duration,
        )

        begins = date_range(begin, end, freq=hop, inclusive="both")

        # Keep last event if it includes the end timestamp
        # Drop it if it begins at the end timestamp
        # (in that case it doesn't overlap with the end timestamp)
        if begins[-1] == end:
            begins = begins[:-1]

        return [Event(begin=begin, end=begin + duration) for begin in begins]

    @staticmethod
    def generate_around(
        begin: Timestamp,
        end: Timestamp,
        base_events: list[TEvent],
        overlap: float = 0.0,
        duration: Timedelta | None = None,
        *,
        lock_to_base_events: bool = False,
    ) -> list[tuple[TEvent, list[TEvent]]]:
        r"""Generate Events of given duration between two timestamps.

        This method optimizes the generation of events around a ``base_events`` list,
        that is when the generated events must be linked to the base events.


        Parameters
        ----------
        begin: Timestamp
            Beginning timestamp of the first event.
        end: Timestamp
            Timestamp after which no more event is returned.
        base_events: list[TEvent]
            List of events that the output events are generated around.
        overlap: float
            Overlap between two successive events.
            Expressed in percentage, must be in the ``[0., 1.[`` range.
        duration: Timedelta|None
            Duration of the returned events.
            If ``None``, a single event is returned ranging from ``begin`` to ``end``.
        lock_to_base_events: bool
            Output events are of the given ``duration`` duration, ranging from ``begin`` to ``end``.
            If ``lock_to_base_events`` is ``True``, the ``begin`` timestamp of output events
            that would start in-between base events is delayed to the ``begin`` of the next
            base event.

        Returns
        -------
        list[tuple[TEvent, list[TEvent]]]
            A list of tuple containing the output events and the associated
            values are the events from ``base_events`` with which each event overlaps.

            This is useful for e.g. directly accessing the files (base events) with
            which each data (output events) should be linked.

        """
        validated_duration, hop = Event._validate_generate_parameters(
            begin=begin,
            end=end,
            overlap=overlap,
            duration=duration,
        )

        base_events = sorted(base_events, key=attrgetter("begin", "end"))

        # We can filter out the base events that are out of range
        base_event_range = Event(
            begin=begin,
            end=last_window_end(
                begin=begin, end=end, window_duration=validated_duration, window_hop=hop
            ),
        )

        base_events = [
            event for event in base_events if event.overlaps(base_event_range)
        ]

        # Using a list of events for outputing the created events
        # and a dict of [Event.key, list[TEvent]] for the links
        output_events = []
        output_links = {}
        pointer = begin

        # Recompute duration if begin is delayed and duration was one whole Event
        if lock_to_base_events and duration is None:
            validated_duration = end - max(pointer, base_events[0].begin)

        # Events from previous base_events that might overlflow to the next one(s)
        overflowing_events = []
        for base_event in tqdm(
            base_events,
            disable=os.getenv("DISABLE_TQDM", "False").lower() in ("true", "1", "t"),
        ):
            if lock_to_base_events:
                # Jump to the base_event if the output event starts before it
                pointer = max(pointer, base_event.begin)
            else:
                empty_events = Event.generate(
                    begin=pointer,
                    end=base_event.begin,
                    overlap=overlap,
                    duration=validated_duration,
                )
                output_links |= {event.key: [] for event in empty_events}
                output_events += empty_events

                overflowing_events.extend(empty_events)
                if empty_events:
                    pointer = empty_events[-1].begin + hop

            # Remove overflowing events that doesn't overlap with this base event
            overflowing_events = [
                event for event in overflowing_events if event.overlaps(base_event)
            ]

            for overflowing_event in overflowing_events:
                output_links[overflowing_event.key].append(base_event)

            new_output_events = Event.generate(
                begin=pointer,
                end=min(end, base_event.end),
                overlap=overlap,
                duration=validated_duration,
            )

            output_links |= {event.key: [base_event] for event in new_output_events}
            output_events += new_output_events
            overflowing_events.extend(new_output_events)

            if new_output_events:
                pointer = new_output_events[-1].begin + hop

        if not lock_to_base_events:
            # Add eventual empty items if end > last base_event
            trailing_events = Event.generate(
                begin=pointer,
                end=end,
                overlap=overlap,
                duration=validated_duration,
            )
            output_links |= {event.key: [] for event in trailing_events}
            output_events += trailing_events

        return [(event, output_links[event.key]) for event in output_events]

    @staticmethod
    def _validate_generate_parameters(
        begin: Timestamp,
        end: Timestamp,
        overlap: float = 0.0,
        duration: Timedelta | None = None,
    ) -> tuple[Timedelta, Timedelta]:
        """Validate the parameters used for generating events.

        Returns the parsed duration of the events and the hop between two
        consecutive events.

        Parameters
        ----------
        begin: Timestamp
            Beginning timestamp of the first event.
        end: Timestamp
            Timestamp after which no more event is returned.
        overlap: float
            Overlap between two successive events.
            Expressed in percentage, must be in the ``[0., 1.[`` range.
        duration: Timedelta|None
            Duration of the returned events.
            If ``None``, a single event is returned ranging from ``begin`` to ``end``.

        Returns
        -------
        tuple[Timedelta,Timedelta]
            Duration of the events and hop between two consecutive events.

        """
        if not 0 <= overlap < 1:
            msg = f"Overlap must be in the [0., 1.[ interval, got {overlap}"
            raise ValueError(msg)

        duration = duration or end - begin
        hop = duration * (1 - overlap)

        return duration, hop


TEvent = TypeVar("TEvent", bound=Event)
