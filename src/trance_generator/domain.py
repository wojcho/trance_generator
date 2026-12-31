"""Immutable musical value objects and composition structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


SIXTEENTHS_PER_BAR = 16
BARS = 8
COMPOSITION_LENGTH = SIXTEENTHS_PER_BAR * BARS


@dataclass(frozen=True, order=True)
class AbsolutePitch:
    """MIDI pitch number, from 0 through 127."""

    value: int

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, int):
            raise TypeError("AbsolutePitch.value must be an integer")
        if not 0 <= self.value <= 127:
            raise ValueError("MIDI pitch must be in the range 0..127")
    
    def __str__(self) -> str:
        return f"{self.value}M"


@dataclass(frozen=True, order=True)
class RelativePitch:
    """Signed semitone offset from a reference pitch."""

    semitones: int

    def __post_init__(self) -> None:
        if isinstance(self.semitones, bool) or not isinstance(self.semitones, int):
            raise TypeError("RelativePitch.semitones must be an integer")

    def __str__(self) -> str:
        return f"{self.semitones:+d}s"


@dataclass(frozen=True, order=True)
class ScaledRelativePitch:
    """Signed, zero-based scale-degree offset from a reference scale degree."""

    degree: int

    def __post_init__(self) -> None:
        if isinstance(self.degree, bool) or not isinstance(self.degree, int):
            raise TypeError("ScaledRelativePitch.degree must be an integer")
    
    def __str__(self) -> str:
        return f"{self.degree:+d}sd"


@dataclass(frozen=True, order=True)
class Duration:
    """Duration or position measured in sixteenth-note units."""

    units: int

    def __post_init__(self) -> None:
        if isinstance(self.units, bool) or not isinstance(self.units, int):
            raise TypeError("Duration.units must be an integer")
        if self.units < 0:
            raise ValueError("Duration.units cannot be negative")
    
    def __str__(self) -> str:
        return f"{self.units}/16"


@dataclass(frozen=True)
class Hit:
    duration: Duration
    since_start: Duration

    def __post_init__(self) -> None:
        if self.duration.units <= 0:
            raise ValueError("A hit must have a positive duration")
    
    def __str__(self) -> str:
        return f"Hit({self.since_start.units}, {self.duration.units})"


@dataclass(frozen=True)
class Note(Hit):
    pitch: AbsolutePitch

    def __str__(self) -> str:
        return (
            f"Note({self.pitch.value}, {self.since_start.units}, "
            f"{self.duration.units})"
        )


@dataclass
class NotePattern:
    """Notes may overlap and may begin at the same time."""

    notes: list[Note] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.notes = list(self.notes)
        if not all(isinstance(note, Note) for note in self.notes):
            raise TypeError("NotePattern.notes must contain only Note objects")
    
    def __str__(self) -> str:
        return f"NotePattern({self.notes})"


@dataclass
class RhythmPattern:
    """Hits in a rhythm pattern must not overlap."""

    hits: list[Hit] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.hits = list(self.hits)
        if not all(isinstance(hit, Hit) for hit in self.hits):
            raise TypeError("RhythmPattern.hits must contain Hit objects")
        self.validate_non_overlapping()

    def validate_non_overlapping(self) -> None:
        ordered = sorted(self.hits, key=lambda hit: hit.since_start.units)
        previous_end = -1
        for hit in ordered:
            start = hit.since_start.units
            end = start + hit.duration.units
            if start < previous_end:
                raise ValueError("Hits in a RhythmPattern cannot overlap")
            previous_end = end
    
    def __str__(self) -> str:
        return f"RhythmPattern({len(self.hits)} hits)"


@dataclass(frozen=True)
class Scale:
    """A scale root plus ascending semitone intervals from that root.

    The root is an AbsolutePitch rather than a Note because scale roots
    are pitch references, not timed musical events.
    """

    root: AbsolutePitch
    intervals_from_root: tuple[RelativePitch, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "intervals_from_root", tuple(self.intervals_from_root))
        if not self.intervals_from_root:
            raise ValueError("A scale must contain at least one interval")
        if self.intervals_from_root[0].semitones != 0:
            raise ValueError("The first scale interval must be 0 (the root)")
        values = [interval.semitones for interval in self.intervals_from_root]
        if values != sorted(set(values)):
            raise ValueError("Scale intervals must be strictly increasing")
        if values[-1] >= 12:
            raise ValueError("Scale intervals must be within one octave (0..11)")

    def pitch_for_degree(self, degree: ScaledRelativePitch) -> AbsolutePitch:
        """Resolve a signed scale degree, wrapping across octaves."""
        size = len(self.intervals_from_root)
        octave, index = divmod(degree.degree, size)
        semitones = 12 * octave + self.intervals_from_root[index].semitones
        result = self.root.value + semitones
        if (result < 0 or result > 127):
            print(f"Warning, pitch out of range: {result}")
        result = max(0, min(127, result))
        return AbsolutePitch(result)
    
    def __str__(self) -> str:
        intervals = ", ".join(str(interval.semitones) for interval in self.intervals_from_root)
        return f"Scale({self.root.value}, [{intervals}])"


@dataclass
class PitchContour:
    values: list[ScaledRelativePitch]
    sampling_interval: Duration

    def __post_init__(self) -> None:
        self.values = list(self.values)
        if self.sampling_interval.units <= 0:
            raise ValueError("PitchContour sampling_interval must be positive")
        if not all(isinstance(value, ScaledRelativePitch) for value in self.values):
            raise TypeError("PitchContour.values must contain ScaledRelativePitch objects")
    
    def __str__(self) -> str:
        values = ", ".join(str(value.degree) for value in self.values)
        return (
            f"PitchContour([{values}], "
            f"{self.sampling_interval.units})"
        )


@dataclass
class PreComposition:
    scale: Scale
    pitch_contour: PitchContour
    initial_lead_bar: RhythmPattern
    initial_bass_bar: RhythmPattern

    def __str__(self) -> str:
        return (
            "PreComposition("
            f"{self.scale}, "
            f"{self.pitch_contour}, "
            f"{self.initial_lead_bar}, "
            f"{self.initial_bass_bar})"
        )


@dataclass
class Composition:
    chords: NotePattern
    lead: NotePattern
    bass: NotePattern
    kick: RhythmPattern
    clap: RhythmPattern
    closed_hh: RhythmPattern
    open_hh: RhythmPattern

    def validate_eight_bars(self) -> None:
        """Ensure every event is contained in the 8-bar (128-unit) form."""
        patterns: Iterable[tuple[str, Iterable[Hit]]] = (
            ("chords", self.chords.notes),
            ("lead", self.lead.notes),
            ("bass", self.bass.notes),
            ("kick", self.kick.hits),
            ("clap", self.clap.hits),
            ("closed_hh", self.closed_hh.hits),
            ("open_hh", self.open_hh.hits),
        )
        for name, events in patterns:
            for event in events:
                end = event.since_start.units + event.duration.units
                if event.since_start.units >= COMPOSITION_LENGTH or end > COMPOSITION_LENGTH:
                    raise ValueError(
                        f"{name} event at {event.since_start.units} with "
                        f"duration {event.duration.units} exceeds the 8-bar form"
                    )
    
    def __str__(self) -> str:
        return (
            "Composition("
            f"{self.chords}, {self.lead}, {self.bass}, "
            f"{self.kick}, {self.clap}, "
            f"{self.closed_hh}, {self.open_hh})"
        )
