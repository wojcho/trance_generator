import csv
import random

from .domain import (
    Scale,
    AbsolutePitch,
    RelativePitch,
)

from ..helpers.project_root import PROJECT_ROOT


SCALE_STATISTICS_PATH = (
    PROJECT_ROOT / "src/midi_dataset/scale_statistics.csv"
)

# Pitch classes, using MIDI note numbers.
NOTE_TO_PITCH_CLASS = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
}

MAJOR_INTERVALS = (0, 2, 4, 5, 7, 9, 11)
MINOR_INTERVALS = (0, 2, 3, 5, 7, 8, 10)

# Use C4 (MIDI 60) as the base octave.
ROOT_OCTAVE = 60


def generate_scale() -> Scale:
    """Generate a scale using the dataset's scale distribution."""

    scale_names = []
    weights = []

    with SCALE_STATISTICS_PATH.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            name = row["scale"].strip()
            occurrences = int(row["occurrences"])

            if name.lower() == "other" or occurrences <= 0:
                continue

            tonic, mode = name.rsplit(" ", 1)

            if tonic not in NOTE_TO_PITCH_CLASS:
                continue

            mode = mode.lower()

            if mode not in ("major", "minor"):
                continue

            scale_names.append((tonic, mode))
            weights.append(occurrences)

    if not scale_names:
        raise ValueError(
            f"No valid scales found in {SCALE_STATISTICS_PATH}"
        )

    tonic, mode = random.choices(
        scale_names,
        weights=weights,
        k=1,
    )[0]

    root_pitch_class = NOTE_TO_PITCH_CLASS[tonic]

    intervals = (
        MAJOR_INTERVALS
        if mode == "major"
        else MINOR_INTERVALS
    )

    return Scale(
        root=AbsolutePitch(ROOT_OCTAVE + root_pitch_class),
        intervals_from_root=tuple(
            RelativePitch(semitones)
            for semitones in intervals
        ),
    )
