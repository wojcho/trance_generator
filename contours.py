from pathlib import Path

import torch

from src.trance_generator.domain import (
    AbsolutePitch,
    Composition,
    Duration,
    Hit,
    Note,
    NotePattern,
    RhythmPattern,
    ScaledRelativePitch,
)
from src.trance_generator.generate_pitch_contour import (
    generate_pitch_contour,
)
from src.trance_generator.midi import composition_to_midi
from src.trance_generator.configuration import PitchContourParameters
from src.trance_generator.generate_scale import generate_scale

OUTPUT_DIR = Path("media/contour_dataset")
NUM_CONTOURS = 100


scale = generate_scale()

all_rhythm = RhythmPattern(
    hits=[
        Hit(
            duration=Duration(1),
            since_start=Duration(i),
        )
        for i in range(128)
    ]
)

empty_notes = NotePattern()
empty_rhythm = RhythmPattern()

parameters = PitchContourParameters(
    max_length=128,
    min_length=128,
    temperature=0.9,
    top_k=10,
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for index in range(NUM_CONTOURS):
    contour = generate_pitch_contour(parameters)
    print(contour)

    # Convert relative scale degrees into absolute MIDI pitches.
    current_degree = 0
    lead_notes_list = []

    for movement, hit in zip(contour.values, all_rhythm.hits):
        current_degree += movement.degree

        lead_notes_list.append(
            Note(
                duration=hit.duration,
                since_start=hit.since_start,
                pitch=scale.pitch_for_degree(
                    ScaledRelativePitch(degree=current_degree)
                ),
            )
        )

    lead_notes = NotePattern(notes=lead_notes_list)

    composition = Composition(
        chords=empty_notes,
        lead=lead_notes,
        bass=empty_notes,
        kick=empty_rhythm,
        clap=empty_rhythm,
        closed_hh=empty_rhythm,
        open_hh=empty_rhythm,
    )

    output_path = OUTPUT_DIR / f"contour_{index:04d}.mid"

    pitches = [note.pitch.value for note in lead_notes.notes]

    print(f"Contour {index}:")
    print("Unique pitches:", sorted(set(pitches)))
    print("Pitch sequence:", pitches)
    print("Pitch changes:", sum(
        a != b for a, b in zip(pitches, pitches[1:])
    ))
    composition_to_midi(composition, str(output_path))

    print(f"Generated {output_path}")

print(f"Finished generating {NUM_CONTOURS} contours.")
