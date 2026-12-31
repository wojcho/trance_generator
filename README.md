# Trance Generator

## Conventions

- 140 BPM, 4/4, exactly 8 bars.
- Time is represented as integer sixteenth-note units (`Duration.units`).
- 1 bar = 16 units; 8 bars = 128 units.
- MIDI uses 480 ticks per quarter note, so 1 unit = 120 ticks.
- `AbsolutePitch` uses MIDI note numbers (0–127).
- `RelativePitch` is a semitone offset.
- `ScaledRelativePitch` is a zero-based scale-degree offset; negative values are allowed.
- MIDI channels in the API are human-readable, one-based channel numbers (1–7). They are converted to MIDI's zero-based channel indices when written.

## Track mapping

| Track | MIDI channel | Program / note |
|---|---:|---|
| Kick | 1 | 60 / C4 |
| Clap | 2 | 60 / C4 |
| Open hi-hat | 3 | 60 / C4 |
| Closed hi-hat | 4 | 60 / C4 |
| Bass | 5 | GM Synth Bass 1 (program 39, displayed numbering) |
| Lead | 6 | GM Lead 1 / Square (program 81, displayed numbering) |
| Chords | 7 | GM Pad 1 / New Age (program 89, displayed numbering) |

Warning: In conventional General MIDI percussion setups, drums are usually sent all on channel 10, and with different corresponding program/note numbers.

## Run tests

```bash
pytest
```

## Minimal usage of convertion from internal format to MIDI

```python
from src.trance_generator.domain import (
    AbsolutePitch, Composition, Duration, Hit, Note, NotePattern,
    RhythmPattern,
)
from src.trance_generator.midi import composition_to_midi

def note(pitch: int, start: int, length: int) -> Note:
    return Note(
        pitch=AbsolutePitch(pitch),
        since_start=Duration(start),
        duration=Duration(length),
    )

composition = Composition(
    chords=NotePattern([note(48, 0, 16), note(51, 0, 16), note(55, 0, 16)]),
    lead=NotePattern([note(72, 0, 4), note(74, 4, 4), note(75, 8, 8)]),
    bass=NotePattern([note(36, 2, 2), note(36, 6, 2), note(36, 10, 2), note(36, 14, 2)]),
    kick=RhythmPattern([Hit(Duration(2), Duration(i)) for i in range(0, 128, 4)]),
    clap=RhythmPattern([Hit(Duration(2), Duration(i)) for i in range(4, 128, 8)]),
    closed_hh=RhythmPattern([Hit(Duration(2), Duration(i)) for i in range(0, 128, 2)]),
    open_hh=RhythmPattern([Hit(Duration(2), Duration(i)) for i in range(2, 128, 4)]),
)

composition_to_midi(composition, "./media/output.mid")
```

`composition_to_midi` validates that all events fit inside the eight-bar arrangement. It writes one track per part, with simultaneous notes supported in note patterns.

## Minimal generation usage

```python
from src.trance_generator.midi import composition_to_midi
from src.helpers.project_root import PROJECT_ROOT
from src.trance_generator.configuration import PreCompositionParameters, PitchContourParameters, LeadRhythmParameters, LeadRhythmVariationParameters, CompositionParameters
from src.trance_generator.generate_precomposition import generate_precomposition
from src.trance_generator.generate_composition import generate_composition

precomposition_parameters = PreCompositionParameters(
    pitch_contour_parameters=PitchContourParameters(
        max_length=128,
        min_length=32,
        temperature=0.9,
        top_k=10,
    ),
    lead_rhythm_parameters=LeadRhythmParameters(
        bars=4,
        temperature=0.9,
        top_k=10,
    ),
)

composition_parameters = CompositionParameters(
    lead_rhythm_variation_parameters=LeadRhythmVariationParameters(
        probability=0.25,
        max_shift=1,
        max_duration_change=1,
    ),
    chord_inversions=True,
    minor_chord_probability=0.5,
)

precomposition = generate_precomposition(
    precomposition_parameters
)

composition = generate_composition(
    precomposition,
    composition_parameters,
)

composition_to_midi(composition, PROJECT_ROOT / "media/output.mid")
```
