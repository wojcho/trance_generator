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
