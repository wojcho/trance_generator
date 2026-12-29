import mido

from trance_generator.domain import (
    AbsolutePitch, Composition, Duration, Hit, Note, NotePattern, RhythmPattern,
)
from trance_generator.midi import composition_to_midi


def make_composition():
    def note(pitch, start, duration):
        return Note(Duration(duration), Duration(start), AbsolutePitch(pitch))

    def rhythm(starts, duration=1):
        return RhythmPattern([Hit(Duration(duration), Duration(start)) for start in starts])

    return Composition(
        chords=NotePattern([note(48, 0, 64), note(52, 0, 64), note(55, 0, 64)]),
        lead=NotePattern([note(72, 0, 4), note(74, 4, 4)]),
        bass=NotePattern([note(36, 0, 4)]),
        kick=rhythm(range(0, 128, 4)),
        clap=rhythm(range(2, 128, 4)),
        closed_hh=rhythm(range(0, 128, 2)),
        open_hh=rhythm(range(2, 128, 4)),
    )


def test_export_has_expected_tracks_tempo_and_channels(tmp_path):
    output = tmp_path / "test.mid"
    composition_to_midi(make_composition(), str(output))

    midi = mido.MidiFile(output)
    assert midi.type == 1
    assert midi.ticks_per_beat == 480
    assert len(midi.tracks) == 8

    tempo_messages = [
        msg for track in midi.tracks for msg in track
        if msg.type == "set_tempo"
    ]
    assert len(tempo_messages) == 1
    assert abs(mido.tempo2bpm(tempo_messages[0].tempo) - 140) < 0.001

    kick_track = next(track for track in midi.tracks if any(
        msg.type == "track_name" and msg.name == "kick" for msg in track
    ))
    kick_notes = [msg for msg in kick_track if msg.type == "note_on"]
    assert kick_notes[0].channel == 0  # MIDI channel 1
    assert kick_notes[0].note == 36

    bass_track = next(track for track in midi.tracks if any(
        msg.type == "track_name" and msg.name == "bass" for msg in track
    ))
    program = next(msg for msg in bass_track if msg.type == "program_change")
    assert program.channel == 4  # MIDI channel 5
    assert program.program == 38  # GM Synth Bass 1, zero-based


def test_export_creates_parent_directories(tmp_path):
    output = tmp_path / "nested" / "folder" / "test.mid"
    composition_to_midi(make_composition(), str(output))
    assert output.exists()
