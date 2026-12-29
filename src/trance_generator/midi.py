"""MIDI serialization using Mido."""

from __future__ import annotations

from pathlib import Path

import mido

from .domain import Composition, Hit, Note, NotePattern, RhythmPattern


BPM = 140
TICKS_PER_BEAT = 480
TICKS_PER_SIXTEENTH = TICKS_PER_BEAT // 4
TOTAL_SIXTEENTHS = 128

# GM program numbers are zero-based in MIDI messages.
PROGRAM_SYNTH_BASS_1 = 38   # displayed as GM program 39
PROGRAM_LEAD_1_SQUARE = 80  # displayed as GM program 81
PROGRAM_PAD_1_NEW_AGE = 88  # displayed as GM program 89

SAMPLE_UNCHANGED_PITCH = 60

# Human-readable, one-based MIDI channel numbers, without usage of MIDI drum instruments.
TRACKS = (
    ("kick", 1, None, SAMPLE_UNCHANGED_PITCH),
    ("clap", 2, None, SAMPLE_UNCHANGED_PITCH),
    ("open_hh", 3, None, SAMPLE_UNCHANGED_PITCH),
    ("closed_hh", 4, None, SAMPLE_UNCHANGED_PITCH),
    ("bass", 5, PROGRAM_SYNTH_BASS_1, None),
    ("lead", 6, PROGRAM_LEAD_1_SQUARE, None),
    ("chords", 7, PROGRAM_PAD_1_NEW_AGE, None),
)


def _events_for_notes(pattern: NotePattern) -> list[tuple[int, int, int]]:
    events: list[tuple[int, int, int]] = []
    for note in pattern.notes:
        start = note.since_start.units * TICKS_PER_SIXTEENTH
        end = (note.since_start.units + note.duration.units) * TICKS_PER_SIXTEENTH
        events.append((start, 1, note.pitch.value))  # note-on
        events.append((end, 0, note.pitch.value))    # note-off
    return events


def _events_for_drums(pattern: RhythmPattern, drum_pitch: int) -> list[tuple[int, int, int]]:
    events: list[tuple[int, int, int]] = []
    for hit in pattern.hits:
        start = hit.since_start.units * TICKS_PER_SIXTEENTH
        end = (hit.since_start.units + hit.duration.units) * TICKS_PER_SIXTEENTH
        events.append((start, 1, drum_pitch))
        events.append((end, 0, drum_pitch))
    return events


def _make_track(
    name: str,
    channel_number: int,
    events: list[tuple[int, int, int]],
    program: int | None,
) -> mido.MidiTrack:
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name=name, time=0))

    channel = channel_number - 1
    if program is not None:
        track.append(mido.Message("program_change", channel=channel, program=program, time=0))

    # At equal timestamps, note-offs precede note-ons to avoid stuck/retriggered notes.
    events.sort(key=lambda event: (event[0], event[1]))
    previous_tick = 0

    for absolute_tick, is_on, pitch in events:
        delta = absolute_tick - previous_tick
        if delta < 0:
            raise ValueError("MIDI events are not in chronological order")
        if is_on:
            message = mido.Message(
                "note_on", channel=channel, note=pitch, velocity=100, time=delta
            )
        else:
            message = mido.Message(
                "note_off", channel=channel, note=pitch, velocity=0, time=delta
            )
        track.append(message)
        previous_tick = absolute_tick

    # Ensure each track spans the complete eight-bar arrangement.
    end_tick = TOTAL_SIXTEENTHS * TICKS_PER_SIXTEENTH
    if previous_tick < end_tick:
        track.append(mido.MetaMessage("end_of_track", time=end_tick - previous_tick))
    else:
        track.append(mido.MetaMessage("end_of_track", time=0))
    return track


def composition_to_midi(composition: Composition, output_path: str) -> None:
    """Write an eight-bar, 140 BPM, 4/4 composition to a multi-track MIDI file.

    Track/channel assignment follows the requested one-based channel numbers.
    Drums are kept on channels 1-4, rather than being moved to GM percussion channel 10.
    """
    composition.validate_eight_bars()

    midi_file = mido.MidiFile(type=1, ticks_per_beat=TICKS_PER_BEAT)

    tempo_track = mido.MidiTrack()
    tempo_track.append(mido.MetaMessage("track_name", name="Tempo and meter", time=0))
    tempo = mido.bpm2tempo(BPM)
    tempo_track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    tempo_track.append(
        mido.MetaMessage(
            "time_signature",
            numerator=4,
            denominator=4,
            clocks_per_click=24,
            notated_32nd_notes_per_beat=8,
            time=0,
        )
    )
    tempo_track.append(
        mido.MetaMessage(
            "end_of_track",
            time=TOTAL_SIXTEENTHS * TICKS_PER_SIXTEENTH,
        )
    )
    midi_file.tracks.append(tempo_track)

    for name, channel, program, drum_pitch in TRACKS:
        if name in ("kick", "clap", "open_hh", "closed_hh"):
            pattern = getattr(composition, name)
            events = _events_for_drums(pattern, drum_pitch)
        else:
            pattern = getattr(composition, name)
            events = _events_for_notes(pattern)
        midi_file.tracks.append(_make_track(name, channel, events, program))

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi_file.save(str(path))
