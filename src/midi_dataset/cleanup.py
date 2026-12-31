# Pitch contours:
# List/array of, for each position, the relative difference (movement) from last earlier sounded note, in in-scale degrees
# Unit/step is 1/16th note
# For example [0, 0, -1, 1] is:
# - beginning.
# - same pitch as earlier.
# - new note on that 1/16th is one in-scale degree below.
# - new note on that 1/16th is one in-scale degree up.

# Rhythms:
# We would represent rhythm as an array, using sixteenth-note units, where positive values are lenghts during which any note was sounded, negative values are lengths of rests
# Sounded notes which do not overlap should be represented separately, even if one starts immediately after the other ends
# For example [2, -1, 1, 4] is:
# - 2: a note is sounded for two sixteenth-note units.
# - -1: a rest lasting one sixteenth-note unit.
# - 1: a note is sounded for one unit.
# - 4: a note is sounded for four units.

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import pretty_midi
import json
from collections import Counter
from tqdm import tqdm


MIN_NOTES = 8


PITCH_NAMES = [
    "C", "C#", "D", "Eb", "E", "F",
    "F#", "G", "Ab", "A", "Bb", "B"
]

MAJOR_PROFILE = np.array([
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
    2.52, 5.19, 2.39, 3.66, 2.29, 2.88
])

MINOR_PROFILE = np.array([
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
    2.54, 4.75, 3.98, 2.69, 3.34, 3.17
])

# Provisional thresholds. Check these against a sample of your dataset.
MIN_KEY_CORRELATION = 0.15
MIN_KEY_MARGIN = 0.01


SAMPLES_PER_BEAT = 4


def make_sample_times(midi, samples_per_beat=SAMPLES_PER_BEAT):
    """
    Make a regular beat-relative sampling grid.

    Four samples per beat gives 16 samples per 4/4 bar.
    """
    beats = np.asarray(midi.get_beats(), dtype=float)

    if len(beats) >= 2:
        intervals = np.diff(beats)
        last_interval = float(np.median(intervals))

        # Add one final beat interval so the last beat is covered.
        extended_beats = np.append(
            beats,
            beats[-1] + last_interval
        )

        times = []

        for start, end in zip(
            extended_beats[:-1],
            extended_beats[1:]
        ):
            for j in range(samples_per_beat):
                fraction = j / samples_per_beat
                times.append(start + fraction * (end - start))

        return np.asarray(times)

    # Fallback for files where beat estimation fails.
    end_time = midi.get_end_time()

    if end_time <= 0:
        return np.array([])

    # Assume 120 BPM: four samples per beat = 0.125 seconds.
    step = 0.125

    return np.arange(0, end_time, step)


def get_frame_candidates(notes, sample_times):
    """
    Return the pitches sounding at each sample time.

    Each frame contains unique pitches, so simultaneous notes
    at the same pitch do not create duplicate states.
    """
    frames = []

    for time in sample_times:
        active = [
            note for note in notes
            if note.start <= time < note.end
        ]

        pitches = sorted(set(note.pitch for note in active))

        frames.append(pitches)

    return frames


def transition_cost(previous_pitch, current_pitch):
    """
    Cost of moving from one pitch to another.

    Small movements are preferred, but larger melodic leaps
    remain possible.
    """
    if previous_pitch is None and current_pitch is None:
        return 0.0

    if previous_pitch is None or current_pitch is None:
        return 1.5

    distance = abs(current_pitch - previous_pitch)

    cost = 0.08 * distance

    # Additional penalty for unusually large leaps.
    if distance > 7:
        cost += 0.08 * (distance - 7)

    return cost


def viterbi_pitch_path(notes, sample_times):
    """
    Find the most plausible monophonic pitch path through
    a sequence of potentially polyphonic frames.
    """
    frames = get_frame_candidates(notes, sample_times)

    if not frames:
        return []

    all_pitches = [
        note.pitch for note in notes
    ]

    if not all_pitches:
        return []

    median_pitch = float(np.median(all_pitches))

    # Include None as a rest state.
    states = [
        [None] + pitches
        for pitches in frames
    ]

    costs = []
    backpointers = []

    # Initialize first frame.
    first_costs = {}

    for pitch in states[0]:
        if pitch is None:
            first_costs[pitch] = 1.0
        else:
            # Very weak preference for higher notes.
            register_cost = -0.015 * (pitch - median_pitch)
            first_costs[pitch] = register_cost

    costs.append(first_costs)
    backpointers.append({})

    # Dynamic programming.
    for frame_index in range(1, len(states)):
        current_costs = {}
        current_backpointers = {}

        for current_pitch in states[frame_index]:
            best_cost = float("inf")
            best_previous = None

            if current_pitch is None:
                emission_cost = 1.0
            else:
                register_cost = (
                    -0.015 * (current_pitch - median_pitch)
                )
                emission_cost = register_cost

            for previous_pitch, previous_cost in costs[-1].items():
                candidate_cost = (
                    previous_cost
                    + transition_cost(
                        previous_pitch,
                        current_pitch
                    )
                    + emission_cost
                )

                if candidate_cost < best_cost:
                    best_cost = candidate_cost
                    best_previous = previous_pitch

            current_costs[current_pitch] = best_cost
            current_backpointers[current_pitch] = best_previous

        costs.append(current_costs)
        backpointers.append(current_backpointers)

    # Find the best final state.
    final_pitch = min(
        costs[-1],
        key=costs[-1].get
    )

    # Backtrack.
    path = [final_pitch]

    for frame_index in range(len(states) - 1, 0, -1):
        previous_pitch = backpointers[frame_index][path[-1]]
        path.append(previous_pitch)

    path.reverse()

    # Fill short rests by interpolation.
    valid_indices = [
        i for i, pitch in enumerate(path)
        if pitch is not None
    ]

    if not valid_indices:
        return []

    valid_pitches = [
        path[i] for i in valid_indices
    ]

    filled = np.interp(
        np.arange(len(path)),
        valid_indices,
        valid_pitches
    )

    return np.rint(filled).astype(int).tolist()

def trim_notes(notes):
    """
    Remove leading silence by shifting the first note to time zero.
    Preserve all rests and note spacing.
    """
    valid_notes = [
        n for n in notes
        if n.end > n.start
    ]

    if not valid_notes:
        return [], 0.0

    offset = min(n.start for n in valid_notes)

    trimmed = [
        pretty_midi.Note(
            velocity=n.velocity,
            pitch=n.pitch,
            start=n.start - offset,
            end=n.end - offset
        )
        for n in valid_notes
    ]

    return trimmed, float(offset)


def detect_key(midi):
    """
    Detect one of the 12 major or 12 minor keys.

    Uses all non-drum tracks. If the best match is not convincing,
    returns 'other' but preserves the best candidate for inspection.
    """

    # Prefer an explicit key signature when the MIDI contains one.
    if midi.key_signature_changes:
        key_signature = midi.key_signature_changes[0]
        key_number = key_signature.key_number

        key_name = pretty_midi.key_number_to_key_name(key_number)
        tonic_name, mode = key_name.rsplit(" ", 1)

        tonic = key_number % 12

        if mode == "major":
            intervals = [0, 2, 4, 5, 7, 9, 11]
        else:
            intervals = [0, 2, 3, 5, 7, 8, 10]

        scale_pcs = sorted(
            (tonic + interval) % 12
            for interval in intervals
        )

        return {
            "key": tonic_name,
            "mode": mode,
            "scale": key_name,
            "key_candidate": key_name,
            "key_confidence": None,
            "key_margin": None,
            "scale_pitch_classes": ",".join(
                str(pc) for pc in scale_pcs
            ),
            "scale_note_count": sum(
                len(i.notes)
                for i in midi.instruments
                if not i.is_drum
            ),
            "key_source": "midi_signature",
        }

    combined_profile = np.zeros(12, dtype=float)
    total_weight = 0.0
    total_notes = 0

    for instrument in midi.instruments:
        if instrument.is_drum:
            continue

        pitches = [
            note.pitch
            for note in instrument.notes
            if note.end > note.start
        ]

        if len(pitches) < MIN_NOTES:
            continue

        chroma = np.zeros(12, dtype=float)

        for pitch in pitches:
            chroma[pitch % 12] += 1.0

        # Normalize each track before combining it.
        chroma /= chroma.sum()

        # Larger tracks count more, but not in direct proportion
        # to their note count.
        weight = np.sqrt(len(pitches))

        combined_profile += chroma * weight
        total_weight += weight
        total_notes += len(pitches)

    if total_weight == 0:
        return {
            "key": "other",
            "mode": "other",
            "scale": "other",
            "key_candidate": None,
            "key_confidence": 0.0,
            "key_margin": 0.0,
            "scale_pitch_classes": None,
            "scale_note_count": 0,
            "key_source": "detected",
        }

    chroma = combined_profile / total_weight

    # A constant pitch-class profile has no useful tonal information.
    if np.std(chroma) < 1e-8:
        return {
            "key": "other",
            "mode": "other",
            "scale": "other",
            "key_candidate": None,
            "key_confidence": 0.0,
            "key_margin": 0.0,
            "scale_pitch_classes": None,
            "scale_note_count": total_notes,
            "key_source": "detected",
        }

    chroma_centered = chroma - chroma.mean()
    candidates = []

    for tonic in range(12):
        for mode, base_profile in (
            ("major", MAJOR_PROFILE),
            ("minor", MINOR_PROFILE),
        ):
            profile = np.roll(base_profile, tonic)
            profile_centered = profile - profile.mean()

            correlation = np.dot(
                chroma_centered,
                profile_centered
            ) / (
                np.linalg.norm(chroma_centered)
                * np.linalg.norm(profile_centered)
            )

            candidates.append({
                "tonic": tonic,
                "mode": mode,
                "correlation": float(correlation),
            })

    candidates.sort(
        key=lambda x: x["correlation"],
        reverse=True
    )

    best = candidates[0]
    second = candidates[1]

    confidence = best["correlation"]
    margin = confidence - second["correlation"]

    tonic_name = PITCH_NAMES[best["tonic"]]
    candidate_name = f"{tonic_name} {best['mode']}"

    # Don't force ambiguous or weak matches into a major/minor key.
    if (
        confidence < MIN_KEY_CORRELATION
        or margin < MIN_KEY_MARGIN
    ):
        return {
            "key": "other",
            "mode": "other",
            "scale": "other",
            "key_candidate": candidate_name,
            "key_confidence": confidence,
            "key_margin": margin,
            "scale_pitch_classes": None,
            "scale_note_count": total_notes,
            "key_source": "detected",
        }

    if best["mode"] == "major":
        intervals = [0, 2, 4, 5, 7, 9, 11]
    else:
        intervals = [0, 2, 3, 5, 7, 8, 10]

    scale_pcs = sorted(
        (best["tonic"] + interval) % 12
        for interval in intervals
    )

    return {
        "key": tonic_name,
        "mode": best["mode"],
        "scale": candidate_name,
        "key_candidate": candidate_name,
        "key_confidence": confidence,
        "key_margin": margin,
        "scale_pitch_classes": ",".join(
            str(pc) for pc in scale_pcs
        ),
        "scale_note_count": total_notes,
        "key_source": "detected",
    }

def polyphony_features(notes):
    """
    Calculate the fraction of active time spent with
    exactly one note or multiple simultaneous notes.
    """
    events = []

    for note in notes:
        if note.end <= note.start:
            continue

        events.append((note.start, 1))
        events.append((note.end, -1))

    if not events:
        return 0.0, 0.0, 0.0

    events.sort(key=lambda x: (x[0], x[1]))

    active = 0
    single_time = 0.0
    multiple_time = 0.0
    active_time = 0.0

    previous_time = events[0][0]
    i = 0

    while i < len(events):
        current_time = events[i][0]
        dt = current_time - previous_time

        if active == 1:
            single_time += dt
            active_time += dt
        elif active > 1:
            multiple_time += dt
            active_time += dt

        # Process all events at this timestamp.
        while i < len(events) and events[i][0] == current_time:
            active += events[i][1]
            i += 1

        previous_time = current_time

    if active_time == 0:
        return 0.0, 0.0, 0.0

    return (
        single_time / active_time,
        multiple_time / active_time,
        active_time
    )


def onset_features(notes):
    """
    Measure how often note onsets occur independently
    versus simultaneously with other notes.
    """
    if not notes:
        return 0.0

    starts = sorted(note.start for note in notes)

    groups = []
    tolerance = 0.015

    for start in starts:
        if not groups or start - groups[-1][-1] > tolerance:
            groups.append([start])
        else:
            groups[-1].append(start)

    if not groups:
        return 0.0

    independent = sum(len(g) == 1 for g in groups)

    return independent / len(groups)



def bass_features(pitches):
    pitches = np.asarray(pitches)

    if len(pitches) < 2:
        return {
            "low_note_ratio": 0.0,
            "octave_jump_ratio": 0.0,
            "low_pitch_recurrence": 0.0,
        }

    # How much of the track occupies bass registers.
    low_note_ratio = np.mean(pitches < 55)

    # Detect octave-like transitions.
    intervals = np.abs(np.diff(pitches))

    octave_jump_ratio = np.mean(
        np.abs(intervals - 12) <= 2
    )

    # Recurrence of low notes.
    low_notes = pitches[pitches < 55]

    if len(low_notes):
        _, counts = np.unique(
            low_notes,
            return_counts=True
        )

        low_pitch_recurrence = (
            counts.max() / len(low_notes)
        )
    else:
        low_pitch_recurrence = 0.0

    return {
        "low_note_ratio": float(low_note_ratio),
        "octave_jump_ratio": float(octave_jump_ratio),
        "low_pitch_recurrence": float(low_pitch_recurrence),
    }


def classify_track(instrument):
    if instrument.is_drum:
        return None

    notes, trim_offset = trim_notes(instrument.notes)

    if len(notes) < MIN_NOTES:
        return None

    pitches = np.array([n.pitch for n in notes])
    starts = np.array([n.start for n in notes])
    ends = np.array([n.end for n in notes])

    order = np.argsort(starts)
    pitches_sorted = pitches[order]

    pitch_range = int(pitches.max() - pitches.min())
    median_pitch = float(np.median(pitches))

    intervals = np.abs(np.diff(pitches_sorted))

    median_movement = (
        float(np.median(intervals))
        if len(intervals) else 0.0
    )

    single_ratio, multiple_ratio, active_time = (
        polyphony_features(notes)
    )

    independent_onsets = onset_features(notes)

    duration = max(ends) - min(starts)
    note_density = len(notes) / max(duration, 0.001)

    # Feature normalization.
    range_score = min(pitch_range / 24.0, 1.0)

    movement_score = min(median_movement / 5.0, 1.0)

    density_score = min(
        np.log1p(note_density) / np.log1p(5.0),
        1.0
    )

    # Soft preference for typical lead registers.
    # This is deliberately weak.
    register_score = np.exp(
        -((median_pitch - 69.0) / 30.0) ** 2
    )

    # Score for bass exclusion.
    bass = bass_features(pitches_sorted)
    bass_score = (
        0.40 * bass["low_note_ratio"] +
        0.30 * bass["octave_jump_ratio"] +
        0.30 * bass["low_pitch_recurrence"]
    )

    # Weighted lead-likelihood score.
    score = (
        0.30 * single_ratio +
        0.20 * (1.0 - multiple_ratio) +
        0.15 * independent_onsets +
        0.12 * range_score +
        0.10 * movement_score +
        0.08 * density_score +
        0.05 * register_score
    )

    # Bass exclusion.
    lead_score = score * (1.0 - 0.65 * bass_score)

    return {
        "note_count": len(notes),
        "pitch_min": int(pitches.min()),
        "pitch_max": int(pitches.max()),
        "pitch_range": pitch_range,
        "median_pitch": median_pitch,
        "median_movement": median_movement,
        "monophonic_ratio": single_ratio,
        "polyphonic_ratio": multiple_ratio,
        "independent_onsets": independent_onsets,
        "note_density": note_density,
        **bass,
        "bass_score": float(bass_score),
        "lead_score": float(lead_score),
        "trim_offset": trim_offset,
        "trimmed_duration": (
            max(n.end for n in notes) - min(n.start for n in notes)
        ),
        "gm_bass_program": 32 <= instrument.program <= 39,
    }


def analyze_midi(path) -> tuple[list[dict], str | None, dict | None]:
    try:
        midi = pretty_midi.PrettyMIDI(str(path))
    except Exception as exc:
        # MIDI loading error
        return [], str(exc), None

    # Reject non-4/4 files for this project.
    if any(
        ts.numerator != 4 or ts.denominator != 4
        for ts in midi.time_signature_changes
    ):
        return [], "non_4_4", None

    key_features = detect_key(midi)

    # Reject files with an unsuitable key classification.
    if should_drop_key(key_features):
        return [], "unsuitable_key", key_features

    results = []

    for index, instrument in enumerate(midi.instruments):
        features = classify_track(instrument)

        if features is None:
            continue

        # Reject unwanted instrument types
        if should_drop_instrument(instrument, features):
            continue

        # Extract the pitch contour
        contour = extract_pitch_contour(
            instrument,
            midi,
            key_features
        )

        # Reject empty or flat contours
        if is_flat_contour(contour):
            continue

        results.append({
            "file": str(path),
            "track_index": index,
            "track_name": instrument.name,
            "program": instrument.program,
            "instrument": pretty_midi.program_to_instrument_name(
                instrument.program
            ),
            "is_drum": instrument.is_drum,
            **key_features,
            **features,
            "pitch_contour": contour,
            "rhythm": extract_rhythm(instrument, midi),
        })

    # Rank tracks within each MIDI file.
    results.sort(
        key=lambda x: x["lead_score"],
        reverse=True
    )

    for rank, result in enumerate(results, start=1):
        result["rank_in_file"] = rank

    return results, None, key_features


SAMPLES_PER_BEAT = 4


def make_sample_times(midi, samples_per_beat=SAMPLES_PER_BEAT):
    """
    Make a regular beat-relative sampling grid.

    Four samples per beat gives 16 samples per 4/4 bar.
    """
    beats = np.asarray(midi.get_beats(), dtype=float)

    if len(beats) >= 2:
        intervals = np.diff(beats)
        last_interval = float(np.median(intervals))

        # Add one final beat interval so the last beat is covered.
        extended_beats = np.append(
            beats,
            beats[-1] + last_interval
        )

        times = []

        for start, end in zip(
            extended_beats[:-1],
            extended_beats[1:]
        ):
            for j in range(samples_per_beat):
                fraction = j / samples_per_beat
                times.append(start + fraction * (end - start))

        return np.asarray(times)

    # Fallback for files where beat estimation fails.
    end_time = midi.get_end_time()

    if end_time <= 0:
        return np.array([])

    # Assume 120 BPM: four samples per beat = 0.125 seconds.
    step = 0.125

    return np.arange(0, end_time, step)


def get_frame_candidates(notes, sample_times):
    """
    Return the pitches sounding at each sample time.

    Each frame contains unique pitches, so simultaneous notes
    at the same pitch do not create duplicate states.
    """
    frames = []

    for time in sample_times:
        active = [
            note for note in notes
            if note.start <= time < note.end
        ]

        pitches = sorted(set(note.pitch for note in active))

        frames.append(pitches)

    return frames


def transition_cost(previous_pitch, current_pitch):
    """
    Cost of moving from one pitch to another.

    Small movements are preferred, but larger melodic leaps
    remain possible.
    """
    if previous_pitch is None and current_pitch is None:
        return 0.0

    if previous_pitch is None or current_pitch is None:
        return 1.5

    distance = abs(current_pitch - previous_pitch)

    cost = 0.08 * distance

    # Additional penalty for unusually large leaps.
    if distance > 7:
        cost += 0.08 * (distance - 7)

    return cost


def viterbi_pitch_path(notes, sample_times):
    """
    Find the most plausible monophonic pitch path through
    a sequence of potentially polyphonic frames.
    """
    frames = get_frame_candidates(notes, sample_times)

    if not frames:
        return []

    all_pitches = [
        note.pitch for note in notes
    ]

    if not all_pitches:
        return []

    median_pitch = float(np.median(all_pitches))

    # Include None as a rest state.
    states = [
        [None] + pitches
        for pitches in frames
    ]

    costs = []
    backpointers = []

    # Initialize first frame.
    first_costs = {}

    for pitch in states[0]:
        if pitch is None:
            first_costs[pitch] = 1.0
        else:
            # Very weak preference for higher notes.
            register_cost = -0.015 * (pitch - median_pitch)
            first_costs[pitch] = register_cost

    costs.append(first_costs)
    backpointers.append({})

    # Dynamic programming.
    for frame_index in range(1, len(states)):
        current_costs = {}
        current_backpointers = {}

        for current_pitch in states[frame_index]:
            best_cost = float("inf")
            best_previous = None

            if current_pitch is None:
                emission_cost = 1.0
            else:
                register_cost = (
                    -0.015 * (current_pitch - median_pitch)
                )
                emission_cost = register_cost

            for previous_pitch, previous_cost in costs[-1].items():
                candidate_cost = (
                    previous_cost
                    + transition_cost(
                        previous_pitch,
                        current_pitch
                    )
                    + emission_cost
                )

                if candidate_cost < best_cost:
                    best_cost = candidate_cost
                    best_previous = previous_pitch

            current_costs[current_pitch] = best_cost
            current_backpointers[current_pitch] = best_previous

        costs.append(current_costs)
        backpointers.append(current_backpointers)

    # Find the best final state.
    final_pitch = min(
        costs[-1],
        key=costs[-1].get
    )

    # Backtrack.
    path = [final_pitch]

    for frame_index in range(len(states) - 1, 0, -1):
        previous_pitch = backpointers[frame_index][path[-1]]
        path.append(previous_pitch)

    path.reverse()

    # Fill short rests by interpolation.
    valid_indices = [
        i for i, pitch in enumerate(path)
        if pitch is not None
    ]

    if not valid_indices:
        return []

    valid_pitches = [
        path[i] for i in valid_indices
    ]

    filled = np.interp(
        np.arange(len(path)),
        valid_indices,
        valid_pitches
    )

    return np.rint(filled).astype(int).tolist()


NOTE_TO_PC = {
    "C": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11,
}


def get_scale_definition(key_features):
    """
    Return tonic pitch class and ordered scale intervals.

    If the key is ambiguous but a major/minor candidate exists,
    use that candidate's pitch collection.
    """
    scale_name = key_features.get("scale", "other")

    if scale_name == "other":
        scale_name = key_features.get("key_candidate")

    if not scale_name:
        return None

    parts = scale_name.rsplit(" ", 1)

    if len(parts) != 2:
        return None

    tonic_name, mode = parts

    if tonic_name not in NOTE_TO_PC:
        return None

    if mode == "major":
        intervals = [0, 2, 4, 5, 7, 9, 11]
    elif mode == "minor":
        intervals = [0, 2, 3, 5, 7, 8, 10]
    else:
        return None

    return NOTE_TO_PC[tonic_name], intervals


def pitch_to_scale_degree(pitch, tonic, intervals):
    """
    Convert a MIDI pitch to its nearest scale degree.

    Scale degrees are numbered continuously across octaves.
    Chromatic notes are mapped to their nearest scale note.
    Ties are resolved toward the lower pitch.
    """
    relative_pitch = pitch - tonic
    octave = relative_pitch // 12

    candidates = []

    for octave_offset in range(octave - 1, octave + 2):
        for degree_index, interval in enumerate(intervals):
            candidate_pitch = (
                tonic + octave_offset * 12 + interval
            )

            degree = octave_offset * 7 + degree_index

            distance = abs(pitch - candidate_pitch)

            candidates.append((
                distance,
                candidate_pitch,
                degree
            ))

    best = min(candidates, key=lambda x: (x[0], x[1]))

    return best[2]


def extract_pitch_contour(instrument, midi, key_features):
    """
    Extract a fixed-rate pitch contour from one track.

    Output is an integer array of scale-degree differences.
    """
    notes = [
        note for note in instrument.notes
        if note.end > note.start
    ]

    if len(notes) < MIN_NOTES:
        return None

    scale = get_scale_definition(key_features)

    if scale is None:
        return None

    tonic, intervals = scale

    sample_times = make_sample_times(midi)

    if len(sample_times) == 0:
        return None

    # Restrict sampling to this track's active time range.
    first_note = min(note.start for note in notes)
    last_note = max(note.end for note in notes)

    sample_times = sample_times[
        (sample_times >= first_note)
        & (sample_times < last_note)
    ]

    if len(sample_times) < 2:
        return None

    pitches = viterbi_pitch_path(notes, sample_times)

    if len(pitches) < 2:
        return None

    degrees = [
        pitch_to_scale_degree(pitch, tonic, intervals)
        for pitch in pitches
    ]

    contour = np.diff(degrees)

    return contour.astype(int).tolist()


def extract_rhythm(instrument, midi):
    """    Extract note/rest durations from the original MIDI note boundaries.

    Durations are expressed in sixteenth-note units. Overlapping notes
    form one continuous sounded interval, while adjacent non-overlapping
    notes remain separate positive entries.
    """
    notes = [
        note for note in instrument.notes
        if note.end > note.start
    ]

    if not notes:
        return []

    # Use the MIDI beat positions so tempo changes are reflected in the
    # conversion. If beat estimation is unavailable, fall back to the
    # file's estimated tempo (and finally 120 BPM).
    beats = np.asarray(midi.get_beats(), dtype=float)

    if len(beats) >= 2:
        beat_intervals = np.diff(beats)
        fallback_interval = float(np.median(beat_intervals))

        if fallback_interval <= 0:
            fallback_interval = 0.5

        def beat_position(time):
            if time < beats[0]:
                return (time - beats[0]) / fallback_interval
            if time > beats[-1]:
                return (len(beats) - 1) + (time - beats[-1]) / fallback_interval
            return float(np.interp(
                time,
                beats,
                np.arange(len(beats), dtype=float)
            ))
    else:
        try:
            tempo = float(midi.estimate_tempo())
            if not np.isfinite(tempo) or tempo <= 0:
                tempo = 120.0
        except Exception:
            tempo = 120.0

        seconds_per_beat = 60.0 / tempo

        def beat_position(time):
            return time / seconds_per_beat

    first_start = min(note.start for note in notes)

    # Convert each original note boundary to the nearest sixteenth unit.
    intervals = []
    for note in notes:
        start_unit = int(round(
            (beat_position(note.start) - beat_position(first_start)) * 4
        ))
        end_unit = int(round(
            (beat_position(note.end) - beat_position(first_start)) * 4
        ))

        if end_unit > start_unit:
            intervals.append((start_unit, end_unit))

    if not intervals:
        return []

    intervals.sort(key=lambda interval: (interval[0], interval[1]))

    # Merge only actual overlaps. Equality means the notes are adjacent,
    # so those intervals must remain separate.
    merged = []
    for start_unit, end_unit in intervals:
        if merged and start_unit < merged[-1][1]:
            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], end_unit)
            )
        else:
            merged.append((start_unit, end_unit))

    rhythm = []
    previous_end = 0

    for start_unit, end_unit in merged:
        if start_unit > previous_end:
            rhythm.append(-(start_unit - previous_end))

        rhythm.append(end_unit - start_unit)
        previous_end = end_unit

    return rhythm


def should_drop_instrument(instrument, features):
    program = instrument.program
    program_name = pretty_midi.program_to_instrument_name(program).lower()

    # Exclude all bass programs
    if features.get("gm_bass_program", False):
        return True

    # Exclude MIDI drum tracks
    if instrument.is_drum:
        return True

    # Exclude GM percussion instruments, including steel and synth drums
    if 112 <= program <= 119:
        return True

    # Exclude synth pads
    if 88 <= program <= 95:
        return True

    # Extra protection for instruments whose names identify them as drums
    if "drum" in program_name:
        return True

    return False

def should_drop_key(key_features):
    fields = ["mode", "scale", "key_candidate"]

    for field in fields:
        value = key_features.get(field)

        if isinstance(value, str) and value.strip().lower() == "other":
            return True

    return False

def is_flat_contour(contour):
    if contour is None or len(contour) < 2:
        return True

    return all(value == 0 for value in contour)

BAR_SAMPLES_AMOUNT = 16

def bar_has_movement(bar):
    return any(value != 0 for value in bar)

def trim_contour_to_motif(contour, bar_size):
    """
    Trim a pitch contour to its longest contiguous run of
    bars containing at least one nonzero pitch difference.

    Leading and trailing all-zero bars are discarded.
    Internal all-zero bars break a run.
    """
    if not contour:
        return []

    bars = [
        contour[i:i + bar_size]
        for i in range(0, len(contour), bar_size)
    ]

    # Remove leading and trailing silent bars.
    first = 0
    while first < len(bars) and not bar_has_movement(bars[first]):
        first += 1

    last = len(bars)
    while last > first and not bar_has_movement(bars[last - 1]):
        last -= 1

    bars = bars[first:last]

    if not bars:
        return []

    # Find the longest contiguous run of non-silent bars.
    best_start = 0
    best_end = 0
    run_start = None

    for i, bar in enumerate(bars):
        if bar_has_movement(bar):
            if run_start is None:
                run_start = i
        else:
            if run_start is not None:
                if i - run_start > best_end - best_start:
                    best_start, best_end = run_start, i
                run_start = None

    # Handle a run that reaches the end.
    if run_start is not None:
        if len(bars) - run_start > best_end - best_start:
            best_start, best_end = run_start, len(bars)

    return [
        value
        for bar in bars[best_start:best_end]
        for value in bar
    ]

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("input_dir")
    parser.add_argument(
        "--output",
        default="track_classification.csv"
    )
    parser.add_argument(
        "--contours-output",
        default="pitch_contours.jsonl"
    )
    parser.add_argument(
        "--rhythms-output",
        default="lead_rhythm_contents.jsonl"
    )
    parser.add_argument(
        "--scales-output",
        default="scale_statistics.csv"
    )

    args = parser.parse_args()

    root = Path(args.input_dir)

    files = list(root.rglob("*"))

    files = [
        p for p in files
        if p.is_file()
        and p.suffix.lower() in (".mid", ".midi")
    ]

    all_results = []
    errors = []

    scale_counts = Counter()

    for path in tqdm(files, desc="Analyzing MIDI"):
        results, error, key_features = analyze_midi(path)

        all_results.extend(results)

        if key_features is not None:
            scale = key_features.get("scale", "other")
            scale_counts[scale] += 1

        if error:
            errors.append({
                "file": str(path),
                "error": error
            })

    # Keep the existing CSV schema unchanged; rhythm is exported separately.
    df = pd.DataFrame([
        {key: value for key, value in result.items() if key != "rhythm"}
        for result in all_results
    ])

    if not df.empty:
        df.sort_values(
            ["file", "lead_score"],
            ascending=[True, False],
            inplace=True
        )

        df.to_csv(args.output, index=False)

    if errors:
        pd.DataFrame(errors).to_csv(
            "midi_errors.csv",
            index=False
        )

    print(f"\nMIDI files found: {len(files)}")
    print(f"Candidate tracks: {len(all_results)}")
    print(f"Errors / rejected files: {len(errors)}")
    print(f"Report: {args.output}")

    contour_records = []

    for result in all_results:
        contour = result.get("pitch_contour")

        if contour is None or len(contour) < 2:
            continue
        
        contour = trim_contour_to_motif(contour, BAR_SAMPLES_AMOUNT)

        contour_records.append({
            "file": result["file"],
            "track_index": result["track_index"],
            "contour": contour,
        })

    with open(args.contours_output, "w", encoding="utf-8") as f:
        for record in contour_records:
            f.write(json.dumps(record) + "\n")
    
    print(f"Contours: {args.contours_output}")

    rhythm_records = []

    for result in all_results:
        rhythm = result.get("rhythm")

        if not rhythm:
            continue

        rhythm_records.append({
            "file": result["file"],
            "track_index": result["track_index"],
            "rhythm": rhythm,
        })

    with open(args.rhythms_output, "w", encoding="utf-8") as f:
        for record in rhythm_records:
            f.write(json.dumps(record) + "\n")

    print(f"Rhythms: {args.rhythms_output}")

    scale_statistics = []

    for scale, count in scale_counts.items():
        scale_statistics.append({
            "scale": scale,
            "occurrences": count
        })

    scale_df = pd.DataFrame(scale_statistics)

    if not scale_df.empty:
        scale_df.sort_values(
            ["occurrences", "scale"],
            ascending=[False, True],
            inplace=True
        )

        scale_df.to_csv(
            args.scales_output,
            index=False
        )
    
    print(f"Scale counts: {args.scales_output}")


if __name__ == "__main__":
    main()
