from .domain import RhythmPattern, Hit, Duration, AbsolutePitch, Note, NotePattern, Composition, ScaledRelativePitch, BARS, SIXTEENTHS_PER_BAR

def generate_drums() -> tuple[
    RhythmPattern,
    RhythmPattern,
    RhythmPattern,
    RhythmPattern,
]:

    kick = RhythmPattern([
        Hit(Duration(2), Duration(i))
        for i in range(0, 128, 4)
    ])

    clap = RhythmPattern([
        Hit(Duration(2), Duration(i))
        for i in range(4, 128, 8)
    ])

    closed_hh = RhythmPattern([
        Hit(Duration(2), Duration(i))
        for i in range(0, 128, 2)
    ])

    open_hh = RhythmPattern([
        Hit(Duration(2), Duration(i))
        for i in range(2, 128, 4)
    ])

    return kick, clap, closed_hh, open_hh


def resolve_contour(
    scale: Scale,
    contour: PitchContour,
    initial_degree: int = 0,
) -> list[AbsolutePitch]:

    pitches: list[AbsolutePitch] = []
    current_degree = initial_degree

    for movement in contour.values:
        current_degree += movement.degree

        pitches.append(
            scale.pitch_for_degree(
                ScaledRelativePitch(current_degree)
            )
        )

    return pitches


def contour_pitch_at(
    pitches: list[AbsolutePitch],
    position: int,
    sampling_interval: int,
) -> AbsolutePitch:

    index = min(
        position // sampling_interval,
        len(pitches) - 1,
    )

    return pitches[index]

import random


def vary_rhythm(
    rhythm: RhythmPattern,
    parameters: RhythmVariationParameters,
) -> RhythmPattern:

    hits: list[Hit] = []

    for hit in rhythm.hits:

        position = hit.since_start.units
        duration = hit.duration.units

        if random.random() < parameters.probability:
            position += random.randint(
                -parameters.max_shift,
                parameters.max_shift,
            )

        if random.random() < parameters.probability:
            duration += random.randint(
                -parameters.max_duration_change,
                parameters.max_duration_change,
            )

        position = max(0, position)
        duration = max(1, duration)

        if position + duration > SIXTEENTHS_PER_BAR:
            duration = SIXTEENTHS_PER_BAR - position

        if duration > 0:
            hits.append(
                Hit(
                    duration=Duration(duration),
                    since_start=Duration(position),
                )
            )

    hits.sort(key=lambda hit: hit.since_start.units)

    # Resolve overlaps by discarding conflicting hits.
    result: list[Hit] = []
    previous_end = 0

    for hit in hits:
        start = hit.since_start.units

        if start < previous_end:
            continue

        result.append(hit)
        previous_end = start + hit.duration.units

    return RhythmPattern(hits=result)

def generate_lead(
    scale: Scale,
    contour: PitchContour,
    initial_rhythm: RhythmPattern,
    parameters: RhythmVariationParameters,
) -> NotePattern:

    pitches = resolve_contour(scale, contour)

    if not pitches:
        raise ValueError("Pitch contour cannot be empty")

    notes: list[Note] = []

    for bar in range(BARS):

        rhythm = vary_rhythm(
            initial_rhythm,
            parameters,
        )

        bar_offset = bar * SIXTEENTHS_PER_BAR

        for hit in rhythm.hits:

            position = (
                bar_offset + hit.since_start.units
            )

            pitch = contour_pitch_at(
                pitches,
                position,
                contour.sampling_interval.units,
            )

            notes.append(
                Note(
                    duration=hit.duration,
                    since_start=Duration(position),
                    pitch=pitch,
                )
            )

    return NotePattern(notes=notes)

def generate_bass(
    scale: Scale,
    contour: PitchContour,
    initial_rhythm: RhythmPattern,
) -> NotePattern:

    pitches = resolve_contour(scale, contour)

    if not pitches:
        raise ValueError("Pitch contour cannot be empty")

    notes: list[Note] = []

    for bar in range(BARS):

        bar_offset = bar * SIXTEENTHS_PER_BAR

        for hit in initial_rhythm.hits:

            position = (
                bar_offset + hit.since_start.units
            )

            pitch = contour_pitch_at(
                pitches,
                position,
                contour.sampling_interval.units,
            )

            notes.append(
                Note(
                    duration=hit.duration,
                    since_start=Duration(position),
                    pitch=pitch,
                )
            )

    return NotePattern(notes=notes)

def generate_triad(
    root: AbsolutePitch,
    minor: bool,
    inversion: int,
) -> list[AbsolutePitch]:

    intervals = (
        (0, 3, 7)
        if minor
        else (0, 4, 7)
    )

    pitches = [
        root.value + interval
        for interval in intervals
    ]

    inversion %= 3

    for _ in range(inversion):
        pitches[0] += 12
        pitches.sort()

    return [
        AbsolutePitch(pitch)
        for pitch in pitches
    ]

def generate_chords(
    scale: Scale,
    contour: PitchContour,
    parameters: CompositionParameters,
) -> NotePattern:

    pitches = resolve_contour(scale, contour)

    if not pitches:
        raise ValueError("Pitch contour cannot be empty")

    notes: list[Note] = []

    for bar in range(BARS):

        position = bar * SIXTEENTHS_PER_BAR

        root = contour_pitch_at(
            pitches,
            position,
            contour.sampling_interval.units,
        )

        minor = (
            random.random()
            < parameters.minor_chord_probability
        )

        inversion = (
            random.randint(0, 2)
            if parameters.chord_inversions
            else 0
        )

        chord_pitches = generate_triad(
            root,
            minor,
            inversion,
        )

        for pitch in chord_pitches:
            notes.append(
                Note(
                    pitch=pitch,
                    duration=Duration(SIXTEENTHS_PER_BAR),
                    since_start=Duration(position),
                )
            )

    return NotePattern(notes=notes)

def generate_composition(
    precomposition: PreComposition,
    parameters: CompositionParameters,
) -> Composition:

    chords = generate_chords(
        precomposition.scale,
        precomposition.pitch_contour,
        parameters,
    )

    lead = generate_lead(
        precomposition.scale,
        precomposition.pitch_contour,
        precomposition.initial_lead_bar,
        parameters.lead_rhythm_variation_parameters,
    )

    bass = generate_bass(
        precomposition.scale,
        precomposition.pitch_contour,
        precomposition.initial_bass_bar,
    )

    kick, clap, closed_hh, open_hh = generate_drums()

    composition = Composition(
        chords=chords,
        lead=lead,
        bass=bass,
        kick=kick,
        clap=clap,
        closed_hh=closed_hh,
        open_hh=open_hh,
    )

    composition.validate_eight_bars()

    return composition
