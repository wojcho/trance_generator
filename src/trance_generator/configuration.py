from dataclasses import dataclass


@dataclass(frozen=True)
class PitchContourParameters:
    """Parameters for ContourTransformer generate"""

    max_length: int = 128
    min_length: int = 16
    temperature: float = 0.9
    top_k: int = 10


@dataclass(frozen=True)
class LeadRhythmParameters:
    """Parameters for RhythmTransformer generate"""

    bars: int = 4
    temperature: float = 0.9
    top_k: int = 10


@dataclass(frozen=True)
class LeadRhythmVariationParameters:
    """Parameters controlling procedural lead rhythm variation."""

    probability: float = 0.25
    max_shift: int = 1
    max_duration_change: int = 1


@dataclass(frozen=True)
class PreCompositionParameters:
    pitch_contour_parameters: PitchContourParameters = PitchContourParameters()
    lead_rhythm_parameters: LeadRhythmParameters = LeadRhythmParameters()


@dataclass(frozen=True)
class CompositionParameters:
    lead_rhythm_variation_parameters: LeadRhythmVariationParameters = LeadRhythmVariationParameters()
    chord_inversions: bool = True
    minor_chord_probability: float = 0.5
