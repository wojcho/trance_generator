from .domain import PreComposition
from .generate_pitch_contour import generate_pitch_contour
from .generate_lead_rhythm import generate_lead_rhythm
from .generate_bass_rhythm import generate_bass_rhythm
from .generate_scale import generate_scale

def generate_precomposition(parameters: PreCompositionParameters) -> PreComposition:
    """Generate pre-composition using functions generating its parts"""
    scale = generate_scale()
    pitch_contour = generate_pitch_contour(parameters.pitch_contour_parameters)
    initial_lead_bar = generate_lead_rhythm(parameters.lead_rhythm_parameters)
    initial_bass_bar = generate_bass_rhythm()
    return PreComposition(
        scale=scale,
        pitch_contour=pitch_contour,
        initial_lead_bar=initial_lead_bar,
        initial_bass_bar=initial_bass_bar
    )
