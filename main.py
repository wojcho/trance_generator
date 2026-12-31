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
