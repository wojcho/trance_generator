from ..midi_dataset.train_contours import ContourTransformer, generate
from ..helpers.project_root import PROJECT_ROOT
from .domain import PitchContour, Duration, ScaledRelativePitch
from .configuration import PitchContourParameters
import torch

PITCH_CONTOUR_MODEL_PATH = PROJECT_ROOT / "src/midi_dataset/contour_transformer.pt"

def generate_pitch_contour(parameters: PitchContourParameters) -> PitchContour:
    """Generate pitch contour using pretrained transformer model"""
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        PITCH_CONTOUR_MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    vocab_size = len(checkpoint["token_to_id"]) + 3

    best_model = ContourTransformer(
        vocab_size=vocab_size,
        **checkpoint["config"]
    ).to(device)

    best_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    contour = generate(
        best_model,
        checkpoint["id_to_token"],
        device,
        max_length=parameters.max_length,
        min_length=parameters.min_length,
        temperature=parameters.temperature,
        top_k=parameters.top_k
    )

    return PitchContour(values=[ScaledRelativePitch(degree=degree) for degree in contour], sampling_interval=Duration(units=1))
