from ..midi_dataset.train_lead_rhythm import RhythmTransformer, generate
from ..helpers.project_root import PROJECT_ROOT
from .domain import Duration, Hit, RhythmPattern
from .configuration import LeadRhythmParameters
import torch

LEAD_RHYTHM_MODEL_PATH = PROJECT_ROOT / "src/midi_dataset/lead_rhythm_transformer.pt"

def generate_lead_rhythm(parameters: LeadRhythmParameters) -> RhythmPattern:
    """Generate lead rhythm using pretrained transformer model"""
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        LEAD_RHYTHM_MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    vocab_size = len(checkpoint["token_to_id"]) + 3

    best_model = RhythmTransformer(
        vocab_size=vocab_size,
        **checkpoint["config"]
    ).to(device)

    best_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    rhythm = generate(
        best_model,
        checkpoint["id_to_token"],
        device,
        bars=parameters.bars,
        temperature=parameters.temperature,
        top_k=parameters.top_k
    )

    hits: list[Hit] = []
    elapsed = 0

    for event in rhythm:

        if event > 0:
            hits.append(
                Hit(
                    duration=Duration(event),
                    since_start=Duration(elapsed),
                )
            )

        elapsed += abs(event)

    return RhythmPattern(hits=hits)
