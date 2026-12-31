import json
import random
import math
import argparse
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm


# ============================================================
# Configuration
# ============================================================

SEED = 42

SEQ_LEN = 128

EMBED_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FF_DIM = 256
DROPOUT = 0.1

BATCH_SIZE = 32
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 1e-4
EPOCHS = 50


PAD = 0
BOS = 1
EOS = 2

UNITS_PER_BAR = 16


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Load dataset
# ============================================================

def load_sequences(path):

    sequences = []
    files = []

    with open(path, "r", encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            item = json.loads(line)

            rhythm = [int(value) for value in item["rhythm"]]

            if not rhythm:
                continue

            if any(value == 0 for value in rhythm):
                raise ValueError("Rhythm events must be non-zero integers.")

            sequences.append(rhythm)
            files.append(item.get("file", "unknown"))

    return sequences, files


def print_dataset_stats(sequences):

    lengths = [len(s) for s in sequences]
    durations = [sum(abs(x) for x in seq) for seq in sequences]

    print("\nDataset statistics")
    print("------------------")
    print("Sequences:", len(sequences))
    print("Min length:", min(lengths))
    print("Max length:", max(lengths))
    print("Mean length:", round(np.mean(lengths), 2))
    print("Median length:", np.median(lengths))
    print("Mean duration (sixteenth-note units):", round(float(np.mean(durations)), 2))
    print("Median duration (sixteenth-note units):", float(np.median(durations)))

    intervals = Counter(
        x for sequence in sequences for x in sequence
    )

    print("\nMost common rhythm events:")

    for interval, count in intervals.most_common(15):
        print(f"{interval:>4}: {count:>10}")


# ============================================================
# Vocabulary
# ============================================================

def build_vocabulary(sequences):

    movements = sorted({
        int(x)
        for sequence in sequences
        for x in sequence
    })

    token_to_id = {
        movement: i + 3
        for i, movement in enumerate(movements)
    }

    id_to_token = {
        i: movement
        for movement, i in token_to_id.items()
    }

    return token_to_id, id_to_token


# ============================================================
# Train / validation split
# ============================================================

def split_dataset(sequences, files):

    unique_files = list(set(files))
    random.shuffle(unique_files)

    if len(unique_files) < 2:
        indices = list(range(len(sequences)))
        random.shuffle(indices)
        n_val = max(1, int(len(indices) * 0.1))
        val_indices = set(indices[:n_val])
        train_sequences = [seq for i, seq in enumerate(sequences) if i not in val_indices]
        val_sequences = [seq for i, seq in enumerate(sequences) if i in val_indices]
        if not train_sequences:
            train_sequences = list(val_sequences)
        return train_sequences, val_sequences

    n_val = max(1, int(len(unique_files) * 0.1))
    n_val = min(n_val, len(unique_files) - 1)

    val_files = set(unique_files[:n_val])

    train_sequences = []
    val_sequences = []

    for seq, filename in zip(sequences, files):

        if filename in val_files:
            val_sequences.append(seq)
        else:
            train_sequences.append(seq)

    return train_sequences, val_sequences


# ============================================================
# Memory-efficient window dataset
# ============================================================

class WindowDataset(Dataset):

    def __init__(
        self,
        sequences,
        token_to_id,
        seq_len=SEQ_LEN,
        max_windows=None
    ):

        self.seq_len = seq_len

        # Store compact uint8 arrays rather than Python integers.
        self.sequences = []

        # Each item is (sequence index, starting position).
        self.windows = []

        for sequence in sequences:

            tokens = np.asarray(
                [token_to_id[int(x)] for x in sequence],
                dtype=np.int32
            )

            # BOS and EOS allow the model to learn boundaries.
            tokens = np.concatenate([
                np.array([BOS], dtype=np.int32),
                tokens,
                np.array([EOS], dtype=np.int32)
            ])

            sequence_index = len(self.sequences)

            self.sequences.append(tokens)

            # Windows predict the next token.
            for start in range(
                0,
                len(tokens) - 1,
                seq_len
            ):
                self.windows.append(
                    (sequence_index, start)
                )
        
        if max_windows is not None and len(self.windows) > max_windows:
            random.shuffle(self.windows)
            self.windows = self.windows[:max_windows]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):

        sequence_index, start = self.windows[index]

        sequence = self.sequences[sequence_index]

        # Input and target are shifted by one position.
        x = sequence[start:start + self.seq_len]
        y = sequence[start + 1:start + self.seq_len + 1]

        # Fixed-size padding. Never pad to 8000 tokens.
        x_out = np.zeros(self.seq_len, dtype=np.int64)
        y_out = np.zeros(self.seq_len, dtype=np.int64)

        x_out[:len(x)] = x
        y_out[:len(y)] = y

        return (
            torch.from_numpy(x_out),
            torch.from_numpy(y_out)
        )


# ============================================================
# Causal Transformer
# ============================================================

class RhythmTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        seq_len=SEQ_LEN,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        ff_dim=FF_DIM,
        dropout=DROPOUT
    ):

        super().__init__()

        self.seq_len = seq_len

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=PAD
        )

        self.position_embedding = nn.Embedding(
            seq_len,
            embed_dim
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False
        )

        self.norm = nn.LayerNorm(embed_dim)

        self.output = nn.Linear(
            embed_dim,
            vocab_size
        )

        # True means the position is not allowed to attend there.
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool),
            diagonal=1
        )

        self.register_buffer(
            "causal_mask",
            causal_mask,
            persistent=False
        )

    def forward(self, x):

        batch_size, length = x.shape

        positions = torch.arange(
            length,
            device=x.device
        )

        embedded = (
            self.embedding(x)
            + self.position_embedding(positions)
        )

        mask = self.causal_mask[:length, :length]

        padding_mask = x == PAD

        hidden = self.transformer(
            embedded,
            mask=mask,
            src_key_padding_mask=padding_mask
        )

        hidden = self.norm(hidden)

        return self.output(hidden)


# ============================================================
# Training / evaluation
# ============================================================

def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    training=True,
    scaler=None
):

    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    progress = tqdm(
        loader,
        desc="Train" if training else "Validation",
        leave=False
    )

    for x, y in progress:

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            # Mixed precision on CUDA.
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):

                logits = model(x)

                loss = criterion(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1)
                )

            if training:

                if scaler is not None and scaler.is_enabled():

                    scaler.scale(loss).backward()

                    scaler.unscale_(optimizer)

                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        1.0
                    )

                    scaler.step(optimizer)
                    scaler.update()

                else:

                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        1.0
                    )

                    optimizer.step()

        with torch.no_grad():

            mask = y != PAD

            predictions = logits.argmax(dim=-1)

            correct = (
                (predictions == y) & mask
            ).sum().item()

            count = mask.sum().item()

            total_loss += loss.item() * count
            total_correct += correct
            total_tokens += count

        progress.set_postfix(
            loss=f"{total_loss / max(total_tokens, 1):.4f}"
        )

    avg_loss = total_loss / total_tokens
    accuracy = total_correct / total_tokens

    perplexity = math.exp(min(avg_loss, 50))

    return avg_loss, accuracy, perplexity


# ============================================================
# Generation
# ============================================================

@torch.no_grad()
def generate(
    model,
    id_to_token,
    device,
    bars=4,
    temperature=0.9,
    top_k=10
):
    """Generate events totaling exactly bars * 16 sixteenth-note units."""
    if bars < 1:
        raise ValueError("bars must be at least 1")
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")

    model.eval()
    remaining = bars * UNITS_PER_BAR
    generated_ids = [BOS]
    generated_events = []

    while remaining > 0:
        context = generated_ids[-SEQ_LEN:]
        x = torch.tensor([context], dtype=torch.long, device=device)
        logits = model(x)
        next_logits = logits[0, -1].float().clone()

        next_logits[PAD] = float("-inf")
        next_logits[BOS] = float("-inf")
        next_logits[EOS] = float("-inf")

        # A token must fit entirely inside the remaining duration.
        allowed_ids = [
            token_id for token_id, event in id_to_token.items()
            if abs(int(event)) <= remaining
        ]

        if not allowed_ids:
            # No learned event can fill the remainder exactly.
            # Use a final rest to preserve the requested bar count.
            generated_events.append(-remaining)
            break

        allowed_mask = torch.ones_like(next_logits, dtype=torch.bool)
        allowed_mask[allowed_ids] = False
        next_logits[allowed_mask] = float("-inf")
        next_logits /= temperature

        if top_k is not None and top_k > 0:
            k = min(top_k, len(allowed_ids))
            values, _ = torch.topk(next_logits[allowed_ids], k)
            threshold = values[-1]
            for token_id in allowed_ids:
                if next_logits[token_id] < threshold:
                    next_logits[token_id] = float("-inf")

        probabilities = torch.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probabilities, 1).item()
        event = int(id_to_token[next_token])

        generated_ids.append(next_token)
        generated_events.append(event)
        remaining -= abs(event)

    return generated_events


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="lead_rhythm_contents.jsonl" # "/content/drive/MyDrive/lead_rhythm_contents.jsonl"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE
    )

    parser.add_argument(
        "--output",
        default="lead_rhythm_transformer.pt" # "/content/drive/MyDrive/lead_rhythm_transformer.pt"
    )

    parser.add_argument(
        "--bars",
        type=int,
        default=4,
        help="Number of 4/4 bars to generate per example."
    )

    # Using parse_known_args() instead of parse_args() to prevent crashing in Colab/Jupyter
    args, _ = parser.parse_known_args()

    set_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    sequences, files = load_sequences(args.data)

    print_dataset_stats(sequences)

    train_sequences, val_sequences = split_dataset(
        sequences,
        files
    )

    # Vocabulary from all data so validation has no unknown tokens.
    token_to_id, id_to_token = build_vocabulary(sequences)

    vocab_size = len(token_to_id) + 3

    print("\nTraining sequences:", len(train_sequences))
    print("Validation sequences:", len(val_sequences))
    print("Vocabulary size:", vocab_size)

    train_dataset = WindowDataset(
        train_sequences,
        token_to_id
    )

    val_dataset = WindowDataset(
        val_sequences,
        token_to_id
    )

    # Release the original Python lists.
    del sequences
    del train_sequences
    del val_sequences

    print("Training windows:", len(train_dataset))
    print("Validation windows:", len(val_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    model = RhythmTransformer(
        vocab_size=vocab_size
    ).to(device)

    print(
        "Model parameters:",
        sum(p.numel() for p in model.parameters())
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=PAD
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda")
    )

    best_val_loss = float("inf")
    patience = 8
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):

        train_loss, train_acc, train_ppl = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            training=True,
            scaler=scaler
        )

        val_loss, val_acc, val_ppl = run_epoch(
            model,
            val_loader,
            criterion,
            None,
            device,
            training=False
        )

        scheduler.step(val_loss)

        print(
            f"Epoch {epoch:03d} | "
            f"Train loss: {train_loss:.4f} | "
            f"Train acc: {train_acc:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val PPL: {val_ppl:.2f} | "
            f"Val acc: {val_acc:.3f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "token_to_id": token_to_id,
                    "id_to_token": id_to_token,
                    "config": {
                        "seq_len": SEQ_LEN,
                        "embed_dim": EMBED_DIM,
                        "num_heads": NUM_HEADS,
                        "num_layers": NUM_LAYERS,
                        "ff_dim": FF_DIM,
                        "dropout": DROPOUT
                    }
                },
                args.output
            )

            print("  Saved best model.")

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping.")
            break

    print("\nTraining finished.")
    print("Best validation loss:", best_val_loss)

    # Generate examples using the best checkpoint.
    checkpoint = torch.load(
        args.output,
        map_location=device,
        weights_only=False
    )

    best_model = RhythmTransformer(
        vocab_size=vocab_size,
        **checkpoint["config"]
    ).to(device)

    best_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("\nGenerated rhythm examples")
    print("------------------")

    for i in range(5):

        rhythm = generate(
            best_model,
            id_to_token,
            device,
            bars=args.bars,
            temperature=0.9,
            top_k=10
        )

        print(f"\nExample {i + 1}:")
        print(rhythm)
        print("Events:", len(rhythm))
        print("Sixteenth-note units:", sum(abs(x) for x in rhythm))
        print("Bars:", sum(abs(x) for x in rhythm) / UNITS_PER_BAR)


if __name__ == "__main__":
    main()
