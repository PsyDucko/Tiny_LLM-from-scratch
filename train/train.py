
import csv
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from tokenizer.tokenizer import ByteTokenizer
from model.transformer_decoder_only import TransformerDecoderOnly


# ============================================================
# Configuration
# ============================================================

VOCAB_SIZE = 259

D_MODEL = 512
NUM_HEADS = 8
NUM_KV_HEADS = 4
D_FF = 2048
NUM_LAYERS = 6

MAX_SEQ_LEN = 512

BATCH_SIZE = 32
LEARNING_RATE = 1e-4
EPOCHS = 3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# Tokenizer
# ============================================================

tokenizer = ByteTokenizer()


# ============================================================
# Load CSV
# ============================================================

texts = []

with open(
    "cefr_leveled_texts.csv",
    "r",
    encoding="utf-8"
) as f:

    reader = csv.reader(f)

    next(reader, None)

    for row in reader:

        if not row:
            continue

        text = row[0].strip()

        if text:
            texts.append(text)


print(f"Number of texts: {len(texts)}")


# ============================================================
# Dataset
# ============================================================

class TextDataset(Dataset):

    def __init__(
        self,
        texts,
        tokenizer,
        max_seq_len
    ):

        self.samples = []

        for text in texts:

            tokens = tokenizer.encode(
                text,
                add_bos=True,
                add_eos=True
            )

            # Each input can contain at most max_seq_len
            # tokens, so we need max_seq_len + 1
            # tokens to construct input-target pairs.

            for i in range(
                0,
                len(tokens) - 1,
                max_seq_len
            ):

                chunk = tokens[
                    i : i + max_seq_len + 1
                ]

                if len(chunk) < 2:
                    continue

                input_ids = chunk[:-1]
                target_ids = chunk[1:]

                self.samples.append(
                    (input_ids, target_ids)
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


dataset = TextDataset(
    texts,
    tokenizer,
    MAX_SEQ_LEN
)

print(
    f"Number of training chunks: {len(dataset)}"
)

if len(dataset) == 0:
    raise ValueError("Dataset contains no valid training samples.")


# ============================================================
# Collate Function
# ============================================================

def collate_fn(batch):

    inputs = []
    targets = []

    max_len = max(
        len(sample[0])
        for sample in batch
    )

    for input_ids, target_ids in batch:

        padding_length = max_len - len(input_ids)

        if padding_length > 0:

            input_ids = torch.cat([
                input_ids,
                torch.full(
                    (padding_length,),
                    tokenizer.PAD,
                    dtype=torch.long
                )
            ])

            target_ids = torch.cat([
                target_ids,
                torch.full(
                    (padding_length,),
                    tokenizer.PAD,
                    dtype=torch.long
                )
            ])

        inputs.append(input_ids)
        targets.append(target_ids)

    return (
        torch.stack(inputs),
        torch.stack(targets)
    )


# ============================================================
# DataLoader
# ============================================================

dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
    pin_memory=(DEVICE.type == "cuda")
)


# ============================================================
# Model
# ============================================================

model = TransformerDecoderOnly(
    vocab_size=VOCAB_SIZE,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    num_kv_heads=NUM_KV_HEADS,
    d_ff=D_FF,
    num_layers=NUM_LAYERS,
    max_seq_len=MAX_SEQ_LEN
).to(DEVICE)


# ============================================================
# Loss
# ============================================================

criterion = nn.CrossEntropyLoss(
    ignore_index=tokenizer.PAD
)


# ============================================================
# Optimizer
# ============================================================

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)


# ============================================================
# Training
# ============================================================

print(f"Using device: {DEVICE}")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    progress_bar = tqdm(
        dataloader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}",
        unit="batch"
    )

    for input_ids, target_ids in progress_bar:

        input_ids = input_ids.to(
            DEVICE,
            non_blocking=True
        )

        target_ids = target_ids.to(
            DEVICE,
            non_blocking=True
        )

        # ----------------------------------------------------
        # Forward
        # ----------------------------------------------------

        optimizer.zero_grad(set_to_none=True)

        logits = model(
            input_ids,
            use_cache=False,
            position_offset=0
        )

        # [B, T, V] -> [B*T, V]

        loss = criterion(
            logits.reshape(-1, VOCAB_SIZE),
            target_ids.reshape(-1)
        )

        # ----------------------------------------------------
        # Backpropagation
        # ----------------------------------------------------

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    average_loss = total_loss / len(dataloader)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Average Loss: {average_loss:.4f}"
    )


# ============================================================
# Save Model
# ============================================================

torch.save(
    model.state_dict(),
    "transformer.pth"
)

print("Model saved to transformer.pth")
