
import torch

from tokenizer.tokenizer import ByteTokenizer
from model.transformer_decoder_only import TransformerDecoderOnly


# ============================================================
# Configuration (MUST MATCH train.py)
# ============================================================

VOCAB_SIZE = 259

D_MODEL = 512
NUM_HEADS = 8
NUM_KV_HEADS = 4
D_FF = 2048
NUM_LAYERS = 6
MAX_SEQ_LEN = 512

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# Tokenizer
# ============================================================

tokenizer = ByteTokenizer()


# ============================================================
# Load Model
# ============================================================

model = TransformerDecoderOnly(
    vocab_size=VOCAB_SIZE,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    d_ff=D_FF,
    num_layers=NUM_LAYERS,
    max_seq_len=MAX_SEQ_LEN
).to(DEVICE)


checkpoint = torch.load(
    "transformer.pth",
    map_location=DEVICE
)

model.load_state_dict(checkpoint)

model.eval()

print("Model loaded successfully!")


# ============================================================
# Text Generation
# ============================================================


def generate_text(
    prompt,
    max_new_tokens=100,
    temperature=1.0,
    top_k=50
):
    # Reset all layer caches before a new prompt
    model.reset_cache()

    input_ids = tokenizer.encode(
        prompt,
        add_bos=True,
        add_eos=False
    )

    input_ids = input_ids.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        # -----------------------------------------
        # PREFILL: process entire prompt ONCE
        # -----------------------------------------

        logits = model(
            input_ids,
            # use_cache=True
        )

        for _ in range(max_new_tokens):

            next_token_logits = logits[:, -1, :]

            next_token_logits = (
                next_token_logits / temperature
            )

            if top_k is not None:
                values, indices = torch.topk(
                    next_token_logits,
                    min(top_k, next_token_logits.size(-1))
                )

                filtered = torch.full_like(
                    next_token_logits,
                    float("-inf")
                )

                filtered.scatter_(-1, indices, values)
                next_token_logits = filtered

            probs = torch.softmax(
                next_token_logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probs, num_samples=1
            )

            input_ids = torch.cat(
                [input_ids, next_token],
                dim=1
            )

            if next_token.item() == tokenizer.EOS:
                break

            # -------------------------------------
            # DECODE: process ONLY new token
            # -------------------------------------

            logits = model(
                next_token,
                #use_cache=True
            )

    return tokenizer.decode(input_ids[0])



# ============================================================
# Interactive Testing
# ============================================================

print("\nMini LLM ready!")
print("Type 'exit' to quit.")

while True:

    prompt = input("\nPrompt: ")

    if prompt.lower() == "exit":
        break

    if not prompt.strip():
        continue

    generated = generate_text(
        prompt,
        max_new_tokens=100,
        temperature=0.8,
        top_k=50
    )

    print("\nGenerated text:")
    print(generated)
