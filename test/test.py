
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
    num_kv_heads=NUM_KV_HEADS,
    d_ff=D_FF,
    num_layers=NUM_LAYERS,
    max_seq_len=MAX_SEQ_LEN
).to(DEVICE)


checkpoint = torch.load(
    "transformer.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)

model.eval()

print("Model loaded successfully!")


# ============================================================
# Text Generation
# ============================================================

@torch.inference_mode()
def generate_text(
    prompt,
    max_new_tokens=100,
    temperature=0.8,
    top_k=50
):

    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative.")

    # --------------------------------------------------------
    # Reset cache before every new prompt
    # --------------------------------------------------------

    model.reset_cache()

    # --------------------------------------------------------
    # Tokenize prompt
    # --------------------------------------------------------

    input_ids = tokenizer.encode(
        prompt,
        add_bos=True,
        add_eos=False
    )

    input_ids = input_ids.unsqueeze(0).to(DEVICE)

    prompt_len = input_ids.size(1)

    if prompt_len > MAX_SEQ_LEN:
        raise ValueError(
            f"Prompt length {prompt_len} exceeds "
            f"MAX_SEQ_LEN {MAX_SEQ_LEN}."
        )

    # --------------------------------------------------------
    # PREFILL
    # Process entire prompt once
    # --------------------------------------------------------

    logits = model(
        input_ids,
        use_cache=True,
        position_offset=0
    )

    # Number of tokens already stored in cache
    position_offset = prompt_len

    # --------------------------------------------------------
    # GENERATION
    # --------------------------------------------------------

    for step in range(max_new_tokens):

        next_token_logits = logits[:, -1, :]

        # Temperature scaling
        next_token_logits = (
            next_token_logits / temperature
        )

        # Top-K sampling
        if top_k is not None:

            k = min(
                top_k,
                next_token_logits.size(-1)
            )

            values, indices = torch.topk(
                next_token_logits,
                k
            )

            filtered_logits = torch.full_like(
                next_token_logits,
                float("-inf")
            )

            filtered_logits.scatter_(
                -1,
                indices,
                values
            )

            next_token_logits = filtered_logits

        # Probability distribution
        probs = torch.softmax(
            next_token_logits,
            dim=-1
        )

        # Sample next token
        next_token = torch.multinomial(
            probs,
            num_samples=1
        )

        # Add generated token to output
        input_ids = torch.cat(
            [input_ids, next_token],
            dim=1
        )

        # Stop on EOS
        if next_token.item() == tokenizer.EOS:
            break

        # ----------------------------------------------------
        # DECODE
        # Process ONLY the newly generated token
        # ----------------------------------------------------

        if position_offset >= MAX_SEQ_LEN:
            break

        logits = model(
            next_token,
            use_cache=True,
            position_offset=position_offset
        )

        # Update offset after successful cache insertion
        position_offset += next_token.size(1)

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
