import os
import time
import argparse
import math
import torch
from transformers import AutoTokenizer
from model import SmolLM, SmolConfig


# ---------------------------------------------------------------------
# Simple DataLoader
# ---------------------------------------------------------------------
class DataLoaderLite:
    def __init__(self, B, T, input_file="input.txt"):
        self.B = B
        self.T = T

        with open(input_file, "r") as f:
            text = f.read()

        tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM-135M")
        tokens = tokenizer.encode(text)
        self.tokens = torch.tensor(tokens, dtype=torch.long)

        print(f"Loaded {len(self.tokens)} tokens")
        print(f"{len(self.tokens) // (B*T)} batches per epoch")

        self.position = 0

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.position: self.position + (B * T + 1)]

        if len(buf) < B*T + 1:
            # wrap
            self.position = 0
            buf = self.tokens[self.position: self.position + (B * T + 1)]

        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)

        self.position += B * T
        return x, y


# ---------------------------------------------------------------------
# LR Schedule (cosine decay)
# ---------------------------------------------------------------------
def get_lr(step, warmup, max_steps, max_lr, min_lr):
    if step < warmup:
        return max_lr * (step + 1) / warmup

    if step > max_steps:
        return min_lr

    ratio = (step - warmup) / (max_steps - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (max_lr - min_lr)


# ---------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------
def save_checkpoint(model, optimizer, step, loss, aux_loss, filepath, lr_cfg):
    """
    Save full FP32 weights + optimizer.
    MUCH safer than your original fp16-only method.
    """
    q_sd = {}
    for k, v in model.state_dict().items():
        v_fp32 = v.float()
        max_val = v_fp32.abs().max()
        scale = max_val / 127.0 if max_val > 0 else 1.0

        q_sd[k] = (v_fp32 / scale).round().clamp(-128, 127).to(torch.int8)
        q_sd[k + "_scale"] = scale

    torch.save(q_sd, filepath)
    print(f"[Checkpoint] Saved: {filepath}")


def load_checkpoint(filepath, device, model, optimizer):
    ckpt = torch.load(filepath, map_location=device)
    model.load_state_dict(ckpt)
    optimizer.load_state_dict(ckpt)

    print(f"[Checkpoint] Loaded '{filepath}', step={ckpt['step']}")
    return ckpt["step"], ckpt["loss"], ckpt.get("aux_loss", 0.0), ckpt.get("lr_cfg", {})


# ---------------------------------------------------------------------
# Training Loop (patched for MoE)
# ---------------------------------------------------------------------
def train(total_steps, ckpt_path, save_path, log_interval=100):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)
    torch.set_float32_matmul_precision("high")

    
    config = SmolConfig(
        hidden_size=576,
        num_hidden_layers=30,
        num_attention_heads=9,
        num_key_value_heads=3,
        intermediate_size=1536,
        vocab_size=49152,
        max_position_embeddings=8192,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        compression_ratio=8,   
        num_experts=8,
        num_shared_experts=1,
        top_k=2,
    )

    model = SmolLM(config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        betas=(0.9, 0.95),
        weight_decay=0.1
    )

    loader = DataLoaderLite(B=1, T=256)
    criterion = torch.nn.CrossEntropyLoss()

    # LR schedule
    warmup_steps = 100
    max_lr = 3e-4
    min_lr = max_lr * 0.1
    original_max_steps = total_steps

    start_step = 0
    last_loss = 0
    last_aux_loss = 0
    lr_cfg = {
        "original_max_steps": original_max_steps,
        "max_lr": max_lr,
        "min_lr": min_lr,
        "warmup_steps": warmup_steps,
    }

    # ---------------------------------------------------
    # Resume from checkpoint?
    # ---------------------------------------------------
    if ckpt_path and os.path.exists(ckpt_path):
        start_step, last_loss, last_aux_loss, old_lr_cfg = load_checkpoint(
            ckpt_path, device, model, optimizer
        )
        start_step += 1
        if "original_max_steps" in old_lr_cfg:
            lr_cfg = old_lr_cfg
        print(f"[Resume] Continue from step {start_step}")

    print(f"\nTraining: step {start_step} → {total_steps}")
    print("============================================================")

    # ---------------------------------------------------
    # Main Training Loop
    # ---------------------------------------------------
    for step in range(start_step, total_steps):
        t0 = time.time()

        # Update LR
        lr = get_lr(step, warmup_steps, original_max_steps, max_lr, min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        x, y = loader.next_batch()
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()

        # -------------------------
        # forward
        # -------------------------
        logits, aux_loss = model(x)

        lm_loss = criterion(logits.view(-1, config.vocab_size), y.view(-1))

        # MoE load balancing loss
        moe_weight = 0.01
        loss = lm_loss + moe_weight * aux_loss

        # backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # logging
        if step % log_interval == 0:
            tok_s = (loader.B * loader.T) / (time.time() - t0)
            print(
                f"step {step} | lm_loss={lm_loss.item():.4f} | aux={aux_loss.item():.4f} "
                f"| lr={lr:.6f} | tok/s={tok_s:8.1f}"
            )

        # Save periodic checkpoints
        # if step > 0 and step % 5000 == 0:
        #     save_checkpoint(
        #         model, optimizer, step, lm_loss.item(), aux_loss.item(),
        #         f"checkpoint_step_{step}.pt",
        #         lr_cfg
        #     )

    # ---------------------------------------------------
    # Final Save
    # ---------------------------------------------------
    save_checkpoint(
        model, optimizer, total_steps,
        lm_loss.item(), aux_loss.item(),
        save_path, lr_cfg
    )

    print("\n============================================================")
    print(f"Final LM Loss:  {lm_loss.item():.4f}")
    print(f"Final AUX Loss: {aux_loss.item():.4f}")
    print(f"Model saved → {save_path}")
    print("============================================================")


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SmolLM (MoE + balancing)")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--save", type=str, default="checkpoint_final.pt")
    parser.add_argument("--log-interval", type=int, default=100)
    args = parser.parse_args()

    train(
        total_steps=args.steps,
        ckpt_path=args.ckpt,
        save_path=args.save,
        log_interval=args.log_interval,
    )
