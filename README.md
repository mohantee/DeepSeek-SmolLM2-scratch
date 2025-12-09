# DeepSeek-SmolLM2 Scratch Implementation

This repository contains a PyTorch implementation of a Language Model combining the **SmolLM2** architecture with **DeepSeek-V3** features, specifically **Multi-Head Latent Attention (MLA)** and **DeepSeek Mixture-of-Experts (MoE)**.

The model is designed to be a compact, educational, yet capable implementation for experimenting with advanced LLM architectures.

## ✨ Features

*   **DeepSeek Architecture Integration**:
    *   **Multi-Head Latent Attention (MLA)**: Implements latent compression for Key/Value states to reduce memory footprint and improve efficiency.
    *   **DeepSeek MoE (Mixture of Experts)**: Features "Shared Experts" and "Routed Experts" with Top-K routing and auxiliary load balancing loss.
*   **SmolLM2 Base**: Follows the configuration of SmolLM2-135M (approx.) for the backbone.
*   **Modern Transformer Components**:
    *   **RoPE (Rotary Positional Embeddings)**: Precomputed and cache-friendly.
    *   **RMSNorm**: Root Mean Square Layer Normalization.
    *   **Gated MLP (SiLU)**: As part of the Expert layers.
    *   **GQA (Grouped Query Attention)**: Integrated within the MLA structure.
*   **Training & Checkpointing**:
    *   Supports resuming from checkpoints.
    *   Saves full FP32 weights/state for stability.
    *   Custom DataLoader for plain text files.

## 📂 File Structure

*   `model.py`: Complete model architecture implementation (SmolLM, DeepSeekMoE, MLA).
*   `train.py`: Training script with data loading, optimizer setup, learning rate scheduling, and checkpointing.
*   `model_train_test.ipynb`: Jupyter notebook for end-to-end testing: environment setup, running training, loading checkpoints, and text generation.
*   `input.txt`: Training dataset (plain text).

## 🚀 Usage

### 1. Installation

Ensure you have PyTorch and Transformers installed:

```bash
pip install torch transformers
```

### 2. Training

To train the model, use the `train.py` script. You can specify the number of steps, checkpoint path (to resume), and save path.

```bash
# Basic usage (train for 5000 steps)
!python train.py --steps 20000 --save checkpoint_model.pt --log-interval 5000
```

**Training Arguments:**
*   `--steps`: Total number of training steps.
*   `--ckpt`: (Optional) Path to a checkpoint to resume from.
*   `--save`: Output filename for the final checkpoint (default: `checkpoint_final.pt`).
*   `--log-interval`: Frequency of logging steps (default: 100).

**Hyperparameters (in `train.py`):**
*   **Batch Size**: 1 (Effective batch depends on `gradient_accumulation` if implemented, currently B=1 T=256 per step).
*   **Sequence Length**: 256.
*   **Learning Rate**: 3e-4 (Max), with Cosine Decay and Warmup (100 steps).
*   **Optimizer**: AdamW.
*   **MoE Aux Loss Weight**: 0.01.

### 3. Inference / Generation



**Config:**

```python
config = SmolConfig(
    hidden_size=576,
    num_hidden_layers=30,
    num_attention_heads=9,
    num_key_value_heads=3,
    intermediate_size=1536,
    vocab_size=49152,
    compression_ratio=8,  # DeepSeek MLA setting
    num_experts=8,        # Total experts
    num_shared_experts=1, # Shared experts
    top_k=2               # Routed experts per token
)
```

## 🔬 Implementation Details

### Multi-Head Latent Attention (MLA)
Instead of standard Multi-Head Attention, this model projects inputs into a compressed latent vector before generating Queries, Keys, and Values. This reduces the number of parameters and memory usage, especially for KV caching, while maintaining expressivity.

### DeepSeek MoE
The Feed-Forward network is replaced by a Mixture-of-Experts layer.
*   **Shared Experts**: Always capture common knowledge.
*   **Routed Experts**: Specialized experts selected dynamically by a Router.
*   **Load Balancing**: An auxiliary loss prevents expert collapse (where one expert handles everything).

### 4. Training Logs

```
Training: step 0 → 20000
============================================================
step 0 | lm_loss=11.2259 | aux=1.0267 | lr=0.000003 | tok/s=   136.7
step 5000 | lm_loss=4.1463 | aux=1.1845 | lr=0.000262 | tok/s=   380.2
step 10000 | lm_loss=1.5612 | aux=1.1544 | lr=0.000166 | tok/s=   386.1
step 15000 | lm_loss=0.4789 | aux=1.0816 | lr=0.000070 | tok/s=   384.6
[Checkpoint] Saved: checkpoint_model.pt
```

### 5. Sample Outputs

Generated text samples from the trained model (approx 20k steps) are in model_train_test.ipynb
