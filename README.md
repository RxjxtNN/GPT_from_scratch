# From-Scratch GPT in PyTorch (Notebook-based)

A complete GPT-style transformer implemented from scratch in PyTorch and trained on:
- The Complete Works of Edgar Allan Poe
- The Call of Cthulhu by H.P. Lovecraft

Both sourced from the Project Gutenberg public domain.

This project includes:
1. Dataset extraction from HTML files
2. Text cleaning and preprocessing
3. From-scratch GPT implementation and training in a single notebook

---

## Overview
The goal of this project is to demonstrate a ground-up implementation of a GPT-like model without relying on high-level transformer libraries. All core components — tokenization, embeddings, multi-head self-attention, feed-forward layers, causal masking, and autoregressive generation — are implemented manually.

---

## Notebooks

### 1. `convert.ipynb`
- Converts Project Gutenberg HTML downloads into plain `.txt` files
- Handles stripping of HTML tags and metadata

### 2. `clean.ipynb`
- Cleans raw `.txt` files:
  - Normalizes whitespace
  - Merges multiple source texts into a single corpus
- Outputs: `all_books_clean.txt`

### 3. `scratchGPT.ipynb`
- Loads the cleaned dataset
- Creates train/validation splits
- Implements GPT architecture:
  - Token + positional embeddings
  - Multi-head self-attention with causal masking
  - Feed-forward layers with residual connections
  - Layer normalization
- Training loop with:
  - Periodic evaluation (train and validation loss)
  - Checkpoint saving (best model and periodic saves)
- Text generation function with multinomial sampling

---

## Installation
1. Clone this repository:
\`\`\`bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
\`\`\`

2. Install dependencies:
\`\`\`bash
pip install -r requirements.txt
\`\`\`

Minimal requirements:
\`\`\`
torch
numpy
tqdm
\`\`\`

---

## Usage

### Step 1 — Convert HTML to TXT
Open and run:
\`\`\`
convert.ipynb
\`\`\`
This produces \`.txt\` files from your downloaded Project Gutenberg HTMLs.

### Step 2 — Clean Dataset
Run:
\`\`\`
clean.ipynb
\`\`\`
This creates:
\`\`\`
all_books_clean.txt
\`\`\`
which is used for training.

### Step 3 — Train GPT from Scratch
Run:
\`\`\`
scratchGPT.ipynb
\`\`\`
This notebook:
- Loads \`all_books_clean.txt\`
- Splits into train/val sets
- Trains the GPT model from scratch
- Saves checkpoints to \`checkpoints/\`
- Allows you to generate new text

---
## Text Generation Example

Inside \`scratchGPT.ipynb\` after training:
\`\`\`python
prompt = "Once upon a midnight dreary"
context = torch.tensor(encode(prompt), dtype=torch.long, device=device)
generated = m.generate(context.unsqueeze(0), max_new_tokens=200)
print(decode(generated[0].tolist()))
\`\`\`

Example output:
\`\`\`
Once upon a midnight dreary, the winds carried whispers of forgotten gods,
and the candlelight trembled as though in fear of its own shadow...
\`\`\`

---

## License
- Code — MIT License
- Texts — Public domain (Project Gutenberg)

---

## Author’s Note
This project is intended as a technical demonstration of how GPT architectures work under the hood — from raw text extraction to a functioning transformer model.
