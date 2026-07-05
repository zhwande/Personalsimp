# PersonalSimp

## Overview

This repository contains the implementation of a personalized text simplification framework that adapts a large language model (LLM) to individual user preferences.

Unlike traditional approaches, this method performs **in-weight personalization** by dynamically modulating model parameters using a hypernetwork, enabling fine-grained and user-specific simplification behavior.

---

## Method

![Framework](method.png)

Our framework consists of the following main components:

### Style Retrieval

Text simplification is fundamentally a **structural transformation**, rather than purely semantic paraphrasing.
To capture user-specific rewriting patterns, we retrieve historical examples that reflect individual editing behavior.

For each input sentence $S_{new}$, we construct a context set $C$ by retrieving the top-$k$ (k=3) examples from the user's edit history $\mathcal{H}_U$.

We define a hybrid similarity metric:

```math
\mathcal{R}(S_i, S_{new}) =
\lambda \cdot \cos(\mathbf{v}_{sem}^i, \mathbf{v}_{sem}^{new})
+ (1-\lambda) \cdot \cos(\mathbf{v}_{syn}^i, \mathbf{v}_{syn}^{new})
```

where:
- $\mathbf{v}_{sem}$: semantic embedding
- $\mathbf{v}_{syn} = [L, F, S]$:
  - sentence length (L)
  - readability (F, FKGL)
  - sentence split count (S)

We set:

```math
\lambda = 0.3
```

which biases retrieval toward **syntactic similarity**, ensuring alignment with user-specific simplification intensity.

---

### Style Encoder

The retrieved context $C$ is encoded into a latent style representation.

We use a **ModernBERT encoder with attention pooling**:

1. Token representations:

```math
\mathbf{H} = [\mathbf{h}_1, ..., \mathbf{h}_L]
```

2. Attention scores:

```math
u_j = \mathbf{w}_a^\top \mathbf{h}_j, \quad
a_j = \frac{\exp(u_j)}{\sum_k \exp(u_k)}
```

3. Aggregation:

```math
\bar{\mathbf{h}} = \sum_j a_j \mathbf{h}_j
```

4. Projection:

```math
\mathbf{z} = \text{LayerNorm}(\text{MLP}(\bar{\mathbf{h}}))
```

The resulting style vector $\mathbf{z}$ captures high-level user-specific editing behavior.

---

### Hypernetwork (Style → Modulation)

We introduce a Hypernetwork to dynamically generate modulation factors from the style embedding:

```math
[\mathbf{u}_A; \mathbf{u}_B] = H_\Theta(\mathbf{z})
```

```math
\mathbf{m}_k = \tanh(\mathbf{u}_k) + 1 \quad (k \in \{A, B\})
```

Key properties:
- Range: $(0, 2)$
- Centered at 1 for stable initialization
- Prevents training instability

---

### Dynamic Weight Injection (HyperLoRA)

Instead of modifying input prompts, we directly adapt model weights.

Given:
- Base weight: $W_0$
- LoRA matrices: $A, B$

We compute:

```math
W_{final} = W_0 + \frac{\alpha}{r}
\left(
B \cdot \text{diag}(\mathbf{m}_B) \cdot
\text{diag}(\mathbf{m}_A) \cdot A^\top
\right)
```

Output:

```math
\mathbf{y} = W_{final} \mathbf{x}
```

Interpretation:
- $\text{diag}(m_A)$: selects stylistic features
- $\text{diag}(m_B)$: scales output generation
- Enables fine-grained personalization

---

### Layer-wise Injection Strategy

Dynamic modulation is applied **only to higher Transformer layers**:

- Lower layers → syntax processing
- Higher layers → stylistic control

This preserves linguistic structure while enabling personalization.

---

### Training Objective

We optimize the model end-to-end using autoregressive cross-entropy:

```math
\mathcal{L} =
- \sum_{t=1}^T
\log P(y_t | y_{\lt t}, S_{new}, \mathbf{z})
```

Trainable components:
- Style Encoder $\Phi$
- Hypernetwork $\Theta$
- LoRA matrices $\Psi$

---

## Environment and Requirements

We recommend using a clean Python environment.

### Setup

```bash
conda create -n personalsimp python=3.10
conda activate personalsimp
pip install -r requirements.txt
```

---

## Dataset

We provide the datasets used for training the hypernetwork-based personalization model.

The datasets are located in:

```bash
Personalsimp/data/
```

Available subsets include:
1. 100users/ — dataset with 100 users
2. 200users/ — dataset with 200 users
3. 500users/ — dataset with 500 users

These datasets are used to construct retrieval contexts and train the PersonalSimp model.

Main Dataset

The main dataset is located at:

```bash
Personalsimp/data/personalized_simplification_dataset.json
```

This dataset was collected from Wikipedia editing history and is designed for personalized text simplification.

## Training

All training-related scripts are located in:

```bash
Personalsimp/train
```

The training pipeline consists of three main steps:

### Scripts Overview

1. **retrieve.py**  
   Builds user-specific retrieval contexts. For each training instance, it retrieves relevant examples from the same user's history to form the context C.

2. **vectorize_data.py**  
   Preprocesses and tokenizes the data. It converts the source text, retrieved context, and target text into model-ready inputs.

3. **train_personalsimp.py**  
   Trains the PersonalSimp model. It optimizes the style encoder, hypernetwork, and LoRA modules using the prepared data.

Example Usage

```bash
python train/retrieve.py
python train/vectorize_data.py
python train/train_personalsimp.py
```

## Inference

At inference time, our framework performs personalized simplification through dynamic weight modulation:

1. Retrieve stylistic context $C$ from user history
2. Encode context into latent style representation $\mathbf{z}$
3. Generate modulation factors $(m_A, m_B)$ via the hypernetwork
4. Inject modulation into LoRA weights
5. Generate simplified output autoregressively

---

### Inference Code Structure

All inference scripts are located in:

```bash
Personalsimp/inference
```

Example Usage

```bash
python inference/Zero_shot.py
python inference/Few_shot.py
python inference/RAG.py
python inference/Fulltuning.py
python inference/LoRA.py
python inference/Profileguied.py
python inference/Personalsimp.py
```

Key advantages:

- **O(1) parameter scalability**
- No per-user model storage
- Dynamic personalization
- Minimal inference overhead

## Evaluation

The evaluation script is located at:

```bash
Personalsimp/PCS/evaluation.py
```

This script provides a unified evaluation pipeline for both standard metrics and personalization-specific metrics.

### Metrics

The evaluation includes:

1. PCS (Personalization Consistency Score)
2. SARI
3. BLEU
4. BERTScore
5. ΔFKGL
6. ΔCR

Example Usage

```bash
python Personalsimp/PCS/evaluation.py
```

## Results

We evaluate PersonalSimp against **seven standard baselines** across multiple user scales. ↑ indicates higher is better; ↓ indicates lower is better. **Best** results are in bold.

### Metrics

- **BLEU** — n-gram overlap with reference (↑)
- **SARI** — measures simplicity via add/keep/delete operation goodness (↑)
- **BERTScore** — semantic similarity via BERT embeddings (↑)
- **ΔFKGL** — absolute change in Flesch-Kincaid Grade Level, lower means closer to user's readability habit (↓)
- **ΔCR** — absolute deviation in Compression Ratio from reference (↓)
- **PCS** — Personalization Consistency Score, measures alignment with user style (↑)

### 100 Users

| Method | BLEU ↑ | SARI ↑ | BERTScore ↑ | ΔFKGL ↓ | ΔCR ↓ | PCS ↑ |
|--------|:------:|:------:|:-----------:|:--------:|:-----:|:-----:|
| Zero-shot | 20.10 | 40.05 | 86.80 | 3.62 | 0.56 | 0.65 |
| Few-shot | 22.04 | 45.64 | 89.74 | 3.12 | 0.41 | 0.68 |
| Profile-Guided | 21.44 | 40.33 | 88.58 | 3.87 | 0.48 | 0.66 |
| RAG (BM25) | 26.81 | 45.66 | 90.07 | 3.06 | 0.44 | 0.68 |
| RAG (Contriever) | 26.99 | 45.70 | 90.26 | 3.02 | 0.43 | 0.68 |
| LoRA | 19.08 | 43.62 | 89.03 | 3.10 | 0.47 | 0.67 |
| Full-Tuning | 42.83 | 46.01 | 92.00 | 2.75 | 0.37 | 0.68 |
| **PersonalSimp** | **37.98** | **53.08** | **92.35** | **2.51** | **0.34** | **0.71** |

### 200 Users

| Method | BLEU ↑ | SARI ↑ | BERTScore ↑ | ΔFKGL ↓ | ΔCR ↓ | PCS ↑ |
|--------|:------:|:------:|:-----------:|:--------:|:-----:|:-----:|
| Zero-shot | 19.89 | 39.92 | 87.35 | 3.58 | 0.54 | 0.66 |
| Few-shot | 21.86 | 45.77 | 89.76 | 3.05 | 0.41 | 0.68 |
| Profile-Guided | 20.54 | 40.04 | 88.51 | 3.48 | 0.46 | 0.66 |
| RAG (BM25) | 27.98 | 46.34 | 90.21 | 2.95 | 0.43 | 0.69 |
| RAG (Contriever) | 27.76 | 46.27 | 90.43 | 2.93 | 0.43 | 0.69 |
| LoRA | 19.99 | 43.26 | 89.17 | 3.11 | 0.46 | 0.67 |
| Full-Tuning | 42.57 | 42.98 | 92.01 | 2.89 | 0.39 | 0.67 |
| **PersonalSimp** | **41.99** | **54.99** | **92.85** | **2.33** | **0.32** | **0.72** |

### 500 Users

| Method | BLEU ↑ | SARI ↑ | BERTScore ↑ | ΔFKGL ↓ | ΔCR ↓ | PCS ↑ |
|--------|:------:|:------:|:-----------:|:--------:|:-----:|:-----:|
| Zero-shot | 20.10 | 39.81 | 87.29 | 3.53 | 0.56 | 0.65 |
| Few-shot | 24.65 | 47.18 | 90.08 | 2.94 | 0.41 | 0.69 |
| Profile-Guided | 21.07 | 40.00 | 88.57 | 3.43 | 0.50 | 0.66 |
| RAG (BM25) | 30.75 | 47.81 | 90.79 | 2.87 | 0.42 | 0.70 |
| RAG (Contriever) | 30.79 | 48.09 | 91.04 | 2.81 | 0.41 | 0.70 |
| LoRA | 19.86 | 43.21 | 89.11 | 3.10 | 0.45 | 0.67 |
| Full-Tuning | 43.29 | 43.54 | 92.18 | 2.80 | 0.38 | 0.68 |
| **PersonalSimp** | **47.13** | **59.63** | **93.76** | **2.11** | **0.27** | **0.73** |

### 100 Unseen Users (Zero-shot Personalization)

| Method | BLEU ↑ | SARI ↑ | BERTScore ↑ | ΔFKGL ↓ | ΔCR ↓ | PCS ↑ |
|--------|:------:|:------:|:-----------:|:--------:|:-----:|:-----:|
| Zero-shot | 20.69 | 39.58 | 87.12 | 4.04 | 0.56 | 0.64 |
| Few-shot | 29.36 | 50.50 | 91.20 | 2.90 | 0.37 | 0.69 |
| Profile-Guided | 23.84 | 46.76 | 86.82 | 3.63 | 0.47 | 0.65 |
| LoRA | 18.41 | 41.90 | 88.80 | 3.33 | 0.48 | 0.66 |
| Full-Tuning | 41.97 | 46.75 | 91.24 | 2.79 | 0.39 | 0.67 |
| RAG (BM25) | 26.49 | 45.35 | 90.49 | 3.12 | 0.45 | 0.68 |
| RAG (Contriever) | 27.05 | 45.68 | 90.42 | 3.11 | 0.46 | 0.68 |
| **PersonalSimp** | **40.26** | **52.41** | **92.61** | **2.52** | **0.34** | **0.70** |

### Key Findings

- **Best SARI**: PersonalSimp achieves a peak SARI of **59.63** on the 500-user set, substantially outperforming all baselines.
- **Best personalization**: PersonalSimp consistently achieves the lowest ΔFKGL and ΔCR, demonstrating superior stylistic alignment with individual user preferences.
- **Strong zero-shot generalization**: On 100 unseen users (no gradient updates), PersonalSimp surpasses all non-fine-tuned baselines and even exceeds full-tuning in SARI, ΔFKGL, ΔCR, and PCS.
- **Scaling benefit**: Performance improves with more users (100→200→500), confirming that the hypernetwork benefits from broader stylistic knowledge.

All inference results are saved under `results/`.
