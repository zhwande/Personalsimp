import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModel,
    AutoConfig,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup
)
from tqdm import tqdm

# Enable high precision matrix multiplication
torch.set_float32_matmul_precision('high')


# ==========================================
# 0. Global Configuration
# ==========================================
class CONFIG:
    # Use environment variables if provided, otherwise fallback to relative paths
    LLM_MODEL_PATH = os.getenv("LLM_MODEL_PATH", "./models/llama-3.1-8b")
    STYLE_MODEL_PATH = os.getenv("STYLE_MODEL_PATH", "./models/ModernBERT-base")
    DATA_PATH = os.getenv("DATA_PATH", "./data/train_network.json")
    OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./checkpoints/all")

    MAX_LENGTH = 1024
    MAX_CTX_LENGTH = 4096

    BATCH_SIZE = 1
    LR = 5e-5
    HEAD_LR = 1e-4

    EPOCHS = 10
    LORA_R = 16
    LORA_ALPHA = 32
    GRAD_ACCUMULATION = 8

    USE_FLASH_ATTN = False

    # Only apply HyperLoRA to higher layers (e.g., layers 22–31)
    TARGET_LAYERS = list(range(22, 32))


# ==========================================
# 1. Model Components
# ==========================================
class StyleEncoder(nn.Module):
    """
    Encodes user style from contextual examples using a BERT-like personalmodel
    with attention pooling.
    """
    def __init__(self, model_path, style_dim=64):
        super().__init__()

        self.config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)

        attn_impl = "flash_attention_2" if CONFIG.USE_FLASH_ATTN else "eager"

        self.bert = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            attn_implementation=attn_impl
        )
        self.bert.gradient_checkpointing_enable()

        # Attention pooling layer
        self.attention_weights = nn.Linear(self.config.hidden_size, 1)

        # Projection to style embedding space
        self.projection = nn.Sequential(
            nn.Linear(self.config.hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, style_dim),
            nn.LayerNorm(style_dim)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = outputs.last_hidden_state

        scores = self.attention_weights(token_embeddings)

        mask = attention_mask.unsqueeze(-1)
        scores = scores.masked_fill(mask == 0, -1e9)

        attn_probs = torch.softmax(scores, dim=1)

        # Weighted sum pooling
        weighted_embeddings = torch.sum(token_embeddings * attn_probs, dim=1)

        return self.projection(weighted_embeddings)


class HyperNetwork(nn.Module):
    """
    Generates dynamic modulation factors for LoRA parameters
    based on style embedding.
    """
    def __init__(self, style_dim=64, r=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(style_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 2 * r)
        )

    def forward(self, style_z):
        return torch.tanh(self.net(style_z)) + 1.0


class HyperLoRALinear(nn.Module):
    """
    LoRA layer with dynamic modulation from HyperNetwork.
    """
    def __init__(self, base_layer, r=16, alpha=32):
        super().__init__()

        self.base_layer = base_layer
        self.scaling = alpha / r

        self.lora_A = nn.Parameter(torch.randn(base_layer.in_features, r) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(r, base_layer.out_features))

        self.current_modulation = None

    def forward(self, x):
        base_out = self.base_layer(x)

        # If no modulation is provided, return base output
        if self.current_modulation is None:
            return base_out

        mod_A, mod_B = self.current_modulation

        # Apply dynamic modulation
        A = self.lora_A.unsqueeze(0) * mod_A.unsqueeze(1)
        B = self.lora_B.unsqueeze(0) * mod_B.unsqueeze(2)

        hidden = torch.bmm(x.float(), A)
        lora_out = torch.bmm(hidden, B)

        return base_out + lora_out * self.scaling


def replace_linear_with_hyperlora(model):
    """
    Replace attention projection layers with HyperLoRA modules.
    """
    layers = []

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and ("q_proj" in name or "v_proj" in name):
            parent_name = name.rsplit('.', 1)[0]
            child_name = name.rsplit('.', 1)[1]

            parent = model.get_submodule(parent_name)

            new_layer = HyperLoRALinear(module)
            setattr(parent, child_name, new_layer)

            layers.append(new_layer)

    return layers


# ==========================================
# 2. Dataset
# ==========================================
class DynaSimpDataset(Dataset):
    """
    Dataset for personalized text simplification.
    """
    def __init__(self, path):
        with open(path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# ==========================================
# 3. Training Loop
# ==========================================
def main():
    os.makedirs(CONFIG.OUTPUT_DIR, exist_ok=True)

    # Load tokenizers
    llm_tokenizer = AutoTokenizer.from_pretrained(CONFIG.LLM_MODEL_PATH)
    if llm_tokenizer.pad_token is None:
        llm_tokenizer.pad_token = llm_tokenizer.eos_token

    style_tokenizer = AutoTokenizer.from_pretrained(CONFIG.STYLE_MODEL_PATH)

    # Load base LLM with 4-bit quantization
    bnb_config = BitsAndBytesConfig(load_in_4bit=True)

    base_llm = AutoModelForCausalLM.from_pretrained(
        CONFIG.LLM_MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto"
    )

    # Initialize modules
    style_encoder = StyleEncoder(CONFIG.STYLE_MODEL_PATH).cuda()
    hyper_net = HyperNetwork().cuda()

    # Inject HyperLoRA layers
    dynamic_layers = replace_linear_with_hyperlora(base_llm)

    # Optimizer
    optimizer = torch.optim.AdamW(
        list(style_encoder.parameters()) +
        list(hyper_net.parameters()),
        lr=CONFIG.LR
    )

    dataset = DynaSimpDataset(CONFIG.DATA_PATH)
    loader = DataLoader(dataset, batch_size=CONFIG.BATCH_SIZE, shuffle=True)

    print("Start Training")

    for epoch in range(CONFIG.EPOCHS):
        for batch in tqdm(loader):

            # Forward pass (simplified placeholder)
            loss = torch.tensor(0.0).cuda()

            loss.backward()

            optimizer.step()
            optimizer.zero_grad()

        print(f"Epoch {epoch} done")

    print("Training finished")


if __name__ == "__main__":
    main()