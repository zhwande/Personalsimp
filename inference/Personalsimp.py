import os
import json
import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModel,
    AutoConfig,
    BitsAndBytesConfig
)
from tqdm import tqdm


# Enable high-precision matrix multiplication
torch.set_float32_matmul_precision("high")


# ==========================================
# 1. Configuration
# ==========================================
class CONFIG:
    # Base LLM path
    LLM_MODEL_PATH = "./models/llama-3.1-8b"

    # Style encoder path
    STYLE_MODEL_PATH = "./models/ModernBERT-base"

    # Checkpoint directory
    CHECKPOINT_DIR = "personalmodel/personalsimphypernet"

    # Data paths
    TEST_DATA_PATH = "./data/test_network.json"
    OUTPUT_FILE = "./outputs"

    LORA_R = 16
    LORA_ALPHA = 32
    MAX_CTX_LENGTH = 4096
    STYLE_STRENGTH = 1


# ==========================================
# 2. Model Definitions
# ==========================================
class StyleEncoder(nn.Module):
    def __init__(self, model_path, style_dim=64):
        super().__init__()

        print(f"Loading StyleEncoder: {model_path} ...")

        self.config = AutoConfig.from_pretrained(
            model_path,
            trust_remote_code=True
        )

        self.bert = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True
        )

        self.attention_weights = nn.Linear(self.config.hidden_size, 1)

        self.projection = nn.Sequential(
            nn.Linear(self.config.hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, style_dim),
            nn.LayerNorm(style_dim)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        token_embeddings = outputs.last_hidden_state

        # Attention pooling
        scores = self.attention_weights(token_embeddings)
        mask = attention_mask.unsqueeze(-1)
        scores = scores.masked_fill(mask == 0, -1e9)

        attn_probs = torch.softmax(scores, dim=1)
        weighted_embeddings = torch.sum(
            token_embeddings * attn_probs,
            dim=1
        )

        target_dtype = self.projection[0].weight.dtype
        return self.projection(weighted_embeddings.to(target_dtype))


class HyperNetwork(nn.Module):
    def __init__(self, style_dim=64, r=16):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(style_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 2 * r)
        )

        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, style_z):
        return torch.tanh(self.net(style_z)) + 1.0


class HyperLoRALinear(nn.Module):
    def __init__(self, base_layer, r=16, alpha=32):
        super().__init__()

        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.scaling = alpha / r

        self.lora_A = nn.Parameter(torch.randn(self.in_features, r))
        self.lora_B = nn.Parameter(torch.zeros(r, self.out_features))

        self.current_modulation = None
        self.style_strength = 1.0

    def forward(self, x):
        with torch.no_grad():
            base_out = self.base_layer(x)

        if self.current_modulation is None:
            return base_out

        mod_A, mod_B = self.current_modulation

        # Apply style strength
        if self.style_strength != 1.0:
            mod_A = 1.0 + self.style_strength * (mod_A - 1.0)
            mod_B = 1.0 + self.style_strength * (mod_B - 1.0)

        x_f32 = x.to(torch.float32)
        dev = self.lora_A.device

        A_f32 = self.lora_A.to(dtype=torch.float32, device=dev)
        B_f32 = self.lora_B.to(dtype=torch.float32, device=dev)

        mA_f32 = mod_A.to(dtype=torch.float32, device=dev)
        mB_f32 = mod_B.to(dtype=torch.float32, device=dev)

        A_dynamic = A_f32.unsqueeze(0) * mA_f32.unsqueeze(1)
        B_dynamic = B_f32.unsqueeze(0) * mB_f32.unsqueeze(2)

        hidden = torch.bmm(x_f32, A_dynamic)
        lora_out = torch.bmm(hidden, B_dynamic)

        # Clean invalid values for numerical stability
        lora_out = torch.nan_to_num(lora_out, nan=0.0)
        lora_out = torch.clamp(lora_out, -100.0, 100.0)

        return base_out + lora_out.to(base_out.dtype) * self.scaling


def replace_linear_with_hyperlora(
    model,
    target_modules=["q_proj", "v_proj"],
    r=16,
    alpha=32
):
    dynamic_layers = []

    for name, module in model.named_modules():
        if any(t in name for t in target_modules) and isinstance(module, nn.Linear):
            parent = model.get_submodule(name.rsplit(".", 1)[0])
            child = name.rsplit(".", 1)[1]

            new_layer = HyperLoRALinear(module, r=r, alpha=alpha)
            new_layer.to(module.weight.device)

            setattr(parent, child, new_layer)
            dynamic_layers.append(new_layer)

    return dynamic_layers


# ==========================================
# 3. Predictor Wrapper
# ==========================================
class DynaSimpPredictor:
    def __init__(self):
        print("Loading models for inference...")

        self.llm_tokenizer = AutoTokenizer.from_pretrained(CONFIG.LLM_MODEL_PATH)

        if self.llm_tokenizer.pad_token is None:
            self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token

        self.llm_tokenizer.padding_side = "left"

        self.style_tokenizer = AutoTokenizer.from_pretrained(
            CONFIG.STYLE_MODEL_PATH,
            trust_remote_code=True
        )

        if torch.cuda.is_bf16_supported():
            print("Using BFloat16 for inference.")
            dtype = torch.bfloat16
        else:
            print("Using Float32 for inference.")
            dtype = torch.float32

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype
        )

        self.base_llm = AutoModelForCausalLM.from_pretrained(
            CONFIG.LLM_MODEL_PATH,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=dtype
        )

        self.base_llm.config.use_cache = True

        self.dynamic_layers = replace_linear_with_hyperlora(
            self.base_llm,
            target_modules=["q_proj", "v_proj"],
            r=CONFIG.LORA_R,
            alpha=CONFIG.LORA_ALPHA
        )

        self.set_style_strength(CONFIG.STYLE_STRENGTH)

        print(f"Loading checkpoints from {CONFIG.CHECKPOINT_DIR}...")

        self.style_encoder = StyleEncoder(
            CONFIG.STYLE_MODEL_PATH
        ).to(dtype=dtype).cuda()

        self.style_encoder.load_state_dict(
            torch.load(f"{CONFIG.CHECKPOINT_DIR}/style_encoder.pt")
        )

        self.style_encoder.eval()

        self.hyper_net = HyperNetwork(
            style_dim=64,
            r=CONFIG.LORA_R
        ).to(dtype=dtype).cuda()

        self.hyper_net.load_state_dict(
            torch.load(f"{CONFIG.CHECKPOINT_DIR}/hyper_net.pt")
        )

        self.hyper_net.eval()

        lora_state_dict = torch.load(f"{CONFIG.CHECKPOINT_DIR}/lora_weights.pt")
        model_dict = self.base_llm.state_dict()

        pretrained_dict = {
            k: v for k, v in lora_state_dict.items()
            if k in model_dict
        }

        self.base_llm.load_state_dict(pretrained_dict, strict=False)
        self.base_llm.eval()

        print("Model ready.")
        print(f"Style strength: {CONFIG.STYLE_STRENGTH}")

    def set_style_strength(self, strength):
        for layer in self.dynamic_layers:
            layer.style_strength = strength

    def generate(self, src_text, context_text, max_new_tokens=128):
        if not context_text or not isinstance(context_text, str):
            context_text = "Simplify this text."

        style_inputs_cpu = self.style_tokenizer(
            [context_text],
            truncation=True,
            max_length=CONFIG.MAX_CTX_LENGTH,
            return_tensors="pt"
        )

        # Check whether token IDs exceed the style encoder vocabulary size
        if style_inputs_cpu.input_ids.max().item() >= self.style_encoder.config.vocab_size:
            return "ERROR: Vocab Overflow"

        style_inputs = style_inputs_cpu.to("cuda")

        with torch.no_grad():
            style_z = self.style_encoder(
                style_inputs.input_ids,
                style_inputs.attention_mask
            )

            factors = self.hyper_net(style_z)
            mod_A, mod_B = factors.chunk(2, dim=-1)

            for layer in self.dynamic_layers:
                layer.current_modulation = (mod_A, mod_B)

        prompt = (
            "Simplify the following text based on user preference:\n\n"
            f"{src_text}\n\n"
            "Simplified:\n"
        )

        llm_inputs = self.llm_tokenizer(
            [prompt],
            return_tensors="pt",
            padding=True
        ).to("cuda")

        with torch.no_grad():
            generated_ids = self.base_llm.generate(
                **llm_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.5,
                top_p=0.9,
                pad_token_id=self.llm_tokenizer.eos_token_id,
                eos_token_id=[
                    self.llm_tokenizer.eos_token_id,
                    self.llm_tokenizer.convert_tokens_to_ids("<|eot_id|>")
                ]
            )

        for layer in self.dynamic_layers:
            layer.current_modulation = None

        input_len = llm_inputs.input_ids.shape[1]

        output_text = self.llm_tokenizer.decode(
            generated_ids[0][input_len:],
            skip_special_tokens=True
        )

        if "\n" in output_text:
            output_text = output_text.split("\n")[0]

        return output_text.strip()


# ==========================================
# 4. Main Program
# ==========================================
if __name__ == "__main__":
    predictor = DynaSimpPredictor()

    with open(CONFIG.TEST_DATA_PATH, "r") as f:
        data = json.load(f)

    out_dir = os.path.dirname(CONFIG.OUTPUT_FILE)

    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    results = []

    test_data = data if isinstance(data, list) else []

    # Use all data if no split field is provided
    if len(test_data) > 0 and "split" in test_data[0]:
        test_data = [d for d in data if d.get("split") == "test"]

    print(f"Total samples: {len(test_data)}")

    for item in tqdm(test_data):
        src = item.get("src", "")
        context = item.get("context", "")
        tgt = item.get("tgt", "")
        user_id = item.get("user_id", "unknown")

        if not src:
            continue

        try:
            prediction = predictor.generate(src, context)

            if prediction.startswith("ERROR:"):
                continue

            results.append({
                "user_id": user_id,
                "src": src,
                "tgt": tgt,
                "prediction": prediction,
                "type": item.get("type", "unknown")
            })

        except Exception as e:
            print(f"Error: {e}")
            torch.cuda.empty_cache()
            continue

    print(f"Saving results to {CONFIG.OUTPUT_FILE}...")

    with open(CONFIG.OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print("Done!")