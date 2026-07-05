import os
import json
import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from tqdm import tqdm


# Enable high-precision matrix multiplication
torch.set_float32_matmul_precision("high")


# ==========================================
# 1. Configuration
# ==========================================
class CONFIG:
    # Base personalmodel path
    LLM_MODEL_PATH = "./models/llama-3.1-8b"

    # Checkpoint directory
    CHECKPOINT_DIR = "personalmodel/personalsimphypernet"

    # Test data path
    TEST_DATA_PATH = "./data/100users/test_network.json"

    # Output file path
    OUTPUT_FILE = "./outputs"

    LORA_R = 16
    LORA_ALPHA = 32


# ==========================================
# 2. Model Definitions
# ==========================================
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

    def forward(self, x):
        with torch.no_grad():
            base_out = self.base_layer(x)

        if self.current_modulation is None:
            return base_out

        mod_A, mod_B = self.current_modulation

        # Use FP32 computation for numerical stability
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
class StaticLoRAPredictor:
    def __init__(self):
        print("Loading models for Static LoRA inference...")

        self.llm_tokenizer = AutoTokenizer.from_pretrained(CONFIG.LLM_MODEL_PATH)

        if self.llm_tokenizer.pad_token is None:
            self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token

        self.llm_tokenizer.padding_side = "left"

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

        print(f"Loading LoRA weights from {CONFIG.CHECKPOINT_DIR}...")

        lora_state_dict = torch.load(f"{CONFIG.CHECKPOINT_DIR}/lora_weights.pt")
        model_dict = self.base_llm.state_dict()

        pretrained_dict = {
            k: v for k, v in lora_state_dict.items()
            if k in model_dict
        }

        self.base_llm.load_state_dict(pretrained_dict, strict=False)
        self.base_llm.eval()

        print("Static LoRA personalmodel ready.")

    def generate(self, src_text, max_new_tokens=128):
        """
        Generate simplified text with fixed LoRA modulation.
        """
        mod_ones = torch.ones(
            1,
            CONFIG.LORA_R,
            device="cuda",
            dtype=torch.float32
        )

        for layer in self.dynamic_layers:
            layer.current_modulation = (mod_ones, mod_ones)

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
    print(f"Reading data from {CONFIG.TEST_DATA_PATH}...")

    if not os.path.exists(CONFIG.TEST_DATA_PATH):
        print("Error: test data file not found.")
        exit()

    with open(CONFIG.TEST_DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    predictor = StaticLoRAPredictor()

    out_dir = os.path.dirname(CONFIG.OUTPUT_FILE)

    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    results = []

    print("Starting inference loop...")

    test_data = [d for d in data if d.get("split") == "test"]

    if len(test_data) == 0:
        print("Warning: no split='test' found. Using full data.")
        test_data = data

    for item in tqdm(test_data):
        src = item.get("src", "")
        tgt = item.get("tgt", "")
        user_id = item.get("user_id", "unknown")

        if not src:
            continue

        try:
            prediction = predictor.generate(src)

            results.append({
                "user_id": user_id,
                "src": src,
                "tgt": tgt,
                "prediction": prediction,
                "method": "Static_LoRA_Generic"
            })

        except RuntimeError as e:
            if "CUDA" in str(e):
                print(f"\nCUDA error on user {user_id}. Skipping this item.")
                torch.cuda.empty_cache()
                continue

            print(f"Error: {e}")
            continue

        except Exception as e:
            print(f"Error: {e}")
            continue

    print(f"Saving results to {CONFIG.OUTPUT_FILE}...")

    with open(CONFIG.OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print("Done!")