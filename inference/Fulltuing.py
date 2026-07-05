import os
import json
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import PeftModel
from tqdm import tqdm


# ================= Configuration =================
class CONFIG:
    # Base personalmodel path
    LLM_MODEL_PATH = "./models/llama-3.1-8b"

    # LoRA adapter path
    PEFT_MODEL_PATH = "./checkpoints/context_sft/checkpoint-219"

    # Test data path
    TEST_DATA_PATH = "./data/100users/test_network.json"

    # Output file path
    OUTPUT_FILE = "./outputs"

    MAX_NEW_TOKENS = 128
    MAX_PROMPT_LENGTH = 6000
    SAVE_INTERVAL = 20


def main():
    print("1. Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(CONFIG.LLM_MODEL_PATH)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Use left padding for generation
    tokenizer.padding_side = "left"

    print("2. Loading base LLM in 4-bit...")

    if torch.cuda.is_bf16_supported():
        compute_dtype = torch.bfloat16
        print("Using BFloat16.")
    else:
        compute_dtype = torch.float32
        print("Using Float32.")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        CONFIG.LLM_MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype
    )

    print(f"3. Loading PEFT adapter from {CONFIG.PEFT_MODEL_PATH}...")

    model = PeftModel.from_pretrained(
        base_model,
        CONFIG.PEFT_MODEL_PATH
    )

    model.eval()

    print("Model loaded successfully.")

    print(f"4. Loading test data from {CONFIG.TEST_DATA_PATH}...")

    with open(CONFIG.TEST_DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    test_data = [d for d in data if d.get("split") == "test"]

    if not test_data:
        test_data = data

    # Resume from existing output if available
    results = []
    start_index = 0

    if os.path.exists(CONFIG.OUTPUT_FILE):
        try:
            with open(CONFIG.OUTPUT_FILE, "r", encoding="utf-8") as f:
                results = json.load(f)

            start_index = len(results)
            print(f"Resuming from index {start_index}.")

        except Exception as e:
            print(f"Could not load existing output: {e}")
            results = []

    print("5. Starting Context-SFT inference...")

    for i in tqdm(range(start_index, len(test_data)), initial=start_index, total=len(test_data)):
        item = test_data[i]

        src = item["src"]
        context = item.get("context", "")

        if not context:
            context = "No history available."

        # Keep the prompt format consistent with SFT training
        prompt = (
            "Simplify the text based on examples.\n\n"
            f"Examples:\n{context}\n\n"
            f"Source:\n{src}\n\n"
            "Output:\n"
        )

        inputs = tokenizer(
            [prompt],
            return_tensors="pt",
            padding=True
        ).to("cuda")

        # Truncate long prompts to avoid OOM
        if inputs.input_ids.shape[1] > CONFIG.MAX_PROMPT_LENGTH:
            inputs.input_ids = inputs.input_ids[:, -CONFIG.MAX_PROMPT_LENGTH:]
            inputs.attention_mask = inputs.attention_mask[:, -CONFIG.MAX_PROMPT_LENGTH:]

        input_len = inputs.input_ids.shape[1]

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=CONFIG.MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=[
                    tokenizer.eos_token_id,
                    tokenizer.convert_tokens_to_ids("<|eot_id|>")
                ]
            )

        output_text = tokenizer.decode(
            generated_ids[0][input_len:],
            skip_special_tokens=True
        ).strip()

        # Keep only the first generated line
        if "\n" in output_text:
            output_text = output_text.split("\n")[0]

        results.append({
            "user_id": item.get("user_id", "unknown"),
            "src": src,
            "tgt": item.get("tgt", ""),
            "prediction": output_text,
            "method": "Context-Augmented SFT"
        })

        # Save intermediate results periodically
        if len(results) % CONFIG.SAVE_INTERVAL == 0:
            with open(CONFIG.OUTPUT_FILE, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=4, ensure_ascii=False)

    # Save final results
    with open(CONFIG.OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print(f"Done! Results saved to {CONFIG.OUTPUT_FILE}")


if __name__ == "__main__":
    main()