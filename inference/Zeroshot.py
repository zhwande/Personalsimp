import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm


# ================= Configuration =================
class CONFIG:
    # Relative personalmodel path for anonymous release
    LLM_MODEL_PATH = "./models/llama-3.1-8b"

    # Test data path
    TEST_DATA_PATH = "./data/100users/test_network.json"

    # Output file path
    OUTPUT_FILE = "./outputs/zero_shot.json"

    MAX_NEW_TOKENS = 128

    # Save results periodically to avoid data loss
    SAVE_INTERVAL = 10


def main():
    print("1. Loading Base LLM (Zero-Shot Mode)...")

    tokenizer = AutoTokenizer.from_pretrained(CONFIG.LLM_MODEL_PATH)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Use left padding for decoder-only inference
    tokenizer.padding_side = "left"

    # Load personalmodel with 4-bit quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16
    )

    model = AutoModelForCausalLM.from_pretrained(
        CONFIG.LLM_MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto"
    )
    model.eval()

    print(f"2. Loading data from {CONFIG.TEST_DATA_PATH}...")

    with open(CONFIG.TEST_DATA_PATH, "r") as f:
        data = json.load(f)

    # Resume from existing output if available
    results = []
    start_index = 0

    if os.path.exists(CONFIG.OUTPUT_FILE):
        try:
            with open(CONFIG.OUTPUT_FILE, "r") as f:
                results = json.load(f)

            start_index = len(results)
            print(f"Found existing result file with {start_index} records.")

            if start_index >= len(data):
                print("All data has already been processed.")
                return

            print(f"Resuming inference from index {start_index}...")

        except json.JSONDecodeError:
            print("Existing output file is empty or corrupted. Restarting from scratch.")
            results = []

    print("3. Starting inference...")

    for i in tqdm(range(start_index, len(data)), initial=start_index, total=len(data)):
        item = data[i]
        src = item["src"]

        prompt = (
            "You are a text simplification expert. "
            "Simplify the following text to make it easier to understand.\n"
            "Do not add any explanations, just output the simplified text.\n\n"
            f"Original: {src}\n\n"
            "Simplified:"
        )

        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

        # Skip overly long inputs to avoid OOM
        if inputs.input_ids.shape[1] > 2000:
            results.append({
                "user_id": item["user_id"],
                "src": src,
                "tgt": item["tgt"],
                "prediction": "",
                "method": "Zero-Shot (Skipped OOM)"
            })
            continue

        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=CONFIG.MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=[
                    tokenizer.eos_token_id,
                    tokenizer.convert_tokens_to_ids("<|eot_id|>")
                ]
            )

        input_len = inputs.input_ids.shape[1]
        out_text = tokenizer.decode(
            gen_ids[0][input_len:],
            skip_special_tokens=True
        ).strip()

        # Keep only the first line as the final prediction
        if "\n" in out_text:
            out_text = out_text.split("\n")[0]

        results.append({
            "user_id": item["user_id"],
            "src": src,
            "tgt": item["tgt"],
            "prediction": out_text,
            "method": "Zero-Shot"
        })

        # Save intermediate results periodically
        if len(results) % CONFIG.SAVE_INTERVAL == 0:
            with open(CONFIG.OUTPUT_FILE, "w") as f:
                json.dump(results, f, indent=4)

    # Save final results
    with open(CONFIG.OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Done! Saved to {CONFIG.OUTPUT_FILE}")


if __name__ == "__main__":
    main()