import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm


# ================= Configuration =================
LLM_MODEL_PATH = "./models/llama-3.1-8b"
TEST_DATA_PATH = "./data/100users/test_network.json"
OUTPUT_FILE = "./outputs/fewshot.json"

MAX_NEW_TOKENS = 128
SAVE_INTERVAL = 10


def construct_fewshot_prompt(src, context_str):
    """
    Format retrieved examples as a few-shot prompt.
    """
    system_prompt = (
        "You are a text simplification expert. "
        "Simplify the source text following the style of the provided examples.\n\n"
    )

    prompt = (
        f"{system_prompt}"
        f"{context_str}\n\n"
        f"### Example Source:\n{src}\n"
        "### Example Target:\n"
    )

    return prompt


def main():
    print("1. Loading LLM for Few-Shot Inference...")

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_PATH)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16
    )

    model.eval()

    print(f"2. Loading test data: {TEST_DATA_PATH}")

    with open(TEST_DATA_PATH, "r") as f:
        data = json.load(f)

    test_data = [d for d in data if d.get("split") == "test"]

    if not test_data:
        test_data = data

    # Resume from existing output if available
    results = []
    start_index = 0

    if os.path.exists(OUTPUT_FILE):
        try:
            print(f"Found existing output file: {OUTPUT_FILE}")

            with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
                results = json.load(f)

            start_index = len(results)
            print(f"Resuming from index {start_index}.")

            if start_index >= len(test_data):
                print("All data has already been processed.")
                return

        except json.JSONDecodeError:
            print("Existing output file is empty or corrupted. Restarting from scratch.")
            results = []
            start_index = 0
    else:
        print("Starting from scratch.")

    print("3. Starting Few-Shot Inference...")

    for i in tqdm(range(start_index, len(test_data)), initial=start_index, total=len(test_data)):
        item = test_data[i]

        src = item["src"]
        context = item.get("context", "")

        prompt = construct_fewshot_prompt(src, context)

        try:
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                padding=True
            ).to("cuda")

            # Truncate long prompts to avoid OOM
            if inputs.input_ids.shape[1] > 4096:
                inputs.input_ids = inputs.input_ids[:, -4096:]
                inputs.attention_mask = inputs.attention_mask[:, -4096:]

            with torch.no_grad():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=True,
                    temperature=0.5,
                    top_p=0.9,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=[
                        tokenizer.eos_token_id,
                        tokenizer.convert_tokens_to_ids("<|eot_id|>")
                    ]
                )

            output = tokenizer.decode(
                gen_ids[0][inputs.input_ids.shape[1]:],
                skip_special_tokens=True
            ).strip()

            if "\n" in output:
                output = output.split("\n")[0]

            results.append({
                "user_id": item["user_id"],
                "src": src,
                "tgt": item["tgt"],
                "prediction": output,
                "method": "Few-Shot (ICL)"
            })

            # Save intermediate results periodically
            if len(results) % SAVE_INTERVAL == 0:
                with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=4, ensure_ascii=False)

        except Exception as e:
            print(f"\nError processing item {i} (User: {item.get('user_id')}): {e}")

            # Save current progress before skipping failed sample
            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=4, ensure_ascii=False)

            continue

    print(f"Saving final results to {OUTPUT_FILE}...")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print("Done!")


if __name__ == "__main__":
    main()