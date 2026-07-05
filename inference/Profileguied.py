import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm


class CONFIG:
    # Relative paths for anonymity
    LLM_MODEL_PATH = "./models/llama-3.1-8b"
    TEST_DATA_PATH = "./data/100users/test_network.json"
    OUTPUT_FILE = "./outputs/profile_guided.json"

    # Generation settings
    MAX_NEW_TOKENS = 128
    SAVE_INTERVAL = 100
    MAX_PROMPT_LEN = 6000


def get_profile_prompt(context_str):
    """
    Stage 1: Extract user-specific simplification style from examples.
    """
    return (
        "You are an expert linguist.\n"
        "Analyze the simplification examples.\n"
        "Summarize the user's style in ONE sentence.\n\n"
        f"{context_str}\n\n"
        "### Analysis of User Style:"
    )


def get_generation_prompt(src, profile, context_str):
    """
    Stage 2: Generate simplified text guided by style and context.
    """
    prompt = (
        "You are a text simplification expert.\n"
        "Simplify the input based on the style guide.\n\n"
        f"### Style Guide:\n{profile}\n\n"
    )

    # Append few-shot context if available
    if context_str:
        prompt += f"{context_str}\n\n"

    # Append current task
    prompt += (
        f"### Current Source:\n{src}\n"
        "### Current Target:\n"
    )
    return prompt


def main():
    print("Loading personalmodel...")

    tokenizer = AutoTokenizer.from_pretrained(CONFIG.LLM_MODEL_PATH)

    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'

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

    print("Loading data...")
    with open(CONFIG.TEST_DATA_PATH, 'r') as f:
        data = json.load(f)

    results = []
    start_index = 0

    # Resume from checkpoint if output exists
    if os.path.exists(CONFIG.OUTPUT_FILE):
        try:
            with open(CONFIG.OUTPUT_FILE, 'r') as f:
                results = json.load(f)
            start_index = len(results)
            print(f"Resuming from index {start_index}")
        except:
            results = []

    print("Start inference...")

    for i in tqdm(range(start_index, len(data)), initial=start_index, total=len(data)):
        item = data[i]
        src = item['src']
        context = item.get('context', '')

        # -------- Stage 1: Profile Extraction --------
        if not context:
            user_profile = "Simplify the text."
        else:
            prompt_1 = get_profile_prompt(context)
            inputs_1 = tokenizer(prompt_1, return_tensors="pt").to("cuda")

            # Truncate long inputs to avoid OOM
            if inputs_1.input_ids.shape[1] > 3000:
                inputs_1.input_ids = inputs_1.input_ids[:, -3000:]
                inputs_1.attention_mask = inputs_1.attention_mask[:, -3000:]

            with torch.no_grad():
                gen_ids_1 = model.generate(
                    **inputs_1,
                    max_new_tokens=60,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=[
                        tokenizer.eos_token_id,
                        tokenizer.convert_tokens_to_ids("<|eot_id|>")
                    ]
                )

            # Extract generated profile
            full_output_1 = tokenizer.decode(gen_ids_1[0], skip_special_tokens=True)
            prompt_len_1 = len(tokenizer.decode(inputs_1.input_ids[0], skip_special_tokens=True))
            user_profile = full_output_1[prompt_len_1:].strip()

        # -------- Stage 2: Guided Generation --------
        prompt_2 = get_generation_prompt(src, user_profile, context)
        inputs_2 = tokenizer(prompt_2, return_tensors="pt").to("cuda")

        # Truncate long prompts
        if inputs_2.input_ids.shape[1] > CONFIG.MAX_PROMPT_LEN:
            inputs_2.input_ids = inputs_2.input_ids[:, -CONFIG.MAX_PROMPT_LEN:]
            inputs_2.attention_mask = inputs_2.attention_mask[:, -CONFIG.MAX_PROMPT_LEN:]

        with torch.no_grad():
            gen_ids_2 = model.generate(
                **inputs_2,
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

        full_output_2 = tokenizer.decode(gen_ids_2[0], skip_special_tokens=True)

        # Extract final prediction
        if "### Current Target:" in full_output_2:
            out_text = full_output_2.split("### Current Target:")[-1].strip()
        else:
            prompt_len_2 = len(tokenizer.decode(inputs_2.input_ids[0], skip_special_tokens=True))
            out_text = full_output_2[prompt_len_2:].strip()

        # Clean output
        if "\n" in out_text:
            out_text = out_text.split('\n')[0]
        if "###" in out_text:
            out_text = out_text.split('###')[0]

        results.append({
            "user_id": item['user_id'],
            "src": src,
            "tgt": item['tgt'],
            "prediction": out_text,
            "generated_profile": user_profile,
            "method": "Profile+Context Guided"
        })

        # Periodic saving
        if len(results) % CONFIG.SAVE_INTERVAL == 0:
            with open(CONFIG.OUTPUT_FILE, 'w') as f:
                json.dump(results, f, indent=4)

    # Final save
    with open(CONFIG.OUTPUT_FILE, 'w') as f:
        json.dump(results, f, indent=4)

    print("Done.")


if __name__ == "__main__":
    main()