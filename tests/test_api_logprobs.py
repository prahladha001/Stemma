"""Step-by-step verification: API log_probs extraction for MCQ choices."""

import os
import sys

# Load .env
from pathlib import Path
env_path = Path(__file__).resolve().parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip())

import openai
from stemma.method.shared.logits_api import match_choice_logprobs, NO_CHOICE_LOGPROB

# --- Config ---
HF_TOKEN = os.environ.get("HF_TOKEN", "")
MODEL_ID = "Qwen/Qwen2.5-72B-Instruct"
BASE_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_ID}/v1"
TOP_LOGPROBS = 20

# --- Test prompt (simple MCQ) ---
PROMPT = (
    "Read the following multiple-choice question carefully. "
    "Choose the best answer from the listed options.\n"
    "Question: What is the capital of France?\n"
    "A. Berlin\n"
    "B. Paris\n"
    "C. Madrid\n"
    "D. Rome\n"
    "Answer with only one option label from A, B, C, D.\n"
    "Answer:"
)
CHOICE_LABELS = ["A", "B", "C", "D"]


def main():
    if not HF_TOKEN:
        print("ERROR: HF_TOKEN not set. Add it to .env or export it.")
        sys.exit(1)

    client = openai.OpenAI(base_url=BASE_URL, api_key=HF_TOKEN)

    print(f"Model:  {MODEL_ID}")
    print(f"URL:    {BASE_URL}")
    print(f"Top-N:  {TOP_LOGPROBS}")
    print(f"Prompt: {PROMPT[:80]}...")
    print()

    # Step 1: Raw API call
    print("=" * 60)
    print("STEP 1: Raw API call with logprobs=True")
    print("=" * 60)
    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=[{"role": "user", "content": PROMPT}],
        max_tokens=1,
        temperature=0.0,
        logprobs=True,
        top_logprobs=TOP_LOGPROBS,
    )

    choice = response.choices[0]
    generated_token = choice.message.content
    print(f"Generated token: {generated_token!r}")
    print()

    # Step 2: Inspect top logprobs
    print("=" * 60)
    print("STEP 2: Top logprobs from API response")
    print("=" * 60)
    content_logprobs = choice.logprobs.content
    if not content_logprobs:
        print("ERROR: No logprobs returned!")
        sys.exit(1)

    top_lps = content_logprobs[0].top_logprobs
    print(f"{'Rank':<6} {'Token':<15} {'LogProb':<15} {'Prob':<15}")
    print("-" * 51)
    import math
    for i, lp in enumerate(top_lps):
        prob = math.exp(lp.logprob)
        is_choice = lp.token.strip().upper() in CHOICE_LABELS
        marker = " <-- CHOICE" if is_choice else ""
        print(f"{i+1:<6} {lp.token!r:<15} {lp.logprob:<15.6f} {prob:<15.6f}{marker}")
    print()

    # Step 3: Our matching function
    print("=" * 60)
    print("STEP 3: match_choice_logprobs() output")
    print("=" * 60)
    top_logprobs_dict = {lp.token: lp.logprob for lp in top_lps}
    result = match_choice_logprobs(top_logprobs_dict, CHOICE_LABELS)

    print(f"{'Label':<10} {'LogProb':<15} {'Prob':<15} {'Status'}")
    print("-" * 50)
    for label, lp in zip(CHOICE_LABELS, result):
        if lp <= NO_CHOICE_LOGPROB:
            print(f"{label:<10} {'N/A':<15} {'N/A':<15} MISSING from top-{TOP_LOGPROBS}")
        else:
            prob = math.exp(lp)
            print(f"{label:<10} {lp:<15.6f} {prob:<15.6f} OK")

    # Summary
    print()
    found = sum(1 for lp in result if lp > NO_CHOICE_LOGPROB)
    print(f"Result: {found}/{len(CHOICE_LABELS)} choice labels found in top-{TOP_LOGPROBS} logprobs")
    if found == len(CHOICE_LABELS):
        print("PASS: All choice labels have log_probs!")
    else:
        missing = [l for l, lp in zip(CHOICE_LABELS, result) if lp <= NO_CHOICE_LOGPROB]
        print(f"WARN: Missing labels: {missing}")


if __name__ == "__main__":
    main()
