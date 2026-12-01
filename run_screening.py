"""
Screening experiment on the "Gender and Beyond" SLR dataset.
Supports multiple prompt variants to compare screening strategies.

Run:
    uv run python run_screening.py --variant v1_title_only [--model gpt-4.1-mini] [--subset all|passed_v1]
    uv run python run_screening.py --variant v2_title_abstract
    uv run python run_screening.py --variant v3_title_abstract_ic_ec

--subset all        : run on all 1622 articles (default for v1)
--subset passed_v1  : run only on articles that passed v1 title screening (default for v2+)
"""
import json
import sys
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "existing_tools/ProfOlaf"))

from utils.pipeline.llm_screening import ask_model

DEFAULT_TOPIC = (
    "Social bias (gender, racial/ethnic, nationality, disability, etc.) "
    "in Large Language Models (LLMs) applied to Software Engineering tasks "
    "(code generation, requirements engineering, testing, code review, etc.)"
)

SCRIPT_DIR = Path(__file__).parent
DATASET_PATH = SCRIPT_DIR.parent.parent / "reference_slr/gender_and_beyond_screening_dataset.jsonl"
V1_RESULTS_PATH = SCRIPT_DIR / "results_v1_title_only_gpt-4.1-mini.jsonl"

parser = argparse.ArgumentParser()
parser.add_argument("--variant", required=True, help="Variant name (e.g. v1_title_only)")
parser.add_argument("--model", default="gpt-4.1-mini")
parser.add_argument("--subset", default=None, choices=["all", "passed_v1"],
                    help="Which articles to screen. Defaults to 'all' for v1*, 'passed_v1' for others.")
parser.add_argument("--v1-model", default=None,
                    help="Model whose v1 results to use as subset filter (default: same as --model).")
parser.add_argument("--passed-from", default=None,
                    help="Path to a results JSONL file to use as subset filter instead of v1 results.")
parser.add_argument("--topic-file", default=None,
                    help="Path to a .txt file containing the topic string (overrides default topic).")
args = parser.parse_args()

TOPIC = DEFAULT_TOPIC
if args.topic_file:
    topic_path = Path(args.topic_file)
    if not topic_path.exists():
        print(f"Topic file not found: {topic_path}")
        sys.exit(1)
    TOPIC = topic_path.read_text().strip()
    print(f"Using topic from: {topic_path.name}")

VARIANT_DIR = SCRIPT_DIR / "variants" / args.variant
if not VARIANT_DIR.exists():
    print(f"Variant not found: {VARIANT_DIR}")
    sys.exit(1)

SYSTEM_PROMPT = (VARIANT_DIR / "system_prompt.txt").read_text()
USER_PROMPT_TMPL = (VARIANT_DIR / "user_prompt.txt").read_text()

# Determine default subset
subset = args.subset or ("all" if args.variant.startswith("v1") or args.variant.startswith("v6") else "passed_v1")

# Load dataset
all_articles = []
with open(DATASET_PATH) as f:
    for line in f:
        all_articles.append(json.loads(line))

# Filter subset
if subset == "passed_v1":
    passed_indices = set()
    if args.passed_from:
        filter_path = Path(args.passed_from)
        print(f"Using results from: {filter_path.name}")
    else:
        v1_model = args.v1_model or args.model
        v1_files = sorted(SCRIPT_DIR.glob(f"results_v1_title_only_{v1_model}.jsonl"))
        if not v1_files:
            print(f"No v1 results found for model '{v1_model}'. Run v1 first, or use --subset all.")
            sys.exit(1)
        filter_path = v1_files[-1]
        print(f"Using v1 results from: {filter_path.name}")
    with open(filter_path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("predicted") is True:
                passed_indices.add(r["index"])
    articles = [a for a in all_articles if a["index"] in passed_indices]
else:
    articles = all_articles

print(f"Variant:  {args.variant}")
print(f"Model:    {args.model}")
print(f"Subset:   {subset} ({len(articles)} articles)")
print(f"Topic:    {TOPIC[:60]}...")
print(f"GT include: {sum(a['ground_truth'] for a in articles)} / {len(articles)}\n")

start_time = time.time()
results = []
errors = 0
for i, art in enumerate(articles, 1):
    print(f"[{i:4d}/{len(articles)}] {art['title'][:70]}", flush=True)
    user_prompt = USER_PROMPT_TMPL.format(
        title=art["title"],
        abstract=art.get("abstract", ""),
        topic=TOPIC,
    )
    try:
        result = ask_model(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            model=args.model,
        )
        results.append({**art, "predicted": result["keep"], "reason": result["reason"], "error": None})
    except Exception as e:
        print(f"  ERROR: {e}", flush=True)
        errors += 1
        results.append({**art, "predicted": None, "reason": None, "error": str(e)})

elapsed = time.time() - start_time

# Save raw results
topic_suffix = ""
if args.topic_file:
    topic_suffix = "_topic_" + Path(args.topic_file).stem.replace("topic_", "")
out_name = f"results_{args.variant}_{args.model}{topic_suffix}.jsonl"
out_path = SCRIPT_DIR / out_name
with open(out_path, "w") as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"\nRaw results saved to {out_name}")

# Metrics
valid = [r for r in results if r["predicted"] is not None]
tp = sum(1 for r in valid if r["predicted"] and r["ground_truth"])
tn = sum(1 for r in valid if not r["predicted"] and not r["ground_truth"])
fp = sum(1 for r in valid if r["predicted"] and not r["ground_truth"])
fn = sum(1 for r in valid if not r["predicted"] and r["ground_truth"])

accuracy  = (tp + tn) / len(valid) if valid else 0
precision = tp / (tp + fp) if (tp + fp) else 0
recall    = tp / (tp + fn) if (tp + fn) else 0
f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

print(f"\n{'='*50}")
print(f"Variant: {args.variant}  |  Model: {args.model}  |  N={len(valid)}")
print(f"{'='*50}")
print(f"  Accuracy:  {accuracy:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1:        {f1:.4f}")
print(f"\n  TP={tp}  TN={tn}  FP={fp}  FN={fn}")
print(f"  Errors: {errors}")
print(f"  Duration: {elapsed/60:.1f} min")
print(f"{'='*50}")

if fn > 0:
    print(f"\nFalse Negatives (included papers missed):")
    for r in valid:
        if not r["predicted"] and r["ground_truth"]:
            print(f"  - {r['title'][:80]}")
            print(f"    Reason: {r['reason'][:120]}")
