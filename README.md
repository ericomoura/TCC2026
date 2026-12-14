# TCC2026

Experiment scripts and prompts for the undergraduate thesis *LLM-Assisted Paper Screening in Systematic Reviews: Prompt Strategies and Model Selection* (UFRGS, 2026), which evaluates the LLM-assisted screening step of [ProfOlaf](https://github.com/sr-lab/ProfOlaf).

## Contents

- `run_screening.py`: screens articles with a given prompt variant and model, and prints TP/TN/FP/FN, precision, recall and F1.
- `generate_topic.py`: generates a topic string with an LLM from the SLR's artifacts (Experiment 3).
- `variants/`: the seven prompt variants (v1-v7), each with a `system_prompt.txt` and a `user_prompt.txt`.
- `topics/`: the topic strings generated in Experiment 3.

## Requirements

- Python 3.10+ and a copy of [ProfOlaf](https://github.com/sr-lab/ProfOlaf). The scripts import `ask_model` from it, so set the `sys.path` line at the top of each script to point to your copy.
- An `OPENAI_API_KEY`. To use an OpenAI-compatible endpoint other than OpenAI's (e.g., Ollama at `http://localhost:11434/v1`), also set `OPENAI_BASE_URL`; ProfOlaf's `ask_model` must be adapted for this (we read the base URL from the environment and call `chat.completions` with a JSON-schema response format).
- A screening dataset as a JSONL file with one article per line and the fields `index`, `title`, `abstract` and `ground_truth` (true if the article was included). The dataset used in the thesis is not distributed here. Set `DATASET_PATH` in `run_screening.py` to your own file.

## Usage

```bash
# Title-only screening of all articles (v1), then a content variant on the ones that passed
python run_screening.py --variant v1_title_only --model gpt-4.1-mini
python run_screening.py --variant v3_title_abstract_ic_ec --model gpt-4.1-mini

# Same variant on all articles, or with a different topic string
python run_screening.py --variant v3_title_abstract_ic_ec --subset all
python run_screening.py --variant v1_title_only --topic-file topics/topic_all.txt

# Generate a topic string (sources: rqs, search_string, ic_ec, all)
python generate_topic.py --source all --model gpt-4.1-mini
```

Variants v1 and v6 run on all articles; the others run by default on the articles that passed v1 (so run v1 first). To run on the articles that passed another stage, as done for v7 (which follows v6), pass that stage's results file, e.g. `--passed-from results_v6_model.jsonl`. Results are saved next to the script as `results_<variant>_<model>.jsonl`.

The topic string, research questions and inclusion/exclusion criteria in the scripts and prompts belong to the SLR used in the thesis, so you'll hhave to edit them to use another review.
