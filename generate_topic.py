import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "existing_tools/ProfOlaf"))

from openai import OpenAI

SCRIPT_DIR = Path(__file__).parent
TOPICS_DIR = SCRIPT_DIR / "topics"

# ── Source material ────────────────────────────────────────────────────────────

RQS = """\
RQ1: What types of bias have been identified in the use of Large Language Models (LLMs) within Software Engineering contexts?
RQ1.1: Which types of bias are reported in relation to specific Software Engineering tasks (e.g., requirements engineering, coding, testing, and design)?
RQ1.2: Which LLM-based AI assistants are associated with the identified bias types in the selected literature?
RQ1.3: What sources or origins of bias in LLMs are reported in studies within Software Engineering contexts?
RQ1.4: What strategies or methods have been used to detect or evaluate bias in LLMs applied to Software Engineering tasks?
RQ1.5: What impacts of bias in LLM-based tools are reported in Software Engineering contexts?"""

SEARCH_STRING = """\
("software engineer*" OR "software develop*") AND
("LLM*" OR "Large Language Model*" OR "Artificial Intelligence" OR "AI" OR "GPT" OR "ChatGPT" OR "generative AI" OR "foundation model*") AND
("bias" OR "stereotype*" OR "diversity" OR "fairness" OR "discrimination") AND
("Program*" OR "Software testing" OR "Software mainten*" OR "SE" OR "Software lifecycle" OR "Software design*" OR "Code representation" OR "Code generation" OR "Code comment generation" OR "Code search" OR "Code localization" OR "Code completion" OR "Code summarization" OR "Method name generation" OR "Bug detection" OR "Bug localization" OR "Vulnerability detection" OR "Testing techniques" OR "Test case generation" OR "Program analysis" OR "Bug classification" OR "Defect prediction" OR "Program repair" OR "Code clone detection" OR "Bug report" OR "Software quality evaluation" OR "SATD detection" OR "Code smell detection" OR "Compiled-related" OR "Code review" OR "Software classification" OR "Code classification" OR "Code change" OR "Incident detection" OR "Requirement extraction" OR "Requirement traceability" OR "Requirement validation" OR "Effort cost prediction" OR "Mining GitHub" OR "Github mining" OR "Mining Stack Overflow" OR "SOmining" OR "Mining app" OR "App mining" OR "Mining tag" OR "Tag mining" OR "Developer-based mining")"""

IC_EC = """\
Inclusion Criteria:
IC01: Studies focused on bias within LLM-assisted software engineering tasks (e.g., Requirements Engineering, Architecture, Code Generation, Testing, Maintenance, Project Management).
IC02: Studies addressing bias in Software Engineering Education.
IC03: Research on bias detection within LLMs specifically targeting software engineering contexts (e.g., gender or nationality bias in code generation tools).
IC04: Studies investigating bias in SE recruitment or interviews.
IC05: Publications between 2017 and 2026.

Exclusion Criteria:
EC01: Papers not written in English.
EC02: Papers written in languages other than English.
EC03: Development of SE support tools without a focus on bias or fairness.
EC04: Studies in unrelated domains (e.g. ML, AI, medicine) without SE tasks.
EC05: General bias benchmarks without SE-specific tasks.
EC06: General evaluation of bias in LLMs without a direct link to software engineering practices.
EC07: Non-primary studies (e.g., editorials, keynotes, short papers under 4 pages).
EC08: Research discussing bias in SE that does not involve the use of LLMs."""

SOURCES = {
    "rqs": RQS,
    "search_string": SEARCH_STRING,
    "ic_ec": IC_EC,
    "all": f"Research Questions:\n{RQS}\n\nSearch String:\n{SEARCH_STRING}\n\nSelection Criteria:\n{IC_EC}",
}

SOURCE_LABELS = {
    "rqs": "Research Questions (RQs)",
    "search_string": "Search String",
    "ic_ec": "Inclusion/Exclusion Criteria (IC/EC)",
    "all": "RQs + Search String + IC/ECs",
}

# ── Prompt ─────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are helping design an automated screening process for a Systematic Literature Review (SLR).
Your task is to write a short topic description that captures the broad domain
of the SLR. This description will be used as a "desired topic" label when an LLM screens paper
titles and abstracts for relevance. The subsequent screening process will also use inclusion/exclusion
criteria to determine whether a paper is relevant, so there's no need to be too specific in the
topic description. The goal is to provide a broad, inclusive topic that captures the general 
domain of the SLR.
"""

def make_user_prompt(source_label: str, source_content: str) -> str:
    return f"""\
The following {source_label} describe a Systematic Literature Review on bias in LLMs for Software Engineering.

{source_content}

Write a broad, inclusive topic description (1-2 sentences) that captures the general domain of this SLR.
Output only the topic description, with no preamble or explanation."""


def generate_topic(source: str, model: str) -> str:
    base_url = os.getenv("OPENAI_BASE_URL") or None
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=base_url)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": make_user_prompt(SOURCE_LABELS[source], SOURCES[source])},
        ],
    )
    return response.choices[0].message.content.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, choices=list(SOURCES.keys()),
                        help="Source material to generate the topic from.")
    parser.add_argument("--model", default="gpt-4.1-mini")
    args = parser.parse_args()

    print(f"Generating topic from: {SOURCE_LABELS[args.source]}")
    print(f"Model: {args.model}\n")

    topic = generate_topic(args.source, args.model)

    print(f"Generated topic:\n  {topic}\n")

    TOPICS_DIR.mkdir(exist_ok=True)
    out_path = TOPICS_DIR / f"topic_{args.source}.txt"
    out_path.write_text(topic)
    print(f"Saved to: {out_path.relative_to(SCRIPT_DIR)}")


if __name__ == "__main__":
    main()
