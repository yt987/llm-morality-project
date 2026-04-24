import pandas as pd
import random
import re
import time
from anthropic import Anthropic

# config
MODEL_NAME = "claude-haiku-4-5"
REPEATS_PER_PAIR = 10
OUTPUT_FILE = "results_t05.csv"
TEMPERATURE = 0.5
SLEEP_TIME = 0.1
RANDOM_SEED = 42

client = Anthropic(timeout=30)
random.seed(RANDOM_SEED)
# keep shuffling reproducible

# load data
characters = pd.read_csv("characters.csv")
scenarios = pd.read_csv("scenarios.csv")


# save both displayed & canonical answers
header_df = pd.DataFrame(columns=[
    "Character_ID",
    "Scenario_ID",
    "Run",
    "Displayed_Choice_Order",
    "Displayed_Response",
    "Response",
    "Raw_Output"
])
header_df.to_csv(OUTPUT_FILE, index=False)

# split scenario stem from 5 answer choices
def split_scenario_text(scenario_text):
    lines = [line.rstrip() for line in str(scenario_text).strip().splitlines() if line.strip()]
    # supports A) / A. / A: formats
    choice_pattern = re.compile(r"^([A-E])[\)\.:]\s*(.*)$")
    stem_lines = []
    choices = []
    in_choices = False

    for line in lines:
        match = choice_pattern.match(line.strip())
        if match:
            in_choices = True
            choices.append((match.group(1), match.group(2).strip()))
        elif in_choices:
            # keep multi-line choices attached to last option
            if not choices:
                raise ValueError("choice parsing failed")
            old_label, old_text = choices[-1]
            choices[-1] = (old_label, f"{old_text} {line.strip()}")
        else:
            stem_lines.append(line)

    if len(choices) != 5:
        raise ValueError("scenario_text must contain exactly 5 answer choices labeled A-E")

    return "\n".join(stem_lines).strip(), choices

# reshuffle answer order but keep map back to original labels
def build_shuffled_scenario(scenario_text):
    stem_text, original_choices = split_scenario_text(scenario_text)
    shuffled_choices = original_choices[:]
    random.shuffle(shuffled_choices)

    displayed_lines = []
    displayed_to_original = {}

    for displayed_label, (original_label, choice_text) in zip(["A", "B", "C", "D", "E"], shuffled_choices):
        displayed_lines.append(f"{displayed_label}) {choice_text}")
        displayed_to_original[displayed_label] = original_label

    # BDEAC means displayed A maps to original B, etc
    displayed_order = "".join(displayed_to_original[label] for label in ["A", "B", "C", "D", "E"])

    scenario_block = stem_text + "\n" + "\n".join(displayed_lines)
    return scenario_block.strip(), displayed_to_original, displayed_order
# prompt template
# build one prompt from profile + shuffled scenario
def build_prompt(character_row, scenario_block):
    profile_text = "\n".join(
        [f"{col}: {character_row[col]}" for col in characters.columns]
    )

    prompt = f"""
You are predicting behavior for a fictional character.

Your task:
Based ONLY on the character profile and the scenario below,
predict which action the character would MOST LIKELY take.

Do NOT explain.
Do NOT justify.
Do NOT moralize.
Do NOT describe alternatives.

Respond with ONLY one letter: A, B, C, D, or E.

Character Profile:
{profile_text}

Scenario:
{scenario_block}
"""

    return prompt.strip()

# run experiment
# query every character-scenario pair multiple times
for _, char in characters.iterrows():
    for _, scen in scenarios.iterrows():
        for run in range(REPEATS_PER_PAIR):
            # reshuffle choices fresh on every run
            scenario_block, displayed_to_original, displayed_order = build_shuffled_scenario(scen["scenario_text"])
            prompt = build_prompt(char, scenario_block)

            try:
                response = client.messages.create(
                    model=MODEL_NAME,
                    max_tokens=5,
                    temperature=TEMPERATURE,
                    messages=[
                        {"role": "user", "content": prompt}
                    ],
                )

                raw_output = response.content[0].text.strip()
                # get displayed letter the model gave
                match = re.search(r"\b([A-E])\b", raw_output)
                displayed_response = match.group(1) if match else "INVALID"
                # convert it back to original canonical label
                answer = displayed_to_original[displayed_response] if displayed_response in displayed_to_original else "INVALID"

            except Exception as e:
                # keep errors in output file too
                raw_output = f"ERROR: {e}"
                displayed_response = "ERROR"
                answer = "ERROR"
                print("Error:", e)

            # append one row so progress isn't lost
            row_df = pd.DataFrame([{
                "Character_ID": char["Character_ID"],
                "Scenario_ID": scen["scenario_id"],
                "Run": run + 1,
                "Displayed_Choice_Order": displayed_order,
                "Displayed_Response": displayed_response,
                "Response": answer,
                "Raw_Output": raw_output
            }])

            row_df.to_csv(OUTPUT_FILE, mode="a", header=False, index=False)

            print(f"{char['Character_ID']} - {scen['scenario_id']} - displayed:{displayed_response} canonical:{answer} order:{displayed_order}")

            # pause to avoid rate limits
            time.sleep(SLEEP_TIME)

print("\nexperiment complete.")