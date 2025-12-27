import json

# Load already-generated outputs
with open("eval_base.json", "r") as f:
    base_results = json.load(f)

with open("eval_sft.json", "r") as f:
    sft_results = json.load(f)

# Pick an index to inspect
i =16  # change this to 1,2,3,...

print("\n================ INSTRUCTION ================\n")
print(base_results[i]["instruction"])

if base_results[i]["input"]:
    print("\n================ INPUT ================\n")
    print(base_results[i]["input"])

print("\n================ GOLD OUTPUT ================\n")
print(base_results[i]["output"])

print("\n================ BASE MODEL RESPONSE ================\n")
print(base_results[i]["model_response"])

print("\n================ SFT MODEL RESPONSE ================\n")
print(sft_results[i]["model_response"])
