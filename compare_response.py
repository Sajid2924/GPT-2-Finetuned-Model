import json

# Load previously generated outputs
with open("eval_base.json", "r") as f:
    base_results = json.load(f)

with open("eval_sft.json", "r") as f:
    sft_results = json.load(f)

# Pick an index to inspect
i =16

print("\n INSTRUCTION : ")
print(base_results[i]["instruction"])

if base_results[i]["input"]:
    print("\n INPUT : ")
    print(base_results[i]["input"])

print("\n ACTUAL OUTPUT : ")
print(base_results[i]["output"])

print("\n PRE-TRAINED MODEL RESPONSE : ")
print(base_results[i]["model_response"])

print("\n FINETUNED MODEL RESPONSE : ")
print(sft_results[i]["model_response"])
