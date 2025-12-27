from tqdm import tqdm
import tiktoken
import torch
import json
import urllib.request
from datasets import load_dataset

# TAKES THE PROMPT AS INPUT AND RETURNS OLLAMA RESPONSE
def query_model(prompt,model="llama3",url="http://localhost:11434/api/chat"):
    data = {"model":model  ,  "messages":[{"role":"user" , "content": prompt}]  ,  "options":{"seed": 123 , "temperature": 0 , "num_ctx": 2048}}
    payload = json.dumps(data).encode("utf-8")
    request = urllib.request.Request(url,data=payload,method="POST")
    request.add_header("Content-Type", "application/json")
    response_data = ""
    with urllib.request.urlopen(request) as response:
        while True:
            line = response.readline().decode("utf-8")
            if not line:break
            response_json = json.loads(line)
            response_data += response_json["message"]["content"]
    return response_data

# FORMATTING (INSTRUCTION + INPUT)
def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text

# FUNCTIONS 
from demo_run_architecture import (
    GPTModel,
    GPT_CONFIG_355M,
    generate,
    text_to_token_ids,
    token_ids_to_text
)

# STORING THE RESPONSES IN .json FILE
def run_generation(model, data, tag):
    results = []
    for entry in tqdm(data, desc=f"Generating ({tag})"):
        prompt = format_input(entry)
        idx = text_to_token_ids(prompt, tokenizer).to(device)
        with torch.no_grad(): out = generate(model=model,idx=idx,max_new_tokens=200,context_size=GPT_CONFIG_355M["context_length"],temperature=0.8,top_k=50)
        response = token_ids_to_text(out, tokenizer)[len(prompt):].strip()
        results.append({
            "instruction": entry["instruction"],
            "input": entry["input"],
            "output": entry["output"],
            "model_response": response
        })
    with open(f"eval_{tag}.json", "w") as f: json.dump(results, f, indent=2)
    return results

# EVAULATING WITH THE RESPONSES BY OLLAMA EVALUATION
def generate_model_scores(json_data, json_key, model="llama3"):
    scores = []
    for entry in tqdm(json_data, desc="Scoring entries"):
        prompt = (
            f"Given the input `{format_input(entry)}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{entry[json_key]}`"
            f" on a scale from 0 to 100, where 100 is the best score. "
            f"Respond with the integer number only."
        )
        score = query_model(prompt, model)
        try: scores.append(int(score))
        except ValueError:
            print(f"Could not convert score: {score}")
            continue
    return scores

device = torch.device("cpu")
print("Using device:", device)
tokenizer = tiktoken.get_encoding("gpt2")

# MODEL LOADING
def load_model(weights_path):
    model = GPTModel(GPT_CONFIG_355M)
    state_dict = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

base_model = load_model("gpt2_medium_pytorch.pth")
sft_model  = load_model("gpt2-medium-sft.pth")
data = load_dataset("tatsu-lab/alpaca", split="train[900:920]")
data = data.to_list()


if __name__ == "__main__":
    base_results = run_generation(base_model, data, "base")
    sft_results  = run_generation(sft_model, data, "sft")
    
    # UNCOMMENT THE BELOW TWO LINES IF ALREADY STORED THE RESPONSES
    # with open("eval_base.json") as f:
    #     base_results = json.load(f)
    # with open("eval_sft.json") as f:
    #     sft_results = json.load(f)

    base_scores = generate_model_scores(base_results, "model_response")
    sft_scores  = generate_model_scores(sft_results, "model_response")

    if base_scores: print("Base avg score:", sum(base_scores)/len(base_scores))
    if sft_scores: print("SFT  avg score:", sum(sft_scores)/len(sft_scores))
    
