import modal

app = modal.App("mhc-nanogpt-cosmopedia")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch", 
        "transformers", 
        "datasets", 
        "tiktoken", 
        "tqdm", 
        "huggingface_hub", 
        "wandb",
        "numpy",
        "safetensors" # Added for HF compatibility if needed
    )
    .add_local_dir(".", remote_path="/root/mhc_project", ignore=[".venv", "__pycache__", "*.git", "*.pt", "out"])
)

volume = modal.Volume.from_name("mhc-checkpoints", create_if_missing=True)

@app.function(
    gpu="A100",
    image=image,
    timeout=86400,
    volumes={"/root/mhc_project/out": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("wandb-secret")
    ]
)
def train():
    import os
    import subprocess
    
    os.chdir("/root/mhc_project")
    
    print("Starting training...")
    subprocess.run(["python", "-u", "train.py"], check=True)

@app.function(
    gpu="A100",
    image=image,
    secrets=[modal.Secret.from_name("huggingface-secret")]
)
def inference(prompt: str, max_new_tokens: int = 200):
    import os
    import sys
    from dataclasses import dataclass

    import tiktoken
    import torch
    from huggingface_hub import hf_hub_download

    os.chdir("/root/mhc_project")
    sys.path.append("/root/mhc_project")

    from mhc_nanogpt import MHCNanoGPT
    @dataclass
    class GPTConfig:
        block_size: int = 1024
        vocab_size: int = 50304
        n_layer: int = 12
        n_head: int = 12
        n_embd: int = 768
        dropout: float = 0.0
        bias: bool = False
        n_streams: int = 4

    print(f"Generating from prompt: '{prompt}'")
    device = "cuda"
    
    # Load Model
    config = GPTConfig()
    model = MHCNanoGPT(config)
    
    # Download from HF
    repo_id = "ubermenchh/nano-mhc"
    print(f"Downloading model from {repo_id}...")
    try:
        model_path = hf_hub_download(repo_id=repo_id, filename="final_model.pt")
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
    except Exception as e:
        print(f"Error loading model: {e}")
        return "Error loading model."

    model.to(device)
    model.eval()
    
    # Tokenize
    enc = tiktoken.get_encoding("gpt2")
    input_ids = torch.tensor(enc.encode(prompt), dtype=torch.long).unsqueeze(0).to(device)
    
    # Generate
    # Simple generation loop
    for _ in range(max_new_tokens):
        # crop context if needed
        idx_cond = input_ids[:, -config.block_size:]
        
        with torch.no_grad():
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :] # get last step
            probs = torch.nn.functional.softmax(logits, dim=-1)
            
            # Sample
            idx_next = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat((input_ids, idx_next), dim=1)
            
    output_text = enc.decode(input_ids[0].tolist())
    return output_text

@app.local_entrypoint()
def main():
    train.remote()

@app.local_entrypoint()
def run_inference(prompt: str = "Once upon a time"):
    print(f"Running inference for: {prompt}")
    result = inference.remote(prompt)
    print("\n" + "="*40)
    print(result)
    print("="*40 + "\n")