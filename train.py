import math
import os
import time
from dataclasses import asdict, dataclass

import tiktoken
import torch
import wandb
from datasets import load_dataset
from huggingface_hub import HfApi
from tqdm import tqdm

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

batch_size = 16
gradient_accumulation_steps = 4
max_iters = 20000
learning_rate = 1e-3
decay_lr = True
warmup_iters = 200
lr_decay_iters = 20000
min_lr = 1e-4
eval_interval = 500
eval_iters = 20
log_interval = 10
out_dir = 'out'

wandb_project = "nano-mhc"
wandb_run_name = "cosmopedia-stories-run-1"
hf_repo_id = "ubermenchh/nano-mhc" 

def get_lr(it):
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)

def main():
    torch.manual_seed(1337)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Model init
    config = GPTConfig()
    model = MHCNanoGPT(config)
    model.to(device)
    
    # Initialize WandB
    if wandb_project:
        print(f"Initializing WandB project: {wandb_project}")
        wandb.init(
            project=wandb_project, 
            name=wandb_run_name, 
            config={
                **asdict(config),
                "batch_size": batch_size,
                "grad_accum": gradient_accumulation_steps,
                "max_iters": max_iters
            }
        )

    # Optimizer
    optimizer = model.configure_optimizers(weight_decay=1e-1, learning_rate=learning_rate, betas=(0.9, 0.95), device_type=device) if hasattr(model, 'configure_optimizers') else torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=1e-1)
    
    # Data loader
    print("Loading Cosmopedia (stories subset) dataset (streaming)...")

    full_dataset = load_dataset("HuggingFaceTB/cosmopedia", "stories", split="train", streaming=True)
    shuffled_dataset = full_dataset.shuffle(seed=42, buffer_size=10000)

    val_dataset = shuffled_dataset.take(5000)
    train_dataset = shuffled_dataset.skip(5000) 

    enc = tiktoken.get_encoding("gpt2")
    
    def data_generator(split_dataset):
        buffer = []
        for item in split_dataset:
            tokens = enc.encode_ordinary(item['text'])
            buffer.extend(tokens)
            while len(buffer) >= config.block_size + 1:
                yield torch.tensor(buffer[:config.block_size + 1], dtype=torch.long)
                buffer = buffer[config.block_size + 1:]
                
    train_iter = iter(data_generator(train_dataset))

    @torch.no_grad()
    def estimate_loss(eval_iters):
        model.eval()
        losses = torch.zeros(eval_iters)
        
        val_iter_local = iter(data_generator(val_dataset))
        
        for k in range(eval_iters):
            try:
                batch_data = [next(val_iter_local) for _ in range(batch_size)]
            except StopIteration:
                break
            
            batch_tensor = torch.stack(batch_data).to(device)
            X, Y = batch_tensor[:, :-1], batch_tensor[:, 1:]
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        model.train()
        return losses.mean()

    # Training loop
    X, Y = None, None
    t0 = time.time()

    pbar = tqdm(range(max_iters), desc="Training")
    
    for iter_num in pbar:
        try:
            batch_data = [next(train_iter) for _ in range(batch_size)]
        except StopIteration:
            train_iter = iter(data_generator(train_dataset))
            batch_data = [next(train_iter) for _ in range(batch_size)]
            
        batch_tensor = torch.stack(batch_data).to(device)
        X, Y = batch_tensor[:, :-1], batch_tensor[:, 1:]

        lr = get_lr(iter_num) if decay_lr else learning_rate
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        logits, loss = model(X, Y)
        loss.backward()
        
        if iter_num % gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        # Logging
        if iter_num % log_interval == 0:
            lossf = loss.item()
            dt = time.time() - t0
            t0 = time.time()
            
            if iter_num % eval_interval == 0:
                val_loss = estimate_loss(eval_iters)
                perplexity = math.exp(val_loss)
                
                print(f"\nStep {iter_num}: train loss {lossf:.4f}, val loss {val_loss:.4f}, ppl {perplexity:.2f}")
                
                if wandb_project:
                    wandb.log({
                        "iter": iter_num,
                        "train/loss": lossf,
                        "val/loss": val_loss,
                        "val/perplexity": perplexity,
                        "train/lr": lr,
                        "train/time_ms": dt * 1000,
                    })
            else:
                if wandb_project:
                    wandb.log({
                        "iter": iter_num,
                        "train/loss": lossf,
                        "train/lr": lr,
                        "train/time_ms": dt * 1000,
                    })

            pbar.set_description(f"Training (loss={lossf:.4f}, lr={lr:.2e})")

        if iter_num > 0 and iter_num % 1000 == 0:
            checkpoint_path = os.path.join(out_dir, f'ckpt_{iter_num}.pt')
            tqdm.write(f"Saving checkpoint to {checkpoint_path}")
            os.makedirs(out_dir, exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)

    # Final Save & Upload
    print("Training finished. Saving final model...")
    final_path = os.path.join(out_dir, 'final_model.pt')
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), final_path)

    if hf_repo_id:
        print(f"Uploading checkpoints to Hugging Face Hub: {hf_repo_id}")
        api = HfApi()
        try:
            api.create_repo(repo_id=hf_repo_id, exist_ok=True)
            api.upload_folder(
                folder_path=out_dir,
                repo_id=hf_repo_id,
                repo_type="model",
            )
            print("Upload complete!")
        except Exception as e:
            print(f"Error uploading to HF: {e}")

    if wandb_project:
        wandb.finish()

if __name__ == "__main__":
    main()