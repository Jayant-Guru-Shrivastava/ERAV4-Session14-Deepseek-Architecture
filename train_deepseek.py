import argparse
import os
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer

from deepseek_model import SmolLM2Config, SmolLM2Model


class TextDataset(Dataset):
    def __init__(self, txt_path: str, tokenizer_name: str, block_size: int):
        text = Path(txt_path).read_text(encoding="utf-8")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)

        if self.tokenizer.eos_token_id is None:
            self.tokenizer.eos_token = self.tokenizer.sep_token or self.tokenizer.pad_token or "</s>"

        ids = self.tokenizer.encode(text, add_special_tokens=False)
        total_len = (len(ids) // block_size) * block_size
        self.ids = torch.tensor(ids[:total_len], dtype=torch.long)
        self.block_size = block_size

    def __len__(self):
        return self.ids.numel() // self.block_size

    def __getitem__(self, idx):
        start = idx * self.block_size
        end = start + self.block_size
        x = self.ids[start:end]
        return x, x.clone()


def save_checkpoint(path: str, model, optimizer, scaler, step: int):
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step,
    }
    torch.save(ckpt, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(path: str, model, optimizer, scaler) -> int:
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    return int(ckpt.get("step", 0))


def train(
    data_path: str,
    tokenizer_name: str = "HuggingFaceTB/cosmo2-tokenizer",
    batch_size: int = 4,
    gradient_accumulation_steps: int = 2,
    max_steps: int = 10000,
    lr: float = 3e-4,
    device: str = "cuda",
    save_checkpoint_path: Optional[str] = None,
    resume_checkpoint: Optional[str] = None,
    log_interval: int = 50,
    sample_interval: int = 500,
):
    # GPU Optimizations
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    cfg = SmolLM2Config()
    model = SmolLM2Model(cfg).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Compile model for speed (PyTorch 2.0+)
    try:
        model = torch.compile(model, mode="reduce-overhead")
        print("Model compiled with reduce-overhead mode")
    except Exception as e:
        print(f"torch.compile failed: {e}. Continuing without compilation.")

    dataset = TextDataset(data_path, tokenizer_name, block_size=cfg.max_position_embeddings)
    # Optimized DataLoader settings
    loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        drop_last=True,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )

    # AdamW with fused implementation for speed
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=lr, 
        betas=(0.9, 0.95), 
        eps=1e-8, 
        weight_decay=0.01,
        fused=True  # Faster on CUDA
    )
    
    # Use new AMP API
    scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())

    start_step = 0
    if resume_checkpoint is not None and os.path.exists(resume_checkpoint):
        print(f"Resuming from checkpoint: {resume_checkpoint}")
        start_step = load_checkpoint(resume_checkpoint, model, optimizer, scaler)
        print(f"Resumed from step {start_step}")

    model.train()
    global_step = start_step
    data_iter = iter(loader)

    print(f"Starting training from step {global_step} to {max_steps}")
    print(f"Effective batch size: {batch_size * gradient_accumulation_steps}")

    while global_step < max_steps:
        optimizer.zero_grad(set_to_none=True)
        
        total_loss = 0.0
        
        # Gradient accumulation loop
        for micro_step in range(gradient_accumulation_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            input_ids, labels = batch
            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # Use new autocast API
            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=torch.cuda.is_available()):
                logits, loss = model(input_ids, labels=labels)
                loss = loss / gradient_accumulation_steps  # Scale loss for accumulation

            scaler.scale(loss).backward()
            total_loss += loss.item()

        # Gradient clipping for stability
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        scaler.step(optimizer)
        scaler.update()

        global_step += 1

        if global_step % log_interval == 0 or global_step == 1:
            print(f"step {global_step}/{max_steps} | loss {total_loss:.4f}")

        if global_step % sample_interval == 0 or global_step == max_steps:
            model.eval()
            prompt_ids = input_ids[:1, :32]
            with torch.no_grad():
                generated = model.generate(prompt_ids, max_new_tokens=64, temperature=0.8, top_k=50)
            print(f"\n=== sample at step {global_step} ===")
            tokenizer = dataset.tokenizer
            text = tokenizer.decode(generated[0].tolist())
            print(text)
            print("=== end sample ===\n")
            model.train()

        # Save checkpoint periodically
        if global_step % 1000 == 0 and save_checkpoint_path is not None:
            save_checkpoint(save_checkpoint_path, model, optimizer, scaler, global_step)

    if save_checkpoint_path is not None:
        print(f"Saving final checkpoint to {save_checkpoint_path}")
        save_checkpoint(save_checkpoint_path, model, optimizer, scaler, global_step)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", type=str, required=True, help="Path to training text file")
    p.add_argument("--batch_size", type=int, default=4, help="Batch size per GPU")
    p.add_argument("--gradient_accumulation_steps", type=int, default=2, help="Gradient accumulation steps")
    p.add_argument("--max_steps", type=int, default=10000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--save_checkpoint_path", type=str, default="deepseek_checkpoint.pt")
    p.add_argument("--resume_checkpoint", type=str, default=None)
    args = p.parse_args()

    train(
        data_path=args.data_path,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        lr=args.lr,
        device=args.device,
        save_checkpoint_path=args.save_checkpoint_path,
        resume_checkpoint=args.resume_checkpoint,
    )


if __name__ == "__main__":
    main()
