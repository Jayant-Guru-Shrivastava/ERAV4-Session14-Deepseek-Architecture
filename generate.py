import torch
import argparse
from transformers import AutoTokenizer
from deepseek_model import SmolLM2Config, SmolLM2Model

def generate_outputs(
    checkpoint_path: str,
    tokenizer_name: str = "HuggingFaceTB/cosmo2-tokenizer",
    num_outputs: int = 5,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
    device: str = "cuda"
):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Config and Model
    cfg = SmolLM2Config()
    model = SmolLM2Model(cfg).to(device)

    # Load Checkpoint
    print(f"Loading checkpoint from {checkpoint_path}...")
    try:
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded checkpoint from step {ckpt.get('step', 'unknown')}")
    except FileNotFoundError:
        print(f"Error: Checkpoint file '{checkpoint_path}' not found.")
        return
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return

    model.eval()

    # Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Generation Loop
    print(f"\nGenerating {num_outputs} outputs...\n")
    print("=" * 50)

    # Starting prompts (can be empty or specific)
    prompts = [
        "The king said",
        "Once upon a time",
        "In the dark forest",
        "To be or not to be",
        "The great battle"
    ]
    
    # Ensure we have enough prompts or reuse
    while len(prompts) < num_outputs:
        prompts.append("The")

    for i in range(num_outputs):
        prompt_text = prompts[i]
        input_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)
        
        with torch.no_grad():
            generated_ids = model.generate(
                input_ids, 
                max_new_tokens=max_new_tokens, 
                temperature=temperature, 
                top_k=top_k
            )
        
        output_text = tokenizer.decode(generated_ids[0].tolist(), skip_special_tokens=True)
        
        print(f"Output {i+1}:")
        print("-" * 20)
        print(output_text)
        print("=" * 50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="deepseek_checkpoint.pt", help="Path to model checkpoint")
    parser.add_argument("--num_outputs", type=int, default=5, help="Number of outputs to generate")
    args = parser.parse_args()

    generate_outputs(checkpoint_path=args.checkpoint, num_outputs=args.num_outputs)
