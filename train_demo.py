"""Demo script showcasing memory auto-tuning during transformer training."""
import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2Model
from gpu_optimizer import GPUTuner, get_report

config = GPT2Config(n_layer=12, n_embd=768, n_head=12, vocab_size=50257)

def run():
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = GPT2Model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    tuner = GPUTuner(model, initial_batch_size=8)

    try:
        for step in range(1, 21):
            bs = tuner.batch_size
            ids = torch.randint(0, 50257, (bs, 512)).to(device)
            
            loss = model(ids).last_hidden_state.mean()
            loss.backward()
            
            optimizer.step()
            optimizer.zero_grad()

            tuner.step()
            
            if step > 5:
                _ = torch.randn(step * 50, 1024, 1024, device=device)

            if step % 2 == 0:
                print(f"Step {step:02} | Loss: {loss.item():.4f} | {get_report()}")

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("\nCRITICAL OOM")
        else:
            raise e

if __name__ == "__main__":
    run()
