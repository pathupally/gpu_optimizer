# 🧠 Auto GPU Memory Optimizer

A lightweight tool to prevent Out-Of-Memory (OOM) failures during transformer training by automatically tuning batch sizes and applying gradient checkpointing on-the-fly.

## ✨ Features
- **OOM Prediction Engine:** Analyzes memory growth trends to prevent crashes before they happen.
- **Smart Checkpointing:** Automatically applies `torch.utils.checkpoint` layer-by-layer when memory headroom is low.
- **Dynamic Batch Scaling:** Reduces batch size automatically if checkpointing isn't enough to save the run.
- **Universal Support:** Works on NVIDIA (CUDA), Apple Silicon (MPS), and CPU backends.

## 🚀 Quick Start

1. **Install dependencies:**
   ```bash
   pip install torch transformers
   ```

2. **Integrate into your training loop:**
   ```python
   from gpu_optimizer import GPUTuner

   # Initialize
   model = MyTransformer().to('cuda')
   tuner = GPUTuner(model, initial_batch_size=32)

   for step in range(steps):
       # Use the tuner's batch size
       current_bs = tuner.batch_size
       
       # ... forward/backward pass ...

       # Call at end of step to optimize for the next one
       tuner.optimize_if_needed()
   ```

3. **Run the demo:**
   ```bash
   python train_demo.py
   ```

## 🛠 How it Works
1. **Memory Profiling:** Tracks allocated vs. total memory every step.
2. **Velocity Tracking:** Calculates how fast memory is being consumed.
3. **Trigger:** If the engine predicts an OOM on the next step (>85% utilization), it first tries to enable gradient checkpointing for one layer at a time.
4. **Fallback:** If all layers are checkpointed and memory is still critical, it shrinks the batch size by 25% to preserve the training session.
