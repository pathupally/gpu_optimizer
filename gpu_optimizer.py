"""Core library for automatic GPU memory optimization and OOM prediction."""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import gc
from typing import List, Dict
from dataclasses import dataclass

@dataclass(frozen=True)
class MemoryStats:
    """Container for GPU memory allocation and total capacity."""
    allocated: float
    total: float
    
    @property
    def utilization(self) -> float:
        return (self.allocated / self.total) * 100 if self.total > 0 else 0

class MemoryProfiler:
    """Provides cross-platform GPU memory statistics for CUDA and MPS."""
    def __init__(self):
        self.backend = "cpu"
        if torch.cuda.is_available():
            self.backend = "cuda"
        elif hasattr(torch, "backends") and torch.backends.mps.is_available():
            self.backend = "mps"

    @property
    def stats(self) -> MemoryStats:
        if self.backend == "cuda":
            alloc = torch.cuda.memory_allocated() / 1024**2
            total = torch.cuda.get_device_properties(0).total_memory / 1024**2
        elif self.backend == "mps":
            alloc = torch.mps.current_allocated_memory() / 1024**2
            try:
                total = torch.mps.recommended_max_memory() / 1024**2
            except:
                total = 16384.0
        else:
            alloc, total = 0.0, 8192.0
        return MemoryStats(alloc, total)

class OOMEngine:
    """Predicts OOM events by analyzing memory growth velocity."""
    def __init__(self, threshold: float = 0.85):
        self.threshold = threshold
        self.history = []
        self.max_history = 5

    def predict(self, current_alloc: float, total_mem: float) -> bool:
        self.history.append(current_alloc)
        if len(self.history) > self.max_history:
            self.history.pop(0)
        if len(self.history) < 2:
            return False
        velocities = [self.history[i] - self.history[i-1] for i in range(1, len(self.history))]
        avg_velocity = sum(velocities) / len(velocities)
        return (current_alloc + avg_velocity) > (total_mem * self.threshold)

class GPUTuner:
    """Manages dynamic batch scaling and gradient checkpointing."""
    def __init__(self, model: nn.Module, initial_batch_size: int):
        self.model = model
        self.batch_size = initial_batch_size
        self.profiler = MemoryProfiler()
        self.oom_engine = OOMEngine()
        self.layers = self._find_layers()
        self.current_checkpoint_idx = 0

    def _find_layers(self) -> List[nn.Module]:
        for name, module in self.model.named_modules():
            if isinstance(module, nn.ModuleList):
                return module
        return []

    def step(self) -> int:
        s = self.profiler.stats
        if self.oom_engine.predict(s.allocated, s.total):
            if self.current_checkpoint_idx < len(self.layers):
                self._apply_checkpointing()
            else:
                self.batch_size = max(1, int(self.batch_size * 0.75))
            torch.cuda.empty_cache()
            gc.collect()
        return self.batch_size

    def _apply_checkpointing(self):
        if not self.layers: return
        layer = self.layers[self.current_checkpoint_idx]
        orig = layer.forward
        def wrapped(*args, **kwargs):
            return checkpoint(orig, *args, use_reentrant=False, **kwargs)
        layer.forward = wrapped
        self.current_checkpoint_idx += 1

def get_report() -> str:
    s = MemoryProfiler().stats
    return f"GPU: {s.allocated:.1f}MB / {s.total:.1f}MB ({s.utilization:.1f}%)"
