"""
Central configuration for the calibration training experiment.
Edit this file to change model, LoRA settings, and training hyperparameters.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class TrainingConfig:
    # --- Model ---
    model_name: str = "meta-llama/Llama-3.2-3B-Instruct"
    output_dir: str = "./calibrated-llama3.2-3b"

    # --- LoRA ---
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"]
    )

    # --- GRPO ---
    num_generations: int = 4        # completions per prompt; reduce to 2 if OOM
    temperature: float = 0.8        # diversity within generation group
    max_completion_length: int = 128

    # --- Training ---
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8   # effective batch = 2 * 8 = 16
    learning_rate: float = 1e-5
    num_train_epochs: int = 3
    seed: int = 42

    # --- Data ---
    n_train: int = 5000
    n_eval: int = 1000
    max_popularity: int | None = None
    min_popularity: int | None = 20000  # set e.g. 5000 to exclude questions model almost never gets right

    # --- Logging ---
    logging_steps: int = 10
    save_steps: int = 200
