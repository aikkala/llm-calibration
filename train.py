"""
LLM Calibration Training with GRPO
Trains a model to know what it doesn't know using PopQA + reward shaping.
"""

import logging
import torch
from datasets import load_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from reward import calibration_reward
from data import prepare_dataset
from config import TrainingConfig


def main():
    cfg = TrainingConfig()

    print(f"Loading model: {cfg.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # required for GRPO

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=cfg.lora_target_modules,
        lora_dropout=cfg.lora_dropout,
        task_type="CAUSAL_LM",
    )

    print("Preparing dataset...")
    train_dataset, eval_dataset = prepare_dataset(
        n_train=cfg.n_train,
        max_popularity=cfg.max_popularity,
        min_popularity=cfg.min_popularity,
        n_eval=cfg.n_eval,
        seed=cfg.seed,
    )
    print(f"  Train: {len(train_dataset)} examples")
    print(f"  Eval:  {len(eval_dataset)} examples")

    grpo_config = GRPOConfig(
        output_dir=cfg.output_dir,
        num_generations=cfg.num_generations,
        temperature=cfg.temperature,
        max_completion_length=cfg.max_completion_length,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        bf16=True,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        report_to="none",  # swap to "wandb" if you want tracking
    )

    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        reward_funcs=calibration_reward,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    print("Starting training...")
    trainer.train()

    print(f"Saving model to {cfg.output_dir}")
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
