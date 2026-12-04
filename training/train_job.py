# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "transformers>=4.51",
#   "trl>=0.20",
#   "peft",
#   "datasets",
#   "accelerate",
#   "huggingface_hub",
#   "sentencepiece",
#   "protobuf",
#   "numpy",
# ]
# ///
"""LoRA-distil qwen3:4b-instruct's grounded answers into Qwen3-1.7B, on HF Jobs.

    hf jobs uv run training/train_job.py --flavor l4x1 --timeout 1h --secrets HF_TOKEN \
        -- --epochs 3 --repo gztes/recall-qwen3-1.7b

Steps: load the private dataset, train a LoRA with loss on the answer only
(prompt/completion format), merge it into the base model, convert to a q8_0 GGUF
with llama.cpp's converter, and push adapter + GGUF to a private model repo.
"""

import argparse
import io
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

BASE = "Qwen/Qwen3-1.7B"
MAX_LEN = 6144  # longest example is ~4k tokens; never truncate, or the answer is cut off

p = argparse.ArgumentParser()
p.add_argument("--dataset", default="gztes/recall-distill")
p.add_argument("--repo", default="gztes/recall-qwen3-1.7b")
p.add_argument("--epochs", type=float, default=3)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--rank", type=int, default=16)
args = p.parse_args()

# --- data: prompt = system + sources + question, completion = the teacher's answer.
# With prompt/completion data TRL computes the loss on the completion only.
raw = load_dataset(args.dataset, data_files="train.jsonl", split="train")
ds = raw.map(lambda r: {"prompt": r["messages"][:2], "completion": r["messages"][2:]},
             remove_columns=raw.column_names)
tok = AutoTokenizer.from_pretrained(BASE)
ds = ds.filter(lambda r: len(tok.apply_chat_template(r["prompt"] + r["completion"])) <= MAX_LEN)
split = ds.train_test_split(test_size=0.1, seed=0) if len(ds) >= 30 else {"train": ds, "test": None}
steps = -(-len(split["train"]) // 8) * args.epochs
print(f"examples: train {len(split['train'])}, eval {len(split['test']) if split['test'] else 0}")

# --- train
trainer = SFTTrainer(
    model=BASE,
    train_dataset=split["train"],
    eval_dataset=split["test"],
    peft_config=LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                           target_modules="all-linear", task_type="CAUSAL_LM"),
    args=SFTConfig(
        output_dir="out",
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.05 * steps)),  # warmup_ratio is gone in new transformers
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        bf16=True,
        max_length=MAX_LEN,
        completion_only_loss=True,
        logging_steps=2,
        eval_strategy="epoch" if split["test"] else "no",
        save_strategy="no",
        report_to="none",
        model_init_kwargs={"dtype": torch.bfloat16},
    ),
)
trainer.train()

# --- merge the LoRA into the base weights and save a plain HF model
api = HfApi()
api.create_repo(args.repo, private=True, exist_ok=True)
trainer.model.save_pretrained("adapter")
api.upload_folder(repo_id=args.repo, folder_path="adapter", path_in_repo="adapter")

merged = trainer.model.merge_and_unload()
merged.save_pretrained("merged", safe_serialization=True)
tok.save_pretrained("merged")
del merged, trainer
torch.cuda.empty_cache()

# --- GGUF for Ollama, with llama.cpp's own converter (zip download: the image may lack git)
zip_bytes = urllib.request.urlopen("https://github.com/ggml-org/llama.cpp/archive/refs/heads/master.zip").read()
zipfile.ZipFile(io.BytesIO(zip_bytes)).extractall("llamacpp")
root = next(Path("llamacpp").iterdir())
subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(root / "gguf-py")], check=False)
subprocess.run([sys.executable, str(root / "convert_hf_to_gguf.py"), "merged",
                "--outfile", "recall-qwen3-1.7b-q8_0.gguf", "--outtype", "q8_0"], check=True)
api.upload_file(repo_id=args.repo, path_or_fileobj="recall-qwen3-1.7b-q8_0.gguf",
                path_in_repo="recall-qwen3-1.7b-q8_0.gguf")
print(f"done: https://huggingface.co/{args.repo}")
