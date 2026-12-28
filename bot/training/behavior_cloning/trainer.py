"""Behavior cloning: teach Eevee to copy the moves human players made.

    python bot/training/train.py bc --max-shards 2 --epochs 1   # quick try
    python bot/training/train.py bc                             # everything

Used for testing. Actual training did not occur via running this file on my computer
but on a Google Colab and connected to a Google Drive with all of the data

The best policy of a run is saved to bot/models/bc_runs/<run name>/best_bc_policy.pt. To make Eevee
play with it (and PPO start from it), copy it over bot/training/behavior_cloning/best_bc_policy.pt.
Running this file directly only does a quick check; train.py starts the training.
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from bot.data.encoder import BattleStateEncoder, BCPolicy, FieldEncoder, PokemonEncoder, SharedEmbedding
from bot.data.optimizeLoadData import FastDataLoader, FastDataSet, load_example_batch, pack_compact_batch
from bot.training.common.paths import BC_DATA_DIR, BC_RUNS_DIR

EPOCHS = 3
LEARNING_RATE = 3e-4
MINIBATCH_SIZE = 1024 # mini batch size to ensure weights are update frequently enough 
TRAIN_WORKERS = 6
EVAL_WORKERS = 3
CHECKPOINT_NAME = "best_bc_policy.pt"


def slice_batch(batch, start_idx, end_idx):
    """Recursively slices nested dictionaries of tensors."""
    if isinstance(batch, torch.Tensor):
        return batch[start_idx:end_idx]
    elif isinstance(batch, dict):
        return {k: slice_batch(v, start_idx, end_idx) for k, v in batch.items()}
    return batch


def move_to_device(batch, device):

    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True) # occurs asynchrousnly

    #recursively go back for each dictionary value
    elif isinstance(batch, dict):
        return {key: move_to_device(value, device) for key, value in batch.items()}

    return batch # something else


def build_model() -> BCPolicy:
    shared_embed = SharedEmbedding(vocab_size=2541, embed_dim=32)  # built ONCE
    pokemon_encoder = PokemonEncoder(shared_embed, numeric_dim=18)
    field_encoder = FieldEncoder(shared_embed, numeric_dim=11)      # same instance passed in
    state_encoder = BattleStateEncoder(field_encoder, pokemon_encoder, num_bench=5, num_opp_revealed=5)

    return BCPolicy(state_encoder, action_dim=13, hidden_dim=256)


def build_optimizer(model: nn.Module, lr: float = LEARNING_RATE) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, eps=1e-9)


def build_loss() -> nn.Module:
    return torch.nn.CrossEntropyLoss(ignore_index=-1)


def load_datasets(data_dir: str | Path, max_shards: int | None = None) -> tuple[FastDataSet, FastDataSet]:
    """The training and evaluation shards. max_shards limits each of them."""
    dl = FastDataLoader(data_dir=str(data_dir) + os.sep)  # it adds "*.pt" right behind the folder
    return FastDataSet(dl.train_files[:max_shards]), FastDataSet(dl.eval_files[:max_shards])


def make_loader(dataset: FastDataSet, workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        # batch_size=None: each .pt chunk is already a stacked batch; don't add a leading dim
        batch_size=None, #since PyTorch batch_size=1 adds a 1 dimension to my tensor :P
        shuffle=True,        # Shuffles which chunk is loaded
        num_workers=workers,
        pin_memory=True
    )


def train_epoch(model: BCPolicy, train_loader: DataLoader, optimizer: torch.optim.Optimizer,
                loss_fn: nn.Module, device: str, mini_batch_size: int, epoch: int) -> tuple[float, int]:
    """One pass over the training shards. Returns the average loss and the number of mini batches."""
    model.train()
    running_loss = 0.0
    n_train_batches = 0

    for j, batch in enumerate(train_loader):
        # Chunk stays compact (uint16/int8/float16) on CPU.
        # Cast to long/float32 only after slicing so RAM/VRAM don't 4-8x the full 20k rows.
        size = batch["action_label"].shape[0] #get the size of the batch

        for start_idx in range(0, size, mini_batch_size): # run a for loop on the mini batches            
            end_idx = start_idx + mini_batch_size
            mini_batch = pack_compact_batch(slice_batch(batch, start_idx, end_idx))
            mini_batch = move_to_device(mini_batch, device)

            y = mini_batch.pop("action_label")
            action_mask = mini_batch.pop("action_mask")
            logits = model(**mini_batch, action_mask=action_mask) # forward phase into network

            loss = loss_fn(logits, y) # detect how far the forward phase is off by

            optimizer.zero_grad() # gradients accumalate over the batches so clear them
            loss.backward() # backpropagation
            optimizer.step() # apply update to ADAM optimizer
            print(f"Finshed Backprop {j} of epoch {epoch}")
            running_loss += loss.item()
            n_train_batches += 1

    return running_loss / n_train_batches, n_train_batches


def evaluate(model: BCPolicy, eval_dataset: FastDataSet, loss_fn: nn.Module, device: str,
             mini_batch_size: int, workers: int = EVAL_WORKERS) -> tuple[float, float, int]:
    """Returns the average loss, the accuracy and the number of mini batches."""
    model.eval()
    total_loss = 0.0
    correct =0
    total = 0
    val_loader = make_loader(eval_dataset, workers)

    n_batches = 0
    with torch.no_grad():
        for batch in val_loader:
            # Keep the compact chunk on CPU; only widen + move each mini-batch
            size = batch["action_label"].shape[0]
            for start_idx in range(0, size, mini_batch_size):
                end_idx = start_idx + mini_batch_size
                mini_batch = pack_compact_batch(slice_batch(batch, start_idx, end_idx))
                mini_batch = move_to_device(mini_batch, device)

                y = mini_batch.pop("action_label")
                logits = model(**mini_batch)

                loss = loss_fn(logits, y)
                total_loss += loss.item()
                n_batches += 1

                preds = logits.argmax(dim= -1)
                correct += (preds == y).sum().item()
                total += y.size(0)
    
    avg_loss = total_loss / n_batches
    accuracy = correct / total
    return avg_loss, accuracy, n_batches


def checkpoint_path(run_name: str | None = None) -> Path:
    """Where a run saves its best policy: never the checkpoint Eevee plays with."""
    return BC_RUNS_DIR / (run_name or datetime.now().strftime("%Y%m%d-%H%M%S")) / CHECKPOINT_NAME


def train(args: argparse.Namespace) -> None:
    print("setting up!")
    save_path = checkpoint_path(args.run_name)
    model = build_model().to(args.device)
    optimizer = build_optimizer(model, args.lr)
    loss_fn = build_loss()

    print("loading data!")
    train_dataset, eval_dataset = load_datasets(args.data_dir, args.max_shards)
    train_loader = make_loader(train_dataset, args.workers)
    eval_workers = EVAL_WORKERS if args.workers else 0
    print("done loading data")

    best_val_acc = 0.0
    print("started training!")
    for i in range(args.epochs):
        avg_train_loss, n_train_batches = train_epoch(
            model, train_loader, optimizer, loss_fn, args.device, args.minibatch_size, i)
        val_loss, val_acc, n_val_batches = evaluate(
            model, eval_dataset, loss_fn, args.device, args.minibatch_size, eval_workers)

        print(
            f"epoch {i}: train_loss={avg_train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_acc={val_acc:.4f} train_batches={n_train_batches} val_batches={n_val_batches}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.to_dict(), save_path)
            print(f"saved the best policy so far to {save_path}")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="passes over all the shards")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--minibatch-size", type=int, default=MINIBATCH_SIZE, help="rows per gradient step")
    parser.add_argument("--data-dir", type=str, default=str(BC_DATA_DIR), help="folder with the .pt shards")
    parser.add_argument("--run-name", type=str, default=None, help="sub-folder name (default: timestamp)")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    parser.add_argument("--max-shards", type=int, default=None,
                        help="use at most this many training and evaluation shards (default: all)")
    parser.add_argument("--workers", type=int, default=TRAIN_WORKERS,
                        help=f"processes loading training shards (evaluation uses {EVAL_WORKERS}); 0 for none")


def run(args: argparse.Namespace) -> None:
    train(args)


if __name__ == "__main__":
    # Quick check: one gradient step on 8 real rows. Saves nothing.
    if not any(BC_DATA_DIR.glob("*.pt")):
        sys.exit(f"no .pt shards in {BC_DATA_DIR}, so there is nothing to check with")
    inputs, labels = load_example_batch(BC_DATA_DIR, n=8)
    policy = build_model()
    step = build_optimizer(policy)
    for name in ("before", "after"):
        example_loss = build_loss()(policy(**inputs), labels)
        print(f"loss {name} one step: {example_loss.item():.4f}")
        step.zero_grad()
        example_loss.backward()
        step.step()
