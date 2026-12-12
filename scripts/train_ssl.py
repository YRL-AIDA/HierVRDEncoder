import sys
import time
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dataset import MAX_TOKENS, PageDataset, collate_pages, load_blocks
from model.hiervr import HierVR, block_loss

TEXT_MODEL = "cointegrated/rubert-tiny2"
VISUAL_MODEL = "dinov2_vits14"
DIM = 256
TEMPERATURE = 0.07
BATCH_PAGES = 32
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
OUT = ROOT / "model/hiervr.pt"
SEED = 42


def make_model(layout_dim):
    text_backbone = AutoModel.from_pretrained(TEXT_MODEL)
    visual_backbone = torch.hub.load(
        "facebookresearch/dinov2", VISUAL_MODEL, trust_repo=True
    )
    model = HierVR(
        text_backbone,
        text_backbone.config.hidden_size,
        layout_dim,
        visual_backbone,
        visual_backbone.embed_dim,
        dim=DIM,
    )
    model.text.backbone.eval()
    model.visual.backbone.eval()
    return model


def run_epoch(model, loader, optimizer, device):
    model.train()
    model.text.backbone.eval()
    model.visual.backbone.eval()
    totals = {}
    batches = 0
    for batch in loader:
        batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
        losses = block_loss(model(batch), batch, TEMPERATURE)
        loss = sum(losses.values())
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
        totals["loss"] = totals.get("loss", 0.0) + float(loss.detach())
        for name, value in losses.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach())
        batches += 1
    return {name: value / max(batches, 1) for name, value in totals.items()}


def format_losses(values):
    return ", ".join(f"{name} {value:.3f}" for name, value in values.items())


def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame, layout = load_blocks()
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)

    train_set = PageDataset(frame, layout, split="train")
    val_set = PageDataset(frame, layout, split="val")
    collate = partial(collate_pages, tokenizer=tokenizer, max_length=MAX_TOKENS)
    train_loader = DataLoader(train_set, batch_size=BATCH_PAGES, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_set, batch_size=BATCH_PAGES, collate_fn=collate)

    print(f"документов: {frame['doc_id'].nunique()}, блоков: {len(frame)}, layout_dim: {layout.shape[1]}")
    print(f"страниц train/val: {len(train_set)}/{len(val_set)}, устройство: {device}")

    model = make_model(layout.shape[1]).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.01
    )

    for epoch in range(1, EPOCHS + 1):
        started = time.perf_counter()
        train = run_epoch(model, train_loader, optimizer, device)
        with torch.no_grad():
            val = run_epoch(model, val_loader, None, device)
        print(
            f"эпоха {epoch}: train {train['loss']:.3f} ({format_losses(train)}) | "
            f"val {val['loss']:.3f} ({format_losses(val)}) "
            f"{time.perf_counter() - started:.0f}с"
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    trainable = {
        key: value
        for key, value in model.state_dict().items()
        if not key.startswith("text.backbone.") and not key.startswith("visual.backbone.")
    }
    torch.save(
        {
            "text_model": TEXT_MODEL,
            "visual_model": VISUAL_MODEL,
            "dim": DIM,
            "layout_dim": int(layout.shape[1]),
            "state_dict": trainable,
        },
        OUT,
    )
    print("записал:", OUT)


if __name__ == "__main__":
    main()
