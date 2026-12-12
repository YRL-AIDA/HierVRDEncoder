from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifest"
PDF_DIR = ROOT / "data/raw/ccpdf/pdfs"

SEED = 42
MAX_TOKENS = 128
TRAIN_SHARE = 0.70
VAL_SHARE = 0.15

DPI = 150
IMAGE_SIZE = 224
IMAGE_TRANSFORM = T.Compose(
    [
        T.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)

TEXT_TYPES = ("text", "heading", "list", "caption", "table", "index", "code", "footnote")
BLOCK_TYPES = (
    "text",
    "heading",
    "list",
    "table",
    "picture",
    "formula",
    "caption",
    "code",
    "index",
    "footnote",
    "checkbox_unselected",
)


def assign_split(documents):
    doc_ids = sorted(documents["doc_id"].unique())
    order = np.random.default_rng(SEED).permutation(len(doc_ids))
    n = len(doc_ids)
    n_train = round(n * TRAIN_SHARE)
    n_val = n_train + round(n * VAL_SHARE)
    where = {}
    for rank, pos in enumerate(order):
        name = "train" if rank < n_train else "val" if rank < n_val else "test"
        where[doc_ids[pos]] = name
    return documents["doc_id"].map(where).to_numpy()


def layout_matrix(frame):
    w = frame["page_w"].to_numpy(np.float32)
    h = frame["page_h"].to_numpy(np.float32)
    left = frame["bbox_l"].to_numpy(np.float32)
    top = frame["bbox_t"].to_numpy(np.float32)
    right = frame["bbox_r"].to_numpy(np.float32)
    bottom = frame["bbox_b"].to_numpy(np.float32)

    w = np.maximum(w, 1.0)
    h = np.maximum(h, 1.0)
    width = (right - left) / w
    height = (bottom - top) / h

    per_doc = frame.groupby("doc_id")["block_id"].transform("size").to_numpy(np.float32)
    pages_num = frame["pages_num"].to_numpy(np.float32)

    numeric = np.stack(
        [
            left / w,
            top / h,
            right / w,
            bottom / h,
            width,
            height,
            width * height,
            (left + right) / (2 * w),
            (top + bottom) / (2 * h),
            frame["page"].to_numpy(np.float32) / pages_num,
            frame["reading_order"].to_numpy(np.float32) / np.maximum(per_doc - 1, 1),
            frame["level"].to_numpy(np.float32) / 3.0,
            np.log1p(frame["text_len"].to_numpy(np.float32)) / 8.0,
        ],
        axis=1,
    )
    numeric = np.clip(numeric, -1.0, 2.0)

    index = {name: i for i, name in enumerate(BLOCK_TYPES)}
    onehot = np.zeros((len(frame), len(BLOCK_TYPES)), np.float32)
    for row, name in enumerate(frame["type"]):
        onehot[row, index.get(name, len(BLOCK_TYPES) - 1)] = 1.0

    return np.concatenate([numeric, onehot], axis=1).astype(np.float32)


def load_blocks(manifest=MANIFEST):
    documents = pd.read_parquet(manifest / "documents.parquet")
    blocks = pd.read_parquet(manifest / "blocks.parquet")
    documents = documents.assign(split=assign_split(documents))
    frame = blocks.merge(
        documents[["doc_id", "lang", "pages_num", "split"]], on="doc_id", how="left"
    )
    frame = frame[frame["type"].isin(TEXT_TYPES)]
    frame = frame[frame["text"].str.strip().ne("")]
    frame = frame.sort_values(["doc_id", "page", "reading_order"], kind="stable")
    frame = frame.reset_index(drop=True)
    return frame, layout_matrix(frame)


def page_bounds(frame):
    change = (
        frame["doc_id"].ne(frame["doc_id"].shift())
        | frame["page"].ne(frame["page"].shift())
    ).to_numpy()
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], len(frame))
    return starts, ends


def render_page(doc_id, page, dpi=DPI):
    zoom = dpi / 72
    with pymupdf.open(PDF_DIR / f"{doc_id}.pdf") as pdf:
        pixmap = pdf[page - 1].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
            pixmap.height, pixmap.width, pixmap.n
        )
    return image.copy()


def crop_block(image, box, page_w, page_h):
    height, width = image.shape[:2]
    scale_x = width / page_w
    scale_y = height / page_h
    left = max(0, int(np.floor(box[0] * scale_x)))
    top = max(0, int(np.floor(box[1] * scale_y)))
    right = min(width, int(np.ceil(box[2] * scale_x)))
    bottom = min(height, int(np.ceil(box[3] * scale_y)))
    if right <= left or bottom <= top:
        return Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))
    return Image.fromarray(image[top:bottom, left:right]).resize((IMAGE_SIZE, IMAGE_SIZE))


class PageDataset(Dataset):
    def __init__(self, frame, layout, split=None):
        self.texts = frame["text"].to_numpy()
        self.boxes = frame[["bbox_l", "bbox_t", "bbox_r", "bbox_b"]].to_numpy(np.float32)
        self.layout = layout
        self.pages = []
        starts, ends = page_bounds(frame)
        doc_ids = frame["doc_id"].to_numpy()
        pages = frame["page"].to_numpy()
        widths = frame["page_w"].to_numpy(np.float32)
        heights = frame["page_h"].to_numpy(np.float32)
        splits = frame["split"].to_numpy()
        for start, end in zip(starts, ends):
            if split is not None and splits[start] != split:
                continue
            self.pages.append(
                (
                    np.arange(start, end),
                    doc_ids[start],
                    int(pages[start]),
                    float(widths[start]),
                    float(heights[start]),
                )
            )

    def __len__(self):
        return len(self.pages)

    def __getitem__(self, index):
        rows, doc_id, page, page_w, page_h = self.pages[index]
        return {
            "texts": self.texts[rows].tolist(),
            "layout": torch.from_numpy(self.layout[rows]),
            "boxes": self.boxes[rows],
            "image": render_page(doc_id, page),
            "page_w": page_w,
            "page_h": page_h,
            "page": page,
        }


def collate_pages(batch, tokenizer, max_length=MAX_TOKENS):
    texts = []
    layouts = []
    crops = []
    page_of_block = []
    for number, sample in enumerate(batch):
        texts.extend(sample["texts"])
        layouts.append(sample["layout"])
        page_of_block.append(torch.full((len(sample["texts"]),), number, dtype=torch.long))
        for box in sample["boxes"]:
            crops.append(crop_block(sample["image"], box, sample["page_w"], sample["page_h"]))
    tokens = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {
        "input_ids": tokens["input_ids"],
        "attention_mask": tokens["attention_mask"].bool(),
        "layout": torch.cat(layouts),
        "pixel_values": torch.stack([IMAGE_TRANSFORM(crop) for crop in crops]),
        "page_of_block": torch.cat(page_of_block),
        "n_pages": len(batch),
    }
