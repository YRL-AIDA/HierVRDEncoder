import torch
import torch.nn as nn
import torch.nn.functional as F


def segment_mean(features, index, count):
    total = features.new_zeros((count, features.size(1)))
    total.index_add_(0, index, features)
    sizes = features.new_zeros(count)
    sizes.index_add_(0, index, features.new_ones(features.size(0)))
    return total / sizes.clamp(min=1).unsqueeze(1)


class TextEncoder(nn.Module):
    def __init__(self, backbone, hidden, dim):
        super().__init__()
        self.backbone = backbone
        self.projection = nn.Sequential(nn.Linear(hidden, dim), nn.LayerNorm(dim))
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = hidden.last_hidden_state
        weights = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * weights).sum(1) / weights.sum(1).clamp(min=1)
        return F.normalize(self.projection(pooled), dim=-1)


class LayoutEncoder(nn.Module):
    def __init__(self, features, dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(features),
            nn.Linear(features, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, features):
        return F.normalize(self.layers(features), dim=-1)


class HierVR(nn.Module):
    def __init__(self, backbone, text_hidden, layout_features, dim=256):
        super().__init__()
        self.text = TextEncoder(backbone, text_hidden, dim)
        self.layout = LayoutEncoder(layout_features, dim)

    def forward(self, batch):
        text_embedding = self.text(batch["input_ids"], batch["attention_mask"])
        layout_embedding = self.layout(batch["layout"])
        page_text = segment_mean(text_embedding, batch["page_of_block"], batch["n_pages"])
        return {
            "text": text_embedding,
            "layout": layout_embedding,
            "page_text": page_text,
        }


def soft_contrastive(anchor, target, positive, temperature):
    logits = anchor @ target.t() / temperature
    log_probability = F.log_softmax(logits, dim=1)
    weights = positive.float()
    picked = (log_probability * weights).sum(1) / weights.sum(1).clamp(min=1)
    return -picked.mean()


def block_loss(outputs, batch, temperature):
    count = batch["n_pages"]
    device = batch["page_of_block"].device
    same_block = torch.eye(batch["page_of_block"].size(0), dtype=torch.bool, device=device)
    page_onehot = F.one_hot(batch["page_of_block"], count).bool()

    text_to_layout = soft_contrastive(
        outputs["text"], outputs["layout"], same_block, temperature
    )
    layout_to_text = soft_contrastive(
        outputs["layout"], outputs["text"], same_block, temperature
    )
    text_to_page = soft_contrastive(
        outputs["text"], outputs["page_text"], page_onehot, temperature
    )
    layout_to_page_text = soft_contrastive(
        outputs["layout"], outputs["page_text"], page_onehot, temperature
    )
    return {
        "text_layout": 0.5 * (text_to_layout + layout_to_text),
        "blocks_page": 0.5 * (text_to_page + layout_to_page_text),
    }
