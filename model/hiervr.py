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


class VisualEncoder(nn.Module):
    def __init__(self, backbone, hidden, dim):
        super().__init__()
        self.backbone = backbone
        self.projection = nn.Sequential(nn.Linear(hidden, dim), nn.LayerNorm(dim))
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def forward(self, pixel_values):
        with torch.no_grad():
            features = self.backbone(pixel_values)
        return F.normalize(self.projection(features), dim=-1)


class HierVR(nn.Module):
    def __init__(
        self,
        text_backbone,
        text_hidden,
        layout_features,
        visual_backbone,
        visual_hidden,
        dim=256,
    ):
        super().__init__()
        self.text = TextEncoder(text_backbone, text_hidden, dim)
        self.layout = LayoutEncoder(layout_features, dim)
        self.visual = VisualEncoder(visual_backbone, visual_hidden, dim)

    def forward(self, batch):
        embeddings = {
            "text": self.text(batch["input_ids"], batch["attention_mask"]),
            "layout": self.layout(batch["layout"]),
            "visual": self.visual(batch["pixel_values"]),
        }
        pages = [
            segment_mean(embedding, batch["page_of_block"], batch["n_pages"])
            for embedding in embeddings.values()
        ]
        page = F.normalize(sum(pages) / len(pages), dim=-1)
        return {**embeddings, "page": page}


CHANNELS = ("text", "layout", "visual")


def soft_contrastive(anchor, target, positive, temperature):
    logits = anchor @ target.t() / temperature
    log_probability = F.log_softmax(logits, dim=1)
    weights = positive.float()
    picked = (log_probability * weights).sum(1) / weights.sum(1).clamp(min=1)
    return -picked.mean()


def block_loss(outputs, batch, temperature):
    device = batch["page_of_block"].device
    same_block = torch.eye(batch["page_of_block"].size(0), dtype=torch.bool, device=device)
    page_onehot = F.one_hot(batch["page_of_block"], batch["n_pages"]).bool()

    cross_modal = []
    for number, anchor in enumerate(CHANNELS):
        for target in CHANNELS[number + 1 :]:
            cross_modal.append(soft_contrastive(outputs[anchor], outputs[target], same_block, temperature))
            cross_modal.append(soft_contrastive(outputs[target], outputs[anchor], same_block, temperature))
    blocks_page = [
        soft_contrastive(outputs[channel], outputs["page"], page_onehot, temperature)
        for channel in CHANNELS
    ]
    return {
        "cross_modal": sum(cross_modal) / len(cross_modal),
        "blocks_page": sum(blocks_page) / len(blocks_page),
    }
