import json
import re
from typing import List, Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI
from pydantic import BaseModel

# =======================================================
# 0. DEVICE
# =======================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX   = 0
UNK_IDX   = 1


# =======================================================
# 1. SIMPLE TOKENIZER & ENCODER
#    (must match what we used in notebooks)
# =======================================================
def simple_tokenize(text: str):
    text = text.lower()
    return re.findall(r"[a-z0-9]+", text)


def encode_text(text: str, vocab: Dict[str, int], max_len: int):
    tokens = simple_tokenize(text)
    ids = [vocab.get(tok, UNK_IDX) for tok in tokens]
    if len(ids) < max_len:
        ids = ids + [PAD_IDX] * (max_len - len(ids))
    else:
        ids = ids[:max_len]
    x = torch.tensor(ids, dtype=torch.long).unsqueeze(0)  # (1, max_len)
    return x.to(DEVICE)


# =======================================================
# 2. MODEL ARCHITECTURES (same as notebooks)
# =======================================================
class FFNTextClassifier(nn.Module):
    """
    Embedding -> avg pool -> 2-layer FFN -> single logit
    """
    def __init__(self, vocab_size, emb_dim=100, hidden_dim=128, pad_idx=PAD_IDX):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.fc1 = nn.Linear(emb_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()

    def forward(self, x):
        emb = self.embedding(x)             # (batch, seq_len, emb_dim)
        avg_emb = emb.mean(dim=1)           # (batch, emb_dim)
        h = self.dropout(self.relu(self.fc1(avg_emb)))
        logits = self.fc2(h).squeeze(-1)    # (batch,)
        return logits


class BiLSTMTextClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim=100, hidden_dim=128,
                 num_layers=1, pad_idx=PAD_IDX):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        emb = self.embedding(x)
        out, (hn, cn) = self.lstm(emb)
        h_forward = hn[-2]
        h_backward = hn[-1]
        h = torch.cat([h_forward, h_backward], dim=-1)
        h = self.dropout(h)
        logits = self.fc(h).squeeze(-1)
        return logits


class AttBiLSTMTextClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim=100, hidden_dim=128,
                 num_layers=1, pad_idx=PAD_IDX):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.attention_fc = nn.Linear(hidden_dim * 2, hidden_dim * 2)
        self.attention_vector = nn.Linear(hidden_dim * 2, 1, bias=False)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        emb = self.embedding(x)
        out, (hn, cn) = self.lstm(emb)  # (batch, seq_len, hidden*2)
        scores = torch.tanh(self.attention_fc(out))
        attn_weights = torch.softmax(
            self.attention_vector(scores).squeeze(-1),
            dim=1
        )  # (batch, seq_len)
        context = (out * attn_weights.unsqueeze(-1)).sum(dim=1)
        context = self.dropout(context)
        logits = self.fc(context).squeeze(-1)
        return logits


class TextCNNTextClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim=100, hidden_dim=128,
                 pad_idx=PAD_IDX, kernel_sizes=(3, 4, 5)):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.kernel_sizes = kernel_sizes
        self.num_filters = hidden_dim
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=emb_dim,
                      out_channels=self.num_filters,
                      kernel_size=k)
            for k in self.kernel_sizes
        ])
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(self.num_filters * len(self.kernel_sizes), 1)

    def forward(self, x):
        emb = self.embedding(x)     # (batch, seq_len, emb_dim)
        emb = emb.transpose(1, 2)   # (batch, emb_dim, seq_len)
        conv_outputs = []
        for conv in self.convs:
            c = F.relu(conv(emb))             # (batch, num_filters, L_out)
            p = F.max_pool1d(c, c.size(2)).squeeze(2)
            conv_outputs.append(p)
        cat = torch.cat(conv_outputs, dim=1)
        h = self.dropout(cat)
        logits = self.fc(h).squeeze(-1)
        return logits


class CNNBiLSTMTextClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim=100, hidden_dim=128,
                 num_layers=1, pad_idx=PAD_IDX):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.conv = nn.Conv1d(
            in_channels=emb_dim,
            out_channels=emb_dim,
            kernel_size=3,
            padding=1,
        )
        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        emb = self.embedding(x)              # (batch, seq_len, emb_dim)
        conv_in = emb.transpose(1, 2)        # (batch, emb_dim, seq_len)
        conv_out = F.relu(self.conv(conv_in))
        conv_out = conv_out.transpose(1, 2)  # (batch, seq_len, emb_dim)
        out, (hn, cn) = self.lstm(conv_out)
        h_forward = hn[-2]
        h_backward = hn[-1]
        h = torch.cat([h_forward, h_backward], dim=-1)
        h = self.dropout(h)
        logits = self.fc(h).squeeze(-1)
        return logits


# =======================================================
# 3. BUILD MODEL FROM CONFIG
# =======================================================
def build_model_from_config(cfg: dict, vocab_size: int) -> nn.Module:
    # Some configs use "model_type", some use "model"
    model_type = cfg.get("model_type") or cfg.get("model")
    if model_type is None:
        raise ValueError("Config must contain 'model_type' or 'model'")
    model_type = model_type.lower()

    emb_dim = int(cfg.get("emb_dim", 100))
    hidden_dim = int(cfg.get("hidden_dim", 128))

    if model_type == "ffn":
        return FFNTextClassifier(vocab_size, emb_dim, hidden_dim, PAD_IDX).to(DEVICE)
    elif model_type == "bilstm":
        return BiLSTMTextClassifier(vocab_size, emb_dim, hidden_dim, num_layers=1, pad_idx=PAD_IDX).to(DEVICE)
    elif model_type == "att_bilstm":
        return AttBiLSTMTextClassifier(vocab_size, emb_dim, hidden_dim, num_layers=1, pad_idx=PAD_IDX).to(DEVICE)
    elif model_type == "textcnn":
        return TextCNNTextClassifier(vocab_size, emb_dim, hidden_dim, pad_idx=PAD_IDX).to(DEVICE)
    elif model_type == "cnn_bilstm":
        return CNNBiLSTMTextClassifier(vocab_size, emb_dim, hidden_dim, num_layers=1, pad_idx=PAD_IDX).to(DEVICE)
    else:
        raise ValueError(f"Unknown model type in config: {model_type}")


# =======================================================
# 4. LOAD ONE SYSTEM (model + vocab + config)
# =======================================================
def load_system(
    name: str,
    model_path: str,
    vocab_path: str,
    config_path: str,
    max_len: int = 50,
):
    print(f"Loading system: {name}")
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    vocab_size = len(vocab)
    model = build_model_from_config(cfg, vocab_size)
    state = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()

    return {
        "name": name,
        "model": model,
        "vocab": vocab,
        "config": cfg,
        "max_len": max_len,
    }


# =======================================================
# 5. INIT ALL THREE SYSTEMS (LIAR, FEVER, FNN)
# =======================================================
SYSTEMS: Dict[str, dict] = {}

try:
    SYSTEMS["liar"] = load_system(
        name="liar",
        model_path="best_liar_model.pt",
        vocab_path="liar_vocab.json",
        config_path="best_liar_config.json",
        max_len=50,
    )
except Exception as e:
    print("⚠️ Could not load LIAR system:", e)

try:
    SYSTEMS["fever"] = load_system(
        name="fever",
        model_path="best_fever_model.pt",
        vocab_path="fever_vocab.json",
        config_path="best_fever_config.json",
        max_len=50,
    )
except Exception as e:
    print("⚠️ Could not load FEVER system:", e)

try:
    SYSTEMS["fnn"] = load_system(
        name="fnn",
        model_path="best_fnn_model.pt",
        vocab_path="fnn_vocab.json",
        config_path="best_fnn_config.json",
        max_len=50,
    )
except Exception as e:
    print("⚠️ Could not load FNN system:", e)

print("Loaded systems:", list(SYSTEMS.keys()))


# =======================================================
# 6. DOMAIN DETECTION & WEIGHTS
# =======================================================
ENSEMBLE_WEIGHTS: Dict[str, Dict[str, float]] = {
    "political":    {"liar": 0.6, "fever": 0.25, "fnn": 0.15},
    "fact_check":   {"liar": 0.2, "fever": 0.6,  "fnn": 0.2},
    "news_article": {"liar": 0.1, "fever": 0.2,  "fnn": 0.7},
    "default":      {"liar": 1/3, "fever": 1/3,  "fnn": 1/3},
}

POLITICAL_KEYWORDS = {
    "president", "prime", "minister", "pm", "cm", "government",
    "govt", "election", "elections", "vote", "voting", "campaign",
    "party", "congress", "bjp", "democrat", "republican",
    "parliament", "senate", "lok", "sabha", "rajya", "policy",
    "bill", "act", "supreme", "court", "mp", "mla", "mayor"
}


def detect_domain(text: str):
    """
    Very simple rule-based domain classifier.
    Returns (domain_str, debug_info_dict).
    """
    tokens = simple_tokenize(text)
    n_tokens = len(tokens)

    pol_count = sum(1 for t in tokens if t in POLITICAL_KEYWORDS)

    if n_tokens >= 80:
        domain = "news_article"
    else:
        if pol_count >= 2 or (pol_count >= 1 and n_tokens <= 60):
            domain = "political"
        else:
            if n_tokens <= 25:
                domain = "fact_check"
            else:
                domain = "fact_check"

    debug = {
        "n_tokens": n_tokens,
        "pol_count": pol_count,
    }
    return domain, debug


# =======================================================
# 7. PER-SYSTEM PREDICTION
# =======================================================
@torch.no_grad()
def predict_with_system(system_name: str, text: str) -> Dict[str, float]:
    sys_obj = SYSTEMS[system_name]
    model = sys_obj["model"]
    vocab = sys_obj["vocab"]
    max_len = sys_obj["max_len"]

    x = encode_text(text, vocab, max_len)  # (1, max_len)
    logits = model(x)                      # (1,)
    prob_real = torch.sigmoid(logits).item()

    label_int = 1 if prob_real >= 0.5 else 0
    label_name = "real" if label_int == 1 else "fake"

    return {
        "system": system_name,
        "prob_real": float(prob_real),
        "label": int(label_int),
        "label_name": label_name,
    }


# =======================================================
# 8. ENSEMBLE EXPLANATION (rule-based)
# =======================================================
def generate_rule_based_explanation(
    text: str,
    per_system: List[Dict],
    ensemble_prob: float,
    ensemble_label: str,
    domain: str,
    weights: Dict[str, float],
    domain_debug: Dict,
) -> str:
    """
    Simple human-readable explanation based on:
    - per-system probabilities
    - chosen domain
    - weights used for each expert
    """
    lines = []
    lines.append(f"Statement: \"{text}\"")
    lines.append("")
    lines.append(
        f"Detected domain: **{domain}** "
        f"(tokens={domain_debug.get('n_tokens')}, "
        f"political_keywords={domain_debug.get('pol_count')})"
    )
    lines.append("")
    lines.append(
        f"Ensemble classifies this as **{ensemble_label.upper()}** "
        f"with probability {ensemble_prob:.3f} of being real."
    )
    lines.append("")
    lines.append("Per-model breakdown:")
    for s in per_system:
        w = weights.get(s["system"], 0.0)
        lines.append(
            f"- {s['system'].upper()}: p(real) = {s['prob_real']:.3f} "
            f"→ {s['label_name'].upper()} (weight in ensemble = {w:.2f})"
        )
    lines.append("")
    if ensemble_label == "real":
        lines.append(
            "Given the detected domain and the assigned expert weights, "
            "the ensemble puts more trust on the models that lean REAL, "
            "so the final decision is REAL."
        )
    else:
        lines.append(
            "Given the detected domain and the assigned expert weights, "
            "the ensemble puts more trust on the models that lean FAKE, "
            "so the final decision is FAKE."
        )
    return "\n".join(lines)


# =======================================================
# 9. FASTAPI APP & SCHEMAS
# =======================================================
app = FastAPI(title="Ensemble Fake News Detection (LIAR + FEVER + FNN)")


class EnsembleRequest(BaseModel):
    text: str
    systems: Optional[List[str]] = None  # e.g. ["liar","fever","fnn"]
    domain_override: Optional[str] = None  # "political", "fact_check", "news_article"


@app.get("/")
def root():
    return {
        "message": "Ensemble Fake News API is running.",
        "available_systems": list(SYSTEMS.keys())
    }


@app.post("/predict_ensemble")
def predict_ensemble(req: EnsembleRequest):
    if not SYSTEMS:
        return {"error": "No systems loaded. Check model/vocab/config files."}

    # Which systems to use
    if req.systems is None or len(req.systems) == 0:
        use_systems = list(SYSTEMS.keys())
    else:
        use_systems = [s for s in req.systems if s in SYSTEMS]
        if not use_systems:
            return {
                "error": "Requested systems not found.",
                "available": list(SYSTEMS.keys())
            }

    # 1) Domain: override or auto-detect
    if req.domain_override is not None:
        domain = req.domain_override.lower()
        domain_debug = {"override": True}
    else:
        domain, domain_debug = detect_domain(req.text)

    # 2) Base weights for this domain
    base_weights = ENSEMBLE_WEIGHTS.get(domain, ENSEMBLE_WEIGHTS["default"])

    # Filter to used systems & renormalize
    weights: Dict[str, float] = {}
    total_w = 0.0
    for s in use_systems:
        w = base_weights.get(s, 0.0)
        weights[s] = w
        total_w += w

    # If all zero, fall back to uniform
    if total_w == 0.0:
        uniform = 1.0 / len(use_systems)
        for s in use_systems:
            weights[s] = uniform
        total_w = 1.0

    # Renormalize to sum to 1
    for s in weights:
        weights[s] /= total_w

    # 3) Per-system predictions
    per_system_results = []
    for name in use_systems:
        res = predict_with_system(name, req.text)
        per_system_results.append(res)

    # 4) Weighted ensemble probability
    ensemble_prob = 0.0
    for r in per_system_results:
        w = weights.get(r["system"], 0.0)
        ensemble_prob += w * r["prob_real"]

    ensemble_label_int = 1 if ensemble_prob >= 0.5 else 0
    ensemble_label = "real" if ensemble_label_int == 1 else "fake"

    # 5) Explanation
    explanation = generate_rule_based_explanation(
        text=req.text,
        per_system=per_system_results,
        ensemble_prob=ensemble_prob,
        ensemble_label=ensemble_label,
        domain=domain,
        weights=weights,
        domain_debug=domain_debug,
    )

    return {
        "text": req.text,
        "ensemble_prob_real": ensemble_prob,
        "ensemble_label": ensemble_label,
        "ensemble_label_int": ensemble_label_int,
        "domain": domain,
        "weights": weights,
        "per_system": per_system_results,
        "explanation": explanation,
    }


# For running directly:  uvicorn ensemble_api:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("ensemble_api:app", host="0.0.0.0", port=8000, reload=True)
