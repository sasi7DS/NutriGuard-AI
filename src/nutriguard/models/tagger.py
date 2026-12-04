"""M3 - ingredient tagger: a BiLSTM that tags each token of an OCR line (B-ING, I-ING, B-AMT, B-UNIT, I-UNIT, O),
plus a logistic-regression baseline on hand-made token features, and the decoder that turns tags into items.

Why a BiLSTM: whether "3" is an amount depends on its neighbours on BOTH sides ("Includes 3 g Added Sugars":
the name comes after the amount). A bidirectional LSTM reads the line left-to-right and right-to-left, so every
token's tag can use the whole line. Rules and a per-token classifier only see a fixed, small window.

Each token is represented by three things joined together:
  * a word embedding (100 numbers, learned; numbers share one '<num>' word, rare words share '<unk>'),
  * a character CNN (50 numbers) that reads the letters, so OCR-damaged words ('Vitamln', 'mcq') still look
    like their clean versions,
  * 6 yes/no shape features (is a number, has a digit, is a known unit, starts with a capital, is punctuation, is '%').
"""
import json
import re

import numpy as np
import torch
import torch.nn as nn

from nutriguard.config import CFG, SEED
from nutriguard.data.tagging import TAGS
from nutriguard.models.regex_baseline import AMOUNT_RE, _std_unit, to_number
from nutriguard.preprocessing.text_cleaning import KNOWN_UNITS

TC = CFG["m3_tagger"]
T2I = {t: i for i, t in enumerate(TAGS)}
NUM_RE = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$|^\d+(?:[.,]\d+)?$")


# ------------------------------------------------------------------ data
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_uncertain(rec):
    """A line that contains a number + unit but got no tag: an ingredient may be there that the automatic
    labelling could not match, so its all-O label is not trustworthy. Left out of TRAINING only."""
    return all(t == "O" for t in rec["tags"]) and AMOUNT_RE.search(rec["text"]) is not None


def word_key(tok):
    return "<num>" if NUM_RE.match(tok) else tok.lower()


def shape(tok):
    return [float(bool(NUM_RE.match(tok))), float(any(c.isdigit() for c in tok)),
            float(_std_unit(tok) in KNOWN_UNITS if tok[:1].isalpha() else False),
            float(tok[:1].isupper()), float(not any(c.isalnum() for c in tok)), float(tok == "%")]


class Vocab:
    def __init__(self, records, min_count=2):
        from collections import Counter
        wc = Counter(word_key(t) for r in records for t in r["tokens"])
        cc = Counter(c for r in records for t in r["tokens"] for c in t)
        self.words = ["<pad>", "<unk>"] + sorted(w for w, n in wc.items() if n >= min_count)
        self.chars = ["<pad>", "<unk>"] + sorted(c for c, n in cc.items() if n >= min_count)
        self.w2i = {w: i for i, w in enumerate(self.words)}
        self.c2i = {c: i for i, c in enumerate(self.chars)}

    def to_json(self):
        return {"words": self.words, "chars": self.chars}

    @classmethod
    def from_json(cls, d):
        v = cls.__new__(cls)
        v.words, v.chars = d["words"], d["chars"]
        v.w2i = {w: i for i, w in enumerate(v.words)}
        v.c2i = {c: i for i, c in enumerate(v.chars)}
        return v


def encode(records, vocab, max_chars=20):
    """Lists of tensors (one item per line): word ids, char ids, shape features, tag ids."""
    out = []
    for r in records:
        toks = r["tokens"] or ["<pad>"]
        w = torch.tensor([vocab.w2i.get(word_key(t), 1) for t in toks])
        c = torch.zeros(len(toks), max_chars, dtype=torch.long)
        for i, t in enumerate(toks):
            ids = [vocab.c2i.get(ch, 1) for ch in t[:max_chars]]
            c[i, :len(ids)] = torch.tensor(ids)
        f = torch.tensor([shape(t) for t in toks])
        y = torch.tensor([T2I[t] for t in r.get("tags", ["O"] * len(toks))] or [0])
        out.append((w, c, f, y))
    return out


def collate(batch):
    n = max(len(b[0]) for b in batch)
    W = torch.zeros(len(batch), n, dtype=torch.long)
    C = torch.zeros(len(batch), n, batch[0][1].shape[1], dtype=torch.long)
    F = torch.zeros(len(batch), n, 6)
    Y = torch.full((len(batch), n), -100, dtype=torch.long)          # -100 = padding, ignored by the loss
    for i, (w, c, f, y) in enumerate(batch):
        k = len(w)
        W[i, :k], C[i, :k], F[i, :k], Y[i, :k] = w, c, f, y
    return W, C, F, Y


# ------------------------------------------------------------------ model
class BiLSTMTagger(nn.Module):
    def __init__(self, n_words, n_chars, n_tags=len(TAGS), word_dim=None, char_dim=30, char_filters=50,
                 hidden=None, dropout=None):
        super().__init__()
        word_dim, hidden, dropout = word_dim or TC["word_dim"], hidden or TC["hidden"], dropout or TC["dropout"]
        self.word = nn.Embedding(n_words, word_dim, padding_idx=0)
        self.char = nn.Embedding(n_chars, char_dim, padding_idx=0)
        self.char_cnn = nn.Conv1d(char_dim, char_filters, kernel_size=3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(word_dim + char_filters + 6, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, n_tags)

    def forward(self, W, C, F):
        b, n, m = C.shape
        ch = self.char(C.view(b * n, m)).transpose(1, 2)                     # (b*n, char_dim, m)
        ch = torch.relu(self.char_cnn(ch)).max(dim=2).values.view(b, n, -1)  # strongest letter pattern per filter
        x = self.drop(torch.cat([self.word(W), ch, F], dim=2))
        h, _ = self.lstm(x)
        return self.out(self.drop(h))                                         # (b, n, n_tags) scores


def spans(tags):
    """BIO tags -> set of (type, start, end): ('ING', 0, 2), ('AMT', 7, 8), ('UNIT', 8, 9).
    An I- tag continues the span of the same type; a stray I- (no B- before it) starts a new span."""
    out, cur = [], None
    for i, t in enumerate(list(tags) + ["O"]):
        if t.startswith("I-") and cur and cur[0] == t[2:]:
            continue
        if cur:
            out.append((cur[0], cur[1], i))
            cur = None
        if t != "O":
            cur = (t[2:], i)
    return set(out)


def entity_f1(true_tags, pred_tags):
    """Micro F1 over exact spans (type + boundaries), the standard NER score (as in seqeval)."""
    tp = fp = fn = 0
    for t, p in zip(true_tags, pred_tags):
        a, b = spans(t), spans(p)
        tp += len(a & b); fp += len(b - a); fn += len(a - b)
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return 2 * pr * rc / max(pr + rc, 1e-9)


@torch.no_grad()
def predict(model, records, vocab, batch_size=256):
    """Tags and per-token confidence (probability of the chosen tag) for each line."""
    model.eval()
    enc = encode(records, vocab)
    tags, probs = [], []
    for i in range(0, len(enc), batch_size):
        W, C, F, _ = collate(enc[i:i + batch_size])
        p = torch.softmax(model(W, C, F), dim=2)
        conf, idx = p.max(dim=2)
        for j, (w, *_rest) in enumerate(enc[i:i + batch_size]):
            k = len(w)
            tags.append([TAGS[x] for x in idx[j, :k].tolist()])
            probs.append(conf[j, :k].tolist())
    for r, t in zip(records, tags):                                            # empty lines
        if not r["tokens"]:
            t.clear()
    return tags, probs


def train_tagger(train_recs, val_recs, vocab, log=print):
    """Adam, weighted cross-entropy (entity tags weigh more than O), early stopping on validation entity F1."""
    import pandas as pd
    torch.manual_seed(SEED)
    model = BiLSTMTagger(len(vocab.words), len(vocab.chars))
    w = torch.ones(len(TAGS)); w[1:] = TC["entity_weight"]
    lossf = nn.CrossEntropyLoss(weight=w, ignore_index=-100)
    opt = torch.optim.Adam(model.parameters(), lr=TC["learning_rate"])
    data = encode(train_recs, vocab)
    loader = torch.utils.data.DataLoader(data, batch_size=TC["batch_size"], shuffle=True, collate_fn=collate)
    best, best_state, wait, hist = -1.0, None, 0, []
    for ep in range(1, TC["epochs"] + 1):
        model.train()
        tot, n = 0.0, 0
        for W, C, F, Y in loader:
            opt.zero_grad()
            s = model(W, C, F)
            loss = lossf(s.view(-1, len(TAGS)), Y.view(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)                  # keeps LSTM updates stable
            opt.step()
            tot += loss.item() * len(W); n += len(W)
        vt, _ = predict(model, val_recs, vocab)
        f1 = entity_f1([r["tags"] for r in val_recs], vt)
        hist.append({"epoch": ep, "train_loss": round(tot / n, 4), "val_entity_f1": round(f1, 4)})
        log(f"epoch {ep:2d} | train loss {tot / n:.4f} | val entity F1 {f1:.4f}")
        if f1 > best + 1e-4:
            best, wait = f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= TC["patience"]:
                log(f"early stop: validation entity F1 has not improved for {TC['patience']} epochs")
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


# ------------------------------------------------------------------ logistic-regression baseline
def token_features(tokens, i):
    t = tokens[i]
    f = {"w": word_key(t), "suf3": t[-3:].lower(), "pre3": t[:3].lower()}
    for k, v in zip(["num", "digit", "unit", "cap", "punct", "pct"], shape(t)):
        f[k] = v
    for d in (-2, -1, 1, 2):
        j = i + d
        if 0 <= j < len(tokens):
            f[f"w{d}"] = word_key(tokens[j])
            f[f"num{d}"], f[f"unit{d}"] = shape(tokens[j])[0], shape(tokens[j])[2]
        else:
            f[f"w{d}"] = "<edge>"
    return f


def logreg_fit(records):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    X = [token_features(r["tokens"], i) for r in records for i in range(len(r["tokens"]))]
    y = [t for r in records for t in r["tags"]]
    vec = DictVectorizer()
    clf = LogisticRegression(max_iter=300, C=2.0, class_weight="balanced")
    clf.fit(vec.fit_transform(X), y)
    return vec, clf


def logreg_predict(vec, clf, records):
    tags, probs = [], []
    for r in records:
        if not r["tokens"]:
            tags.append([]); probs.append([]); continue
        p = clf.predict_proba(vec.transform([token_features(r["tokens"], i) for i in range(len(r["tokens"]))]))
        tags.append([clf.classes_[k] for k in p.argmax(1)]); probs.append(p.max(1).tolist())
    return tags, probs


# ------------------------------------------------------------------ tags -> items
def decode_items(rec, tags, probs):
    """Turn one tagged line into items {name, operator, amount, unit_std, *_prob}. Each amount takes the unit
    right after it and the nearest unused name: on its left first, else on its right ('Includes 3 g Added Sugars')."""
    toks, sp = rec["tokens"], sorted(spans(tags), key=lambda s: s[1])
    names = [s for s in sp if s[0] == "ING"]
    units = {s[1]: s for s in sp if s[0] == "UNIT"}
    used, items = set(), []
    for typ, a, b in sp:
        if typ != "AMT":
            continue
        try:
            amount = to_number(toks[a])
        except ValueError:
            continue
        u = units.get(b) or units.get(b + 1)
        left = [s for s in names if s[2] <= a and s not in used]
        right = [s for s in names if s[1] >= b and s not in used]
        nm = left[-1] if left else (right[0] if right else None)
        if nm is None:
            continue
        used.add(nm)
        name = " ".join(toks[nm[1]:nm[2]])
        unit_std = _std_unit(" ".join(toks[u[1]:u[2]])) if u else ("kcal" if "calorie" in name.lower() else None)
        if not unit_std:
            continue
        rng = lambda s: float(np.mean(probs[s[1]:s[2]])) if s else None
        items.append({"name": name, "operator": "<" if a > 0 and toks[a - 1] == "<" else "=", "amount": amount,
                      "unit_std": unit_std, "name_prob": rng(nm), "amount_prob": rng((typ, a, b)), "unit_prob": rng(u),
                      "ocr_conf": rec.get("conf"), "line": rec["text"], "crop": rec.get("crop"), "line_no": rec.get("line_no")})
    return items
