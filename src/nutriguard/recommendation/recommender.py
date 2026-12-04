"""M4 - similar-product recommender (Step 12): "5 products with a similar composition, in the same form".

1. Composition vector (one per product). One column per standard ingredient name seen in at least `min_df`
   training products. Value = IDF x dose factor:
       IDF          rare ingredients (ashwagandha) say more about a product than common ones (calories, vitamin C);
       dose factor  1 + dose_weight x tanh(log10(amount / reference median)): a high dose counts a bit more than a
                    trace, as the charter assumes (A8: similar ingredient amounts -> similar products).
   Rows are scaled to length 1, so the dot product of two rows is their cosine similarity.
2. Cosine baseline: rank catalogue products by cosine similarity with the query vector.
3. Denoising autoencoder (the charter model): learns to rebuild a product's full composition from a damaged copy
   (ingredients dropped, doses jittered), the same damage OCR does to a label. Its 64-number code (latent vector)
   places products that are used for the same purpose close together even when they share few exact names.
4. Hybrid: score = alpha x cosine + (1 - alpha) x autoencoder similarity; alpha is chosen on validation.
Filters: same form (shoppers choose a form); other brands only (a substitute, not the same brand's template).
"""
import math
import re

import numpy as np
import pandas as pd

from nutriguard.config import CFG, RULES, SEED

M4 = CFG["m4_recommender"]
TO_MG = RULES["to_mg"]
# Nutrition-facts lines and blend headers never name what a product is for, so they cannot be its headline ingredient
NOT_HEADLINE = {"calories", "carbohydrate", "sugar", "sodium", "fat", "saturated fat", "trans fat", "cholesterol",
                "added sugars", "calories from fat", "sugar alcohol", "water", "proprietary blend", "blend", "other"}


def _norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def true_items(product_ingredients):
    """NIH record -> one row per (product, standard ingredient) with the dose in standard units (mass in mg)."""
    d = product_ingredients[product_ingredients["name_std"].notna()].copy()
    d["dim"] = np.where(d["unit_std"].isin(list(TO_MG)), "mass", d["unit_std"])
    d["amount_std"] = np.where(d["dim"] == "mass", d["amount_mg"], d["amount"])
    return d[["dsld_id", "name_std", "dim", "amount_std"]]


def build_pool_items(processed):
    """Training pool for the vectorizer and the autoencoder: every eligible DSLD label EXCEPT those of validation
    or test brands (the same leakage-free pool as the Step 3 dose reference, about 17,600 labels).
    Takes a few minutes (reads every JSON file once)."""
    from nutriguard.data.build_dataset import load_ingredients
    splits = pd.read_csv(processed / "train_val_test.csv", dtype={"dsld_id": str})
    index = pd.read_csv(processed / "label_index.csv", dtype={"dsld_id": str}, low_memory=False)
    el = pd.read_csv(processed / "eligible_labels.csv", dtype={"dsld_id": str}, low_memory=False)
    held = set(splits.loc[splits["split"] != "train", "brand_key"])
    el["brand_key"] = el["brand"].fillna("").str.lower().str.strip()
    pool = el[~el["brand_key"].isin(held) & (el["brand_key"] != "")][["dsld_id", "form", "brand_key"]]
    ing, _ = load_ingredients(pool, index)
    return true_items(ing).merge(pool, on="dsld_id")


class CompositionVectorizer:
    """Ingredient list -> fixed-length composition vector (see module notes)."""

    def __init__(self, min_df=M4["min_df"], dose_weight=M4["dose_weight"]):
        self.min_df, self.dose_weight = min_df, dose_weight

    def fit(self, items, reference):
        df = items.drop_duplicates(["dsld_id", "name_std"])["name_std"].value_counts()
        n = items["dsld_id"].nunique()
        self.vocab = sorted(df[df >= self.min_df].index)
        self.index = {v: i for i, v in enumerate(self.vocab)}
        self.idf = np.array([math.log((1 + n) / (1 + df[v])) + 1 for v in self.vocab], dtype=np.float32)
        self.p50 = {f"{r.name_std}|{r.dim}": float(r.p50) for r in reference.itertuples() if r.p50 and r.p50 > 0}
        return self

    def _dose_factor(self, name, dim, amount):
        p50 = self.p50.get(f"{name}|{dim}")
        if p50 is None or amount is None or pd.isna(amount) or amount <= 0:
            return 1.0
        return 1.0 + self.dose_weight * math.tanh(math.log10(amount / p50))

    def transform(self, items, ids):
        """items: rows with dsld_id, name_std, dim, amount_std (true record or pipeline output). ids: row order.
        Returns (X weighted and scaled to length 1, P presence 0/1). Unknown names are ignored."""
        pos = {i: k for k, i in enumerate(ids)}
        X = np.zeros((len(ids), len(self.vocab)), dtype=np.float32)
        for r in items.itertuples():
            k, j = pos.get(r.dsld_id), self.index.get(r.name_std)
            if k is None or j is None:
                continue
            w = self.idf[j] * self._dose_factor(r.name_std, r.dim, r.amount_std)
            X[k, j] = max(X[k, j], w)                       # duplicate rows of one ingredient: keep the largest
        P = (X > 0).astype(np.float32)
        return unit_rows(X), P

    def to_dict(self):
        return {"vocab": self.vocab, "idf": self.idf.tolist(), "p50": self.p50,
                "min_df": self.min_df, "dose_weight": self.dose_weight}

    @classmethod
    def from_dict(cls, d):
        v = cls(d["min_df"], d["dose_weight"])
        v.vocab, v.idf, v.p50 = d["vocab"], np.array(d["idf"], dtype=np.float32), d["p50"]
        v.index = {n: i for i, n in enumerate(v.vocab)}
        return v


def unit_rows(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return np.divide(X, n, out=np.zeros_like(X), where=n > 0)


# ----------------------------------------------------------------------------------------------- autoencoder
def build_autoencoder(n_in, hidden=M4["hidden"], latent=M4["latent"], dropout=M4["dropout"]):
    import torch.nn as nn

    class DenoisingAutoencoder(nn.Module):
        """n_in -> hidden -> latent (the product code) -> hidden -> n_in scores (one per ingredient)."""

        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, latent))
            self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, n_in))

        def forward(self, x):
            return self.decoder(self.encoder(x))

    return DenoisingAutoencoder()


def corrupt(x, rng, drop=M4["drop_prob"], jitter=M4["dose_jitter"]):
    """Damage a batch the way reading a label does: drop each ingredient with probability `drop` (missed lines)
    and jitter the remaining weights (dose read slightly wrong). Never drop every ingredient of a product."""
    import torch
    keep = (torch.rand(x.shape, generator=rng) > drop).float()
    nz = x > 0
    empty = ((keep * nz).sum(1) == 0) & (nz.sum(1) > 0)
    keep[empty] = 1.0                                     # a product left with nothing keeps its ingredients
    noise = torch.exp(jitter * torch.randn(x.shape, generator=rng))
    y = x * keep * noise
    return y / y.norm(dim=1, keepdim=True).clamp_min(1e-8)


def multinomial_loss(logits, target):
    """Mult-DAE loss: the decoder outputs a probability over ingredients (softmax); the target is the clean
    composition scaled to sum 1. Suits sparse lists (most products have under 15 of about 900 ingredients)."""
    import torch
    t = target / target.sum(1, keepdim=True).clamp_min(1e-8)
    return -(torch.log_softmax(logits, 1) * t).sum(1).mean()


def train_autoencoder(X_train, X_val, seed=SEED, epochs=M4["epochs"], lr=M4["learning_rate"],
                      batch_size=M4["batch_size"], patience=M4["patience"], verbose=True):
    """Early stopping on the validation loss (validation copies damaged once, with a fixed seed)."""
    import torch
    torch.manual_seed(seed)
    model = build_autoencoder(X_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    xt, xv = torch.tensor(X_train), torch.tensor(X_val)
    g = torch.Generator().manual_seed(seed)
    xv_noisy = corrupt(xv, torch.Generator().manual_seed(seed + 1))
    best, best_state, wait, hist = float("inf"), None, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xt), generator=g)
        tot = 0.0
        for i in range(0, len(xt), batch_size):
            b = xt[perm[i:i + batch_size]]
            loss = multinomial_loss(model(corrupt(b, g)), b)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vl = multinomial_loss(model(xv_noisy), xv).item()
        hist.append({"epoch": ep, "train_loss": tot / len(xt), "val_loss": vl})
        if vl < best - 1e-4:
            best, wait = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if verbose and (ep % 10 == 0 or wait == 0 and ep <= 5):
            print(f"epoch {ep:3d}  train {tot / len(xt):.4f}  val {vl:.4f}{'  *best' if wait == 0 else ''}")
        if wait >= patience:
            if verbose:
                print(f"early stop at epoch {ep}; best epoch {ep - patience} (val loss {best:.4f})")
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(hist)


def embed(model, X, kind="latent"):
    """kind='latent': the 64-number code; kind='recon': the rebuilt composition (fills in missing ingredients).
    Rows scaled to length 1, so dot products are cosine similarities. Empty inputs stay all-zero."""
    import torch
    with torch.no_grad():
        x = torch.tensor(X)
        out = model.encoder(x) if kind == "latent" else torch.softmax(model(x), 1)
    out = unit_rows(out.numpy().astype(np.float32))
    out[np.linalg.norm(X, axis=1) == 0] = 0
    return out


# ----------------------------------------------------------------------------------------------- retrieval
def scores(q, cat, q_ae=None, cat_ae=None, alpha=1.0):
    """Similarity of every query to every catalogue product. alpha=1: cosine only; alpha=0: autoencoder only."""
    s = alpha * (q @ cat.T)
    if alpha < 1:
        s = s + (1 - alpha) * (q_ae @ cat_ae.T)
    return s


FORM_OPTIONS = ("same", "other", "any")        # or one form name, e.g. "tablets"


def top_k(S, q_meta, cat_meta, k=M4["top_k"], same_form=True, other_brand=True, form=None):
    """Indices of the k best catalogue products per query, after the filters. A query with an empty composition
    (nothing read) gets no recommendations.
    form: 'same' (default, as evaluated): only the query's own form;
          'other': only OTHER forms ('this composition is also sold as ...', e.g. when the gummy is out of stock);
          'any':   every form;
          a form name ('tablets', 'powders' ...): only that form.
    same_form=False is the older way to say form='any'."""
    S = S.copy()
    form = form or ("same" if same_form else "any")
    qid, cid = q_meta["dsld_id"].to_numpy(), cat_meta["dsld_id"].to_numpy()
    S[qid[:, None] == cid[None, :]] = -np.inf
    qf, cf = q_meta["form"].to_numpy()[:, None], cat_meta["form"].to_numpy()[None, :]
    if form == "same":
        S[qf != cf] = -np.inf
    elif form == "other":
        S[qf == cf] = -np.inf
    elif form != "any":
        if form not in set(cat_meta["form"]):
            raise ValueError(f"form must be one of {FORM_OPTIONS} or a catalogue form, not {form!r}")
        S[:, cat_meta["form"].to_numpy() != form] = -np.inf
    if other_brand:
        S[q_meta["brand"].to_numpy()[:, None] == cat_meta["brand"].to_numpy()[None, :]] = -np.inf
    out = []
    for i in range(len(S)):
        if not np.isfinite(S[i]).any() or np.nanmax(np.where(np.isfinite(S[i]), S[i], np.nan)) <= 0:
            out.append(np.array([], dtype=int))
            continue
        idx = np.argsort(-S[i])[:k]
        out.append(idx[np.isfinite(S[i, idx])])
    return out


# ----------------------------------------------------------------------------------------------- evaluation
def synonym_lookup(synonyms):
    lk = {}
    for a, b in zip(synonyms["name_clean"], synonyms["name_std"]):
        lk.setdefault(_norm(a), b)
    for b in synonyms["name_std"].unique():
        lk.setdefault(_norm(b), b)
    return lk


def headline_ingredient(product_name, ingredients, lookup):
    """The ingredient the product is named after ('Melatonin 3 mg Sublingual' -> melatonin), or None.
    Longest word run (4 words down to 1) of the product name that is a known ingredient name AND is in the
    product's own NIH record. Comes from the product NAME, which the models never see: a fair relevance judge."""
    have = set(ingredients) - NOT_HEADLINE
    t = _norm(product_name).split()
    for n in range(4, 0, -1):
        for i in range(len(t) - n + 1):
            k = " ".join(t[i:i + n])
            if len(k) >= 3 and lookup.get(k) in have:
                return lookup[k]
    return None


def precision_at_k(recs, q_meta, cat_meta, cat_sets, k=M4["top_k"]):
    """Per query: P@k (headline) = share of the k slots filled with a product containing the query's headline
    ingredient (NaN if the query has none); P@k (type) = share with the same NIH product type.
    Empty slots count as not relevant, so a query with nothing read scores 0."""
    head, ptype = q_meta["headline"].to_numpy(), q_meta["product_type"].to_numpy()
    cat_type = cat_meta["product_type"].to_numpy()
    ph, pt = [], []
    for i, r in enumerate(recs):
        pt.append(sum(cat_type[j] == ptype[i] for j in r) / k)
        ph.append(np.nan if head[i] is None or pd.isna(head[i]) else sum(head[i] in cat_sets[j] for j in r) / k)
    return np.array(ph, dtype=float), np.array(pt, dtype=float)


def paired_bootstrap(a, b, n=2000, seed=SEED):
    """Mean difference a - b over queries, with a 95% interval from resampling queries (pairs kept together)."""
    m = ~(np.isnan(a) | np.isnan(b))
    d = a[m] - b[m]
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), float((boots <= 0).mean())
