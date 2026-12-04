"""Read DSLD label JSON files (one file per label) into flat summaries."""
import json
from pathlib import Path


def read_label(path):
    """Read one label file. Returns (record, error_message)."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def walk_rows(rows):
    """Ingredient rows can hold nested rows (parts of a blend): yield all of them."""
    for r in rows or []:
        yield r
        yield from walk_rows(r.get("nestedRows"))


def has_amount(row):
    """True if the row states an amount and a real unit ('NP' / 'Not Present' = not printed on the label)."""
    from nutriguard.preprocessing.text_cleaning import clean_unit
    q = (row.get("quantity") or [{}])[0] or {}
    return q.get("quantity") not in (None, 0) and clean_unit(q.get("unit"))[2]


SAME_PRODUCT = ("same product", "alternate version")   # grouped as one product


def summarise(rec):
    """The facts needed for the audit, from one label record."""
    rows = list(walk_rows(rec.get("ingredientRows")))
    related = sorted({str(r.get("labelId")) for r in rec.get("labelRelationships") or []
                      if any(k in str(r.get("type", "")).lower() for k in SAME_PRODUCT) and r.get("labelId")})
    return {
        "dsld_id": str(rec.get("id")) if rec.get("id") is not None else None,
        "product_name": rec.get("fullName"),
        "brand": rec.get("brandName"),
        "physical_state": (rec.get("physicalState") or {}).get("langualCodeDescription"),
        "product_type": (rec.get("productType") or {}).get("langualCodeDescription"),
        "pdf_file": rec.get("pdf") or None,
        "n_ingredient_rows": len(rows),
        "n_rows_with_amount": sum(has_amount(r) for r in rows),
        "market_status": "off market" if rec.get("offMarket") == 1 else "on market",
        "entry_date": rec.get("entryDate"),
        "related_ids": ";".join(related),
    }
