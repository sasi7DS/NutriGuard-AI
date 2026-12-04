"""Download label PDFs from the NIH file server and save page 1 as a JPG.

The address comes from config.yaml (images.pdf_url) and is built from the label ID.
Every attempt is written to a log, so a stopped run resumes:
  - 'ok'        image saved
  - 'failed'    permanent: no PDF on the server, or not a PDF  -> never retried
  - 'temporary' network problem (timeout, connection error, server busy) -> retried on the next run
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd
import pymupdf
import requests

from nutriguard.config import CFG, IMAGES, PROCESSED

HEADERS = {"User-Agent": "NutriGuard-capstone-student-project"}
LOG = PROCESSED / "download_log.csv"
LOG_COLS = ["dsld_id", "form", "status", "detail", "pages", "seconds", "time"]
_lock = threading.Lock()
_session = threading.local()


class PermanentError(Exception):
    """The label has no usable PDF; retrying will not help."""


def _http():
    if not hasattr(_session, "s"):
        _session.s = requests.Session()
        _session.s.headers.update(HEADERS)
    return _session.s


def image_path(dsld_id, form):
    return IMAGES / form / f"{dsld_id}.jpg"


def fetch_pdf(dsld_id):
    """Returns the PDF bytes. Raises PermanentError, or the last network error."""
    cfg = CFG["images"]
    url = cfg["pdf_url"].format(id=dsld_id)
    timeout = (cfg.get("connect_timeout", 10), cfg.get("read_timeout", 30))
    last = None
    for attempt in range(cfg.get("retries", 2) + 1):
        try:
            r = _http().get(url, timeout=timeout)
            if r.status_code == 404:
                raise PermanentError("no PDF on the server (404)")
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"server busy ({r.status_code})")
            r.raise_for_status()
            if not r.content.startswith(b"%PDF"):
                raise PermanentError("reply was not a PDF")
            return r.content
        except PermanentError:
            raise
        except Exception as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise last


def save_first_page(pdf_bytes, out_path, dpi=None):
    """Render page 1 of the PDF to a JPG. Returns the number of pages."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pages = doc.page_count
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc[0].get_pixmap(dpi=dpi or CFG["images"]["dpi"]).save(str(out_path), jpg_quality=90)
    doc.close()
    return pages


def _is_permanent(status, detail):
    """Older logs marked network timeouts as 'failed'; only 404 / not-a-PDF are truly permanent."""
    d = str(detail)
    return status == "failed" and ("404" in d or "not a PDF" in d)


_upgraded = False


def _upgrade_log():
    """Convert a log written by the first version of this file to the current columns (once)."""
    global _upgraded
    if _upgraded or not LOG.exists():
        _upgraded = True
        return
    _upgraded = True
    old = pd.read_csv(LOG, dtype={"dsld_id": str})
    if list(old.columns) == LOG_COLS:
        return
    old["status"] = [("failed" if _is_permanent(s, d) else "temporary") if s == "failed" else s
                     for s, d in zip(old["status"], old["detail"])]
    old.reindex(columns=LOG_COLS).to_csv(LOG, index=False)
    print("download_log.csv converted to the new format")


def read_log():
    _upgrade_log()
    return pd.read_csv(LOG, dtype={"dsld_id": str}) if LOG.exists() else pd.DataFrame(columns=LOG_COLS)


def _append_log(row):
    with _lock:
        _upgrade_log()
        pd.DataFrame([row]).reindex(columns=LOG_COLS).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)


def download_one(dsld_id, form):
    """Download one label image. Returns 'ok', 'exists', 'failed' or 'temporary'."""
    out = image_path(dsld_id, form)
    if out.exists():
        return "exists"
    t0 = time.perf_counter()
    row = {"dsld_id": dsld_id, "form": form, "pages": None, "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    try:
        row["pages"] = save_first_page(fetch_pdf(dsld_id), out)
        row.update(status="ok", detail="")
    except PermanentError as e:
        row.update(status="failed", detail=str(e))
    except Exception as e:
        row.update(status="temporary", detail=f"{type(e).__name__}: {e}"[:200])
    row["seconds"] = round(time.perf_counter() - t0, 2)
    _append_log(row)
    time.sleep(CFG["images"]["pause_seconds"])
    return row["status"]


def _permanent_failures():
    log = read_log()
    if log.empty:
        return set()
    last = log.drop_duplicates("dsld_id", keep="last")
    return set(last.loc[[_is_permanent(s, d) for s, d in zip(last["status"], last["detail"])], "dsld_id"])


def collect(candidates, per_form, workers=None, progress_every=50):
    """candidates: DataFrame with dsld_id and form, already shuffled (the order is the priority).
    per_form: a number, or a dict {form: number}.
    Downloads in priority order until each form has its target, a few at a time in parallel.
    Labels that failed permanently in an earlier run are skipped; temporary failures are retried."""
    workers = workers or CFG["images"].get("workers", 4)
    skip = _permanent_failures()
    chosen = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for form, group in candidates.groupby("form", sort=False):
            need = per_form[form] if isinstance(per_form, dict) else per_form
            queue = [p for p in group["dsld_id"] if p not in skip]
            have, pos, t0, last_print, temporary = 0, 0, time.time(), 0, 0
            while have < need and pos < len(queue):
                batch = queue[pos: pos + min(need - have, workers * 2)]
                pos += len(batch)
                for pid, status in zip(batch, pool.map(lambda p: download_one(p, form), batch)):
                    if status in ("ok", "exists"):
                        have += 1
                        chosen.append(pid)
                    elif status == "temporary":
                        temporary += 1
                if have - last_print >= progress_every or have >= need:
                    last_print = have
                    rate = have / max(time.time() - t0, 1e-6)
                    left = (need - have) / rate / 60 if rate > 0 else float("nan")
                    print(f"  {form}: {have}/{need}  ({rate:.1f} images/s, about {left:.0f} min left, "
                          f"{temporary} temporary errors)")
            msg = "" if have >= need else "  <- not enough candidates (rerun to retry temporary errors)"
            print(f"{form:10s} {have}/{need} images{msg}")
    return chosen


# ---------------------------------------------------------------- resolution check and re-render (Step 4)
def _largest_image(page):
    """The biggest picture on the page: (pixel width, pixel height, shown width in points, share of page)."""
    best = None
    page_area = page.rect.width * page.rect.height
    for img in page.get_images(full=True):
        xref, w, h = img[0], img[2], img[3]
        for r in page.get_image_rects(xref):
            share = (r.width * r.height) / page_area if page_area else 0
            if best is None or share > best[3]:
                best = (w, h, r.width, share)
    return best


def native_dpi(page, min_share=0.3):
    """dpi at which page 1 shows its main picture pixel-for-pixel. None if the label is vector text
    (no picture covering at least min_share of the page): vector text stays sharp at any dpi."""
    best = _largest_image(page)
    if not best or best[3] < min_share or best[2] <= 0:
        return None
    return 72 * best[0] / best[2]


def pdf_resolution(dsld_id):
    """Compare the picture inside the label PDF with the image saved at the configured dpi."""
    dpi = CFG["images"]["dpi"]
    doc = pymupdf.open(stream=fetch_pdf(dsld_id), filetype="pdf")
    page = doc[0]
    best = _largest_image(page)
    nd = native_dpi(page)
    out = {"dsld_id": dsld_id, "page_inches": f'{page.rect.width / 72:.1f} x {page.rect.height / 72:.1f}',
           "saved_px": f"{round(page.rect.width * dpi / 72)} x {round(page.rect.height * dpi / 72)}",
           "pdf_type": "picture" if nd else "vector text",
           "picture_px": f"{best[0]} x {best[1]}" if best else "-",
           "picture_share_of_page": round(best[3], 2) if best else 0.0,
           "native_dpi": round(nd) if nd else None,
           "gain_vs_saved": round(nd / dpi, 2) if nd else None}
    doc.close()
    return out


def render_dpi(page):
    """Best dpi for one label: the picture's own resolution (raster PDFs) or enough for the target size
    (vector PDFs), never below the configured dpi, never above max_dpi or max_long_side."""
    rc = CFG["images"]["rerender"]
    base = CFG["images"]["dpi"]
    long_pt = max(page.rect.width, page.rect.height)
    nd = native_dpi(page)
    want = nd if nd else 72 * rc["vector_long_side"] / long_pt
    cap = min(rc["max_dpi"], 72 * rc["max_long_side"] / long_pt)
    return max(base, min(want, cap)) if cap >= base else cap


RERENDER_LOG = PROCESSED / "rerender_log.csv"


def rerender_one(dsld_id, form):
    """Download the PDF again and overwrite the saved image at the best dpi. Returns a log row."""
    t0 = time.perf_counter()
    row = {"dsld_id": dsld_id, "form": form}
    try:
        doc = pymupdf.open(stream=fetch_pdf(dsld_id), filetype="pdf")
        page = doc[0]
        dpi = render_dpi(page)
        pix = page.get_pixmap(dpi=round(dpi))
        out = image_path(dsld_id, form)
        out.parent.mkdir(parents=True, exist_ok=True)
        pix.save(str(out), jpg_quality=90)
        row.update(status="ok", dpi=round(dpi), width=pix.width, height=pix.height, detail="")
        doc.close()
    except Exception as e:
        row.update(status="temporary" if not isinstance(e, PermanentError) else "failed",
                   detail=f"{type(e).__name__}: {e}"[:200])
    row["seconds"] = round(time.perf_counter() - t0, 2)
    with _lock:
        pd.DataFrame([row]).to_csv(RERENDER_LOG, mode="a", header=not RERENDER_LOG.exists(), index=False)
    time.sleep(CFG["images"]["pause_seconds"])
    return row


def rerender_all(labels, workers=None, progress_every=100):
    """Re-render every label image (dsld_id, form) at its best dpi. Resumes: labels already 'ok' in
    rerender_log.csv are skipped; 'temporary' ones are retried on the next run."""
    workers = workers or CFG["images"].get("workers", 4)
    done = set()
    if RERENDER_LOG.exists():
        log = pd.read_csv(RERENDER_LOG, dtype={"dsld_id": str})
        done = set(log.loc[log["status"] == "ok", "dsld_id"])
    todo = labels[~labels["dsld_id"].isin(done)]
    print(f"{len(done)} already re-rendered, {len(todo)} to do")
    t0, rows = time.time(), []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(lambda a: rerender_one(*a), zip(todo["dsld_id"], todo["form"])), 1):
            rows.append(row)
            if i % progress_every == 0 or i == len(todo):
                rate = i / max(time.time() - t0, 1e-6)
                print(f"  {i}/{len(todo)}  ({rate:.1f} images/s, about {(len(todo) - i) / rate / 60:.0f} min left)", flush=True)
    return pd.DataFrame(rows)
