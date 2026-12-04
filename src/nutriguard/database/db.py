"""Database connection (Step 14).

The connection string comes from the DATABASE_URL environment variable, read from the private .env file:
    DATABASE_URL=postgresql://user:password@ep-xxxx.ap-southeast-1.aws.neon.tech/neondb?sslmode=require
Without it, a local SQLite file (data/nutriguard.db) is used, so tests and quick trials need no server.
The code is the same for both: SQLAlchemy translates it to each database's SQL.
"""
import os

import pandas as pd
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.orm import sessionmaker

from nutriguard.config import DATA, PROCESSED
from nutriguard.database.models import Base, Ingredient, Product

_ENGINES = {}


def database_url():
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url or "YOUR_PASSWORD" in url:
        return f"sqlite:///{(DATA / 'nutriguard.db').as_posix()}"
    if url.startswith("postgres://"):                     # some providers still give the old scheme name
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        url = "postgresql+" + _pg_driver() + "://" + url[len("postgresql://"):]
    return url


def _pg_driver():
    """Name the PostgreSQL driver explicitly. SQLAlchemy 2.1 changed the default for a plain postgresql:// URL
    from psycopg2 to psycopg (version 3); use whichever one is installed (psycopg2-binary is in requirements.txt)."""
    import importlib.util
    if importlib.util.find_spec("psycopg") is not None:
        return "psycopg"
    if importlib.util.find_spec("psycopg2") is not None:
        return "psycopg2"
    raise ImportError("No PostgreSQL driver: run  pip install psycopg2-binary")


def get_engine(url=None):
    url = url or database_url()
    if url not in _ENGINES:
        kw = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {
            "pool_pre_ping": True,     # Neon pauses when idle: test each pooled connection before using it
            "pool_recycle": 300}
        _ENGINES[url] = create_engine(url, **kw)
    return _ENGINES[url]


def session_factory(url=None):
    return sessionmaker(bind=get_engine(url), expire_on_commit=False)


def describe(url=None):
    """Where the data lives, without the password (safe to print)."""
    e = get_engine(url)
    return f"{e.dialect.name}://{e.url.host or e.url.database}"


def init_db(url=None):
    """Create any missing tables (existing tables and their rows are kept)."""
    Base.metadata.create_all(get_engine(url))


def load_catalogue(session, replace=False, chunk=2000):
    """Load the 3,000 catalogue products and their ingredient rows (Step 3 outputs). Skips if already loaded,
    unless replace=True. Returns (products, ingredients) counted in the database."""
    n = session.scalar(select(func.count()).select_from(Product))
    if n and not replace:
        return n, session.scalar(select(func.count()).select_from(Ingredient))
    if replace:
        session.query(Ingredient).delete()
        session.query(Product).delete()
        session.commit()
    meta = pd.read_csv(PROCESSED / "product_metadata.csv", dtype={"dsld_id": str})
    ing = pd.read_csv(PROCESSED / "product_ingredients.csv", dtype={"dsld_id": str}, low_memory=False)
    none = lambda v: None if pd.isna(v) else v
    session.add_all([Product(id=r.dsld_id, name=str(r.product_name)[:300], brand=none(r.brand), form=r.form,
                             product_type=none(r.product_type), market_status=none(r.market_status), split=none(r.split))
                     for r in meta.itertuples()])
    session.commit()
    rows = [dict(product_id=r.dsld_id, row_order=int(r.row_order), name=str(r.ingredient)[:300], name_std=none(r.name_std),
                 amount=none(r.amount), unit=none(r.unit_std), operator=none(r.operator))
            for r in ing[ing["dsld_id"].isin(meta["dsld_id"])].itertuples()]
    for i in range(0, len(rows), chunk):                  # in chunks: fewer round trips to a cloud database
        session.execute(Ingredient.__table__.insert(), rows[i:i + chunk])
        session.commit()
    return (session.scalar(select(func.count()).select_from(Product)),
            session.scalar(select(func.count()).select_from(Ingredient)))


def ping(url=None):
    with get_engine(url).connect() as c:
        return c.execute(text("select 1")).scalar() == 1
