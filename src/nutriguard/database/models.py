"""Database tables (Step 14), as SQLAlchemy ORM classes. The same code works on PostgreSQL (Neon) and SQLite.

    products ─1:n─ ingredients            the catalogue (3,000 NIH labels): browsing and "similar products"
    extractions ─1:n─ extraction_items    every photo analysed by the API, and what was read from it
    extraction_items ─1:n─ reviews        a person's decision on an item sent to review (approve or correct)

Why separate tables, not one big table: each fact is stored once (a product's name is not repeated on every
ingredient row), links are enforced by foreign keys (a review cannot point to an item that does not exist),
and questions like "items waiting for review" become one indexed query.
"""
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Product(Base):
    __tablename__ = "products"
    id: Mapped[str] = mapped_column(String(20), primary_key=True)              # NIH DSLD id
    name: Mapped[str] = mapped_column(String(300))
    brand: Mapped[str | None] = mapped_column(String(200), index=True)
    form: Mapped[str] = mapped_column(String(20), index=True)
    product_type: Mapped[str | None] = mapped_column(String(100))
    market_status: Mapped[str | None] = mapped_column(String(30))
    split: Mapped[str | None] = mapped_column(String(10))
    ingredients: Mapped[list["Ingredient"]] = relationship(back_populates="product", cascade="all, delete-orphan",
                                                           order_by="Ingredient.row_order")


class Ingredient(Base):
    __tablename__ = "ingredients"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[str] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"), index=True)
    row_order: Mapped[int] = mapped_column(Integer)
    name: Mapped[str] = mapped_column(String(300))
    name_std: Mapped[str | None] = mapped_column(String(200), index=True)
    amount: Mapped[float | None] = mapped_column(Float)
    unit: Mapped[str | None] = mapped_column(String(20))
    operator: Mapped[str | None] = mapped_column(String(2))
    product: Mapped[Product] = relationship(back_populates="ingredients")


class Extraction(Base):
    __tablename__ = "extractions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    filename: Mapped[str | None] = mapped_column(String(300))
    form: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(30))            # done | rejected_quality | no_text
    p_not_usable: Mapped[float | None] = mapped_column(Float)
    n_panels: Mapped[int | None] = mapped_column(Integer)
    n_items: Mapped[int] = mapped_column(Integer, default=0)
    n_review: Mapped[int] = mapped_column(Integer, default=0)
    summary: Mapped[str | None] = mapped_column(Text)
    summary_source: Mapped[str | None] = mapped_column(String(40))
    seconds: Mapped[float | None] = mapped_column(Float)
    timings: Mapped[str | None] = mapped_column(Text)            # JSON: seconds per stage
    similar: Mapped[str | None] = mapped_column(Text)            # JSON: the 5 similar products at analysis time
    items: Mapped[list["ExtractionItem"]] = relationship(back_populates="extraction", cascade="all, delete-orphan",
                                                         order_by="ExtractionItem.id")


class ExtractionItem(Base):
    __tablename__ = "extraction_items"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    extraction_id: Mapped[int] = mapped_column(ForeignKey("extractions.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(300))
    name_std: Mapped[str | None] = mapped_column(String(200))
    amount: Mapped[float | None] = mapped_column(Float)
    unit: Mapped[str | None] = mapped_column(String(20))
    operator: Mapped[str | None] = mapped_column(String(2))
    line: Mapped[str | None] = mapped_column(Text)
    rule_flags: Mapped[str | None] = mapped_column(Text)
    mandatory_review: Mapped[bool] = mapped_column(Boolean, default=False)
    p_wrong: Mapped[float | None] = mapped_column(Float)
    review: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    ul_ratio: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(20), default="auto", index=True)   # auto | pending | approved | corrected
    extraction: Mapped[Extraction] = relationship(back_populates="items")
    reviews: Mapped[list["Review"]] = relationship(back_populates="item", cascade="all, delete-orphan")


class Review(Base):
    __tablename__ = "reviews"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("extraction_items.id", ondelete="CASCADE"), index=True)
    decision: Mapped[str] = mapped_column(String(20))           # approve | correct
    corrected_name: Mapped[str | None] = mapped_column(String(300))
    corrected_amount: Mapped[float | None] = mapped_column(Float)
    corrected_unit: Mapped[str | None] = mapped_column(String(20))
    reviewer: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    item: Mapped[ExtractionItem] = relationship(back_populates="reviews")
