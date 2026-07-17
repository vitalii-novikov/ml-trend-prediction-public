"""Collapse of 59 fragmented Russian category labels into coarse families.

Families serve as a soft balancing dimension in the split (greedy penalty)
and as a static categorical feature of the global model (Stage 7); keyword
rules are intentionally simple.
First matching rule wins; order matters (e.g. "Молочные продукты / паста"
lands in protein_dairy_plant before meals_convenience).
"""

from __future__ import annotations

CATEGORY_FAMILY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("beverage", ("напит", "вода", "газиров", "кофе", "чай", "пиво", "алко", "коктейл", "гидрат", "beverage")),
    ("snack_sweet", ("снек", "десерт", "шоколад", "выпечк", "конфет", "зернов", "кондитер", "candy", "snack")),
    ("protein_dairy_plant", ("белок", "молоч", "биотех", "food tech", "гриб", "plant-based", "seafood", "овощ", "vegetable", "бобов", "protein")),
    ("meals_convenience", ("готов", "блюда", "доставка", "заморозк", "суп", "пицца", "рестора", "meal prep", "паста")),
    ("global_flavors", ("глобальн", "вкус", "соус", "приправ", "цитрус", "мексикан")),
    ("packaging_ops", ("упаковк", "sustain", "операц", "материал", "цены", "cpg", "operations")),
    ("functional_wellness", ("functional", "wellness", "нутри")),
)


def extract_category_family(category: str) -> str:
    text = category.strip().lower()
    for family, tokens in CATEGORY_FAMILY_RULES:
        if any(token in text for token in tokens):
            return family
    return "other"
