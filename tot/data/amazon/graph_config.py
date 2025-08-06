"""Graph configuration for the amazon dataset."""

# Canonical node types in the Amazon knowledge graph
NODE_TYPES = [
    "Item",
    "Brand",
]

# Lower-cased variants used for quick keyword checks
NODETYPE_KEYWORDS = {t.lower() for t in NODE_TYPES}

TYPE_CONSTRAINTS = {
    "Item": {
        "Item-has_brand-Brand",
        "Item-also_viewed-Item",
        "Item-buy_after_viewing-Item",
        "Item-also_bought-Item",
        "Item-bought_together-Item",
    },
    "Brand": {
        "Brand-has_item-Item",
    },
}

REVERSE_MAP = {
    "Item-has_brand-Brand": ("Item", "Brand"),
    "Item-also_viewed-Item": ("Item", "Item"),
    "Item-buy_after_viewing-Item": ("Item", "Item"),
    "Item-also_bought-Item": ("Item", "Item"),
    "Item-bought_together-Item": ("Item", "Item"),
    "Brand-has_item-Item": ("Brand", "Item"),
}

