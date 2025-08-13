"""Graph configuration for the amazon dataset."""
RELATION_FEWSHOTS = """
Example >>
Query: Search for other items under the same brand and category as KIM KARDASHIAN GOLD by Kim Kardashian for WOMEN: BODY LOTION 3.4 OZ.
Tokens:
- items
- same brand
- same category
- KIM KARDASHIAN GOLD by Kim Kardashian for WOMEN: BODY LOTION 3.4 OZ.
assistant: {"relations": [
  ["KIM KARDASHIAN GOLD by Kim Kardashian for WOMEN: BODY LOTION 3.4 OZ.","under","brand"],
  ["items","under","brand"],
  ["KIM KARDASHIAN GOLD by Kim Kardashian for WOMEN: BODY LOTION 3.4 OZ.","under","category"],
  ["items","under","category"]
]}

""".strip()

# 关键词抽取 few-shots（可选）
KEYWORD_FEWSHOTS = 'Q: "Search for other items under the same brand and category as KIM KARDASHIAN GOLD by Kim Kardashian for WOMEN: BODY LOTION 3.4 OZ."
A: ["items", "brand", "category", "KIM KARDASHIAN GOLD by Kim Kardashian for WOMEN: BODY LOTION 3.4 OZ"]
'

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

# ---------------------- (NEW) feature-as-pseudo-node -------------------------
# Expose pseudo node types to upstream components; runtime planner rewrites them
# into NodeFeature accesses.
FEATURE_NODE_TYPES = {"Description", "Price", "Img", "Category"}

# Allow keyword classification to match these pseudo node types
NODETYPE_KEYWORDS |= {t.lower() for t in FEATURE_NODE_TYPES}

# Declare virtual edges from real types to pseudo types and annotate the
# underlying attribute name. The planner uses this to rewrite hops into
# NodeFeature operations. There is no need to include these edges in
# TYPE_CONSTRAINTS or REVERSE_MAP; they are only recognized during planning.
FEATURE_EDGE_MAP = {
    ("Item", "Description"): {"rel": "Item-has_description-Description", "attr": "description"},
    ("Item", "Price"): {"rel": "Item-has_price-Price", "attr": "price"},
    ("Item", "Img"): {"rel": "Item-has_img-Img", "attr": "img"},
    ("Item", "Category"): {"rel": "Item-has_category-Category", "attr": "category"},
}

# (Optional) reverse lookup: which real type a pseudo type belongs to and the
# attribute key. Useful for debugging or prompting.
FEATURE_OF = {
    "Description": {"base": "Item", "attr": "description"},
    "Price": {"base": "Item", "attr": "price"},
    "Img": {"base": "Item", "attr": "img"},
    "Category": {"base": "Item", "attr": "category"},
}

# (Optional) simple aliases. If keyword extraction already normalizes, this can
# be empty.
ALIAS = {
    "descriptions": "description",
    "prices": "price",
    "image": "img",
    "images": "img",
    "categories": "category",
    "brand name": "brand",
    "titles": "title",
}

