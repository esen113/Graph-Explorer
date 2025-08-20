# -*- coding: utf-8 -*-
"""
Graph configuration for the Amazon dataset (edge-key relations, no predicate strings).

要点：
1) 关系名必须与 graph.json 的 neighbors 键严格一致：
   - item → brand / also_viewed_item / buy_after_viewing_item / also_bought_item / bought_together_item
   - brand → has_item（或 item，视构建脚本不同，二者都白名单）
2) 节点类型与 features['node_type'] 一致（全部小写）：item / brand
3) 可选：暴露 feature-as-pseudo-node，Planner 将“title/price”等改写为 NodeFeature 读取
"""

# --------------------------- (Optional) few-shots ----------------------------
RELATION_FEWSHOTS = """
Example >>
Query: Search for other items under the same brand and category as "KIM KARDASHIAN GOLD by Kim Kardashian for WOMEN: BODY LOTION 3.4 OZ".
Tokens:
- items
- brand
- category
- KIM KARDASHIAN GOLD by Kim Kardashian for WOMEN: BODY LOTION 3.4 OZ
assistant: {"relations": [
  ["KIM KARDASHIAN GOLD by Kim Kardashian for WOMEN: BODY LOTION 3.4 OZ","under","brand"],
  ["items","under","brand"],
  ["KIM KARDASHIAN GOLD by Kim Kardashian for WOMEN: BODY LOTION 3.4 OZ","under","category"], 
  ["items","under","category"]
  ]}
Example >>
Query: What is the most popular category name of the bought-together items with "TrailPro WM62 MTB Shoes - Women's"?
Tokens:
- items
- category
- TrailPro WM62 MTB Shoes - Women's
assistant: {"relations": [
  ["TrailPro WM62 MTB Shoes - Women's","bought_together_item","item"],
  ["items","under","category"]
  ]}
""".strip()

KEYWORD_FEWSHOTS = (
  'Q: "What is the brand of item Easy Provider Covert Acoustic Tube Earpiece 2 PIN for Motorola Radio?"\n'
  'A: ["brand","brand","Easy Provider Covert Acoustic Tube Earpiece 2 PIN for Motorola Radio"]\n'

  'Q: "What is the average price of items bought together with Tribest BPA Free Personal Blender, Compact Package (PB-150)?"\n'
  'A: ["items","Tribest BPA Free Personal Blender, Compact Package (PB-150)","price"]\n'

  'Q: "What is the most popular category name of the bought‑together items with Shimano SH‑WM62 Mountain Bike Shoes - Women\'s?"\n'
  'A: ["items","Shimano SH-WM62 Mountain Bike Shoes - Women\'s","category"]\n'

  'Q: "Find items under the same brand and category as KIM KARDASHIAN GOLD by Kim Kardashian for WOMEN: BODY LOTION 3.4 OZ."\n'
  'A: ["items","brand","category","KIM KARDASHIAN GOLD by Kim Kardashian for WOMEN: BODY LOTION 3.4 OZ."]\n'

  'Q: "Under which category is the item The Honest Kitchen Keen Dehydrated Dog Food classified?"\n'
  'A: ["The Honest Kitchen Keen Dehydrated Dog Food classified","category"]\n'

   


)

# --------------------------- Canonical node types ----------------------------
NODE_TYPES = [
    "item",
    "brand",
]
NODETYPE_KEYWORDS = {t.lower() for t in NODE_TYPES}

# ----------------------- Edge allow-list & direction -------------------------
TYPE_CONSTRAINTS = {
    "item": {
        "brand",
        "also_viewed_item",
        "buy_after_viewing_item",
        "also_bought_item",
        "bought_together_item",
        # 有些构建使用短名：
        "also_viewed",
        "buy_after_viewing",
        "also_bought",
        "bought_together",
    },
    "brand": {"has_item", "item"},
}

# 显式 (src_type, rel, dst_type)
TRIPLE_CONSTRAINTS = [
    ("item", "brand", "brand"),

    ("item", "also_viewed_item", "item"),
    ("item", "buy_after_viewing_item", "item"),
    ("item", "also_bought_item", "item"),
    ("item", "bought_together_item", "item"),

    # 兼容短名
    ("item", "also_viewed", "item"),
    ("item", "buy_after_viewing", "item"),
    ("item", "also_bought", "item"),
    ("item", "bought_together", "item"),

    ("brand", "has_item", "item"),
    ("brand", "item", "item"),
]

# reverse 合法性（键用“正向关系名”）
REVERSE_MAP = {
    "brand": ("item", "brand"),

    "also_viewed_item": ("item", "item"),
    "buy_after_viewing_item": ("item", "item"),
    "also_bought_item": ("item", "item"),
    "bought_together_item": ("item", "item"),

    # 短名
    "also_viewed": ("item", "item"),
    "buy_after_viewing": ("item", "item"),
    "also_bought": ("item", "item"),
    "bought_together": ("item", "item"),
    # 注：brand→item 的反向边名在图中通常叫 "has_item" 或 "item"，
    # 此处不需要把这俩写进 REVERSE_MAP；从 brand 起跳时用 rel="brand", reverse=True。
}

# （可选）自然语言 → 关系别名（帮助抽取器归一化；不影响执行）
RELATION_ALIASES = {
    "same brand": "brand",
    "under brand": "brand",
    "brand of": "brand",
    "also viewed": "also_viewed_item",
    "customers also viewed": "also_viewed_item",
    "buy after viewing": "buy_after_viewing_item",
    "also bought": "also_bought_item",
    "bought together": "bought_together_item",
}

# ---------------------- (Optional) feature-as-pseudo-node --------------------
FEATURE_NODE_TYPES = {"title", "description", "price", "img", "category"}
NODETYPE_KEYWORDS |= {t.lower() for t in FEATURE_NODE_TYPES}

FEATURE_EDGE_MAP = {
    ("item", "title"):       {"rel": "item-has_title-title",             "attr": "title"},
    ("item", "description"): {"rel": "item-has_description-description", "attr": "description"},
    ("item", "price"):       {"rel": "item-has_price-price",             "attr": "price"},
    ("item", "img"):         {"rel": "item-has_img-img",                 "attr": "img"},
    ("item", "category"):    {"rel": "item-has_category-category",       "attr": "category"},
}

FEATURE_OF = {
    "title":       {"base": "item", "attr": "title"},
    "description": {"base": "item", "attr": "description"},
    "price":       {"base": "item", "attr": "price"},
    "img":         {"base": "item", "attr": "img"},
    "category":    {"base": "item", "attr": "category"},
}


