# -*- coding: utf-8 -*-
"""Graph configuration for the amazon dataset.

新增：
- TRIPLE_CONSTRAINTS: (src_type, rel, dst_type)
- RELATION_ALIASES: 补齐“also viewed / also bought / bought together / under brand/category”等同义表达
"""

# ---- (可选) few-shot：把自然语言关系短语映射到图里可用的关系名 ----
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

  ["KIM KARDASHIAN GOLD by Kim Kardashian for WOMEN: BODY LOTION 3.4 OZ.","under","category"],   # ← 特征，不是真正的边
  ["items","under","category"]                                                                  # ← 规划期会被改写成 NodeFeature("category")
]}
""".strip()

# ---- (可选) 关键词 few-shot ----
KEYWORD_FEWSHOTS = (
    'Q: "Search for other items under the same brand and category as '
    'KIM KARDASHIAN GOLD by Kim Kardashian for WOMEN: BODY LOTION 3.4 OZ."\n'
    'A: ["items", "brand", "category", "KIM KARDASHIAN GOLD by Kim Kardashian for WOMEN: BODY LOTION 3.4 OZ"]\n'
)

# ---- 真实图里的节点类型（用于上游分类器；一般用大写规范名）----
NODE_TYPES = [
    "Item",
    "Brand",
]

# 这些词在用户Query里出现时，视作“类型词”，防止被当成检索关键字
NODETYPE_KEYWORDS = {t.lower() for t in NODE_TYPES}

# ---- 允许的关系（名字必须与 graph.json 的 neighbors 键一致！）----
TYPE_CONSTRAINTS = {
    # Item可以沿这些边出去
    "Item": {
        "brand",
        "also_viewed_item",
        "buy_after_viewing_item",
        "also_bought_item",
        "bought_together_item",

        # （若你的图里关系键是无“_item”的短名，也一并列上以兼容不同构建版本）
        "also_viewed",
        "buy_after_viewing",
        "also_bought",
        "bought_together",
    },
    # Brand可以连回它的商品（不同构建脚本可能叫 item 或 has_item；都列入白名单）
    "Brand": {
        "item",
        "has_item",
    },
}

# ---- 新增：显式 (src_type, rel, dst_type) 三元组 ----
TRIPLE_CONSTRAINTS = [
    ("Item", "brand", "Brand"),

    ("Item", "also_viewed_item", "Item"),
    ("Item", "buy_after_viewing_item", "Item"),
    ("Item", "also_bought_item", "Item"),
    ("Item", "bought_together_item", "Item"),

    # 兼容短名（不同构建版本）
    ("Item", "also_viewed", "Item"),
    ("Item", "buy_after_viewing", "Item"),
    ("Item", "also_bought", "Item"),
    ("Item", "bought_together", "Item"),

    # Brand -> Item（若图里存在这些邻接键）
    ("Brand", "item", "Item"),
    ("Brand", "has_item", "Item"),
]

# ----（可选）方向合法性：声明“正向”的(src_type, dst_type)，以支持 reverse 检查 ----
# 注意：键仍然必须是 neighbors 的实际关系名；这里我们同时覆盖了可能的别名。
REVERSE_MAP = {
    "brand": ("Item", "Brand"),

    "also_viewed_item": ("Item", "Item"),
    "buy_after_viewing_item": ("Item", "Item"),
    "also_bought_item": ("Item", "Item"),
    "bought_together_item": ("Item", "Item"),

    # 兼容短名
    "also_viewed": ("Item", "Item"),
    "buy_after_viewing": ("Item", "Item"),
    "also_bought": ("Item", "Item"),
    "bought_together": ("Item", "Item"),

    # Brand → Item 的反向边（若图中存在）
    "item": ("Brand", "Item"),
    "has_item": ("Brand", "Item"),
}

# ---------------------- (NEW) feature-as-pseudo-node -------------------------
# 让“特征”在上游规划阶段看起来像节点类型，随后在运行时被改写为 NodeFeature 读取。
FEATURE_NODE_TYPES = {"Title", "Description", "Price", "Img", "Category"}

# 这些“伪类型”同样加入类型关键词集合，便于抽取器识别
NODETYPE_KEYWORDS |= {t.lower() for t in FEATURE_NODE_TYPES}

# 声明“虚拟边”：真实类型 → 伪类型，并标注真实的属性键
# 这些边不会出现在 TYPE_CONSTRAINTS/REVERSE_MAP；规划器看到它们会把 Hop 改写为 NodeFeature。
FEATURE_EDGE_MAP = {
    ("Item", "Title"):       {"rel": "Item-has_title-Title",               "attr": "title"},
    ("Item", "Description"): {"rel": "Item-has_description-Description",   "attr": "description"},
    ("Item", "Price"):       {"rel": "Item-has_price-Price",               "attr": "price"},
    ("Item", "Img"):         {"rel": "Item-has_img-Img",                   "attr": "img"},
    ("Item", "Category"):    {"rel": "Item-has_category-Category",         "attr": "category"},
}

# 反查：伪类型对应哪个真实类型、哪个属性（调试/提示用）
FEATURE_OF = {
    "Title":       {"base": "Item", "attr": "title"},
    "Description": {"base": "Item", "attr": "description"},
    "Price":       {"base": "Item", "attr": "price"},
    "Img":         {"base": "Item", "attr": "img"},
    "Category":    {"base": "Item", "attr": "category"},
}

# （可选）简单别名（抽取/归一化时使用）
ALIAS = {
    "descriptions": "description",
    "prices": "price",
    "image": "img",
    "images": "img",
    "photo": "img",
    "pictures": "img",
    "categories": "category",

    "brand name": "brand",
    "brand names": "brand",

    "titles": "title",
    "name of the item": "title",
}

# 新增：自然语言关系同义词到图里关系键/伪类型的映射
# 说明：Category 属于伪类型，借助 FEATURE_EDGE_MAP 在运行期改写为 NodeFeature。
RELATION_ALIASES = {
    # Brand / 品牌
    "same brand": "brand",
    "by brand": "brand",
    "from brand": "brand",
    "under brand": "brand",
    "brand": "brand",
    "maker": "brand",
    "manufacturer": "brand",

    # 协同行为关系
    "also viewed": "also_viewed_item",
    "people also viewed": "also_viewed_item",
    "customers also viewed": "also_viewed_item",

    "also bought": "also_bought_item",
    "customers also bought": "also_bought_item",

    "frequently bought together": "bought_together_item",
    "bought together": "bought_together_item",

    "buy after viewing": "buy_after_viewing_item",
    "after viewing": "buy_after_viewing_item",

    # Category / 类目（伪类型触发词）
    "same category": "Category",
    "under category": "Category",
    "in category": "Category",
    "in the same category": "Category",
    "category": "Category",
}
