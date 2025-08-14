# -*- coding: utf-8 -*-
"""Graph configuration for the Goodreads dataset.

要点：
1) 关系名与 graph.json 中的邻接键严格对齐：author / publisher / series / similar_books
2) 节点类型与图中 features['node_type'] 一致：book / author / publisher / series（全小写）
3) 可选：暴露 feature-as-pseudo-node，便于 Planner 把“书的页数/体裁”等改写为 NodeFeature 读取
4) 新增：TRIPLE_CONSTRAINTS 显式三元组 (src_type, rel, dst_type)，与原有结构并存
"""

# --------------------------- (Optional) few-shots ----------------------------
RELATION_FEWSHOTS = """
Example >>
Query: Are there any books by the same author and from the same publisher as the book "The Fires of Merlin (The Lost Years of Merlin, #3)"?
Tokens:
- books
- author
- publisher
- The Fires of Merlin (The Lost Years of Merlin, #3)
assistant: {"relations": [
  ["The Fires of Merlin (The Lost Years of Merlin, #3)","by","author"],
  ["books","by","author"],
  ["The Fires of Merlin (The Lost Years of Merlin, #3)","from","publisher"],
  ["books","from","publisher"]
]}
""".strip()

KEYWORD_FEWSHOTS = (
    'Q: "Are there any books by the same author and from the same publisher as '
    'the book The Fires of Merlin (The Lost Years of Merlin, #3)?"\n'
    'A: ["books", "author", "publisher", "The Fires of Merlin (The Lost Years of Merlin, #3)"]\n'
)

# --------------------------- Canonical node types ----------------------------
# 必须与图里 features["node_type"] 一致（你的日志里显示为全小写）
NODE_TYPES = [
    "book",
    "author",
    "publisher",
    "series",
]

# 允许被当作“节点类型关键词”的词（用于拦截把类型名当检索词的误用）
NODETYPE_KEYWORDS = {t.lower() for t in NODE_TYPES}

# ----------------------- Edge allow-list & direction -------------------------
# ★ 这些关系名必须与 graph.json 的 neighbors 键逐字相同 ★
TYPE_CONSTRAINTS = {
    # book 节点可以沿着如下关系外跳
    "book": {"author", "publisher", "series", "similar_books"},
    # 反向：从 author/publisher/series 可以回到 book
    "author": {"book"},
    "publisher": {"book"},
    "series": {"book"},
}

# 新增：显式 (src_type, rel, dst_type) 三元组，供 Planner/Builder 严格校验
# 注意：rel 必须是 neighbors 中可用的关系键；reverse 方向由 REVERSE_MAP 决定
TRIPLE_CONSTRAINTS = [
    ("book", "author", "author"),
    ("book", "publisher", "publisher"),
    ("book", "series", "series"),
    ("book", "similar_books", "book"),
]

# （可选）如果你想在“反向 hop 合法性”上更严格一些，可以填上正向的 (src_type, dst_type)
# GraphAgent 会用它来判断 reverse 是否有效；allowed_relations 本身仍是无向的。
REVERSE_MAP = {
    "author": ("book", "author"),          # 正向 book→author，则 reverse 代表 author→book
    "publisher": ("book", "publisher"),
    "series": ("book", "series"),
    "similar_books": ("book", "book"),
}

# ---------------------- (Optional) feature-as-pseudo-node --------------------
# 暴露“伪节点类型”，仅供 Planner 识别并在运行期重写为 NodeFeature
FEATURE_NODE_TYPES = {
    "country_code",
    "language_code",
    "is_ebook",
    "title",
    "description",
    "format",
    "num_pages",
    "publication_year",
    "url",
    "popular_shelves",
    "genres",
}
# 让这些“伪类型”也能被当作关键词（可选）
NODETYPE_KEYWORDS |= {t.lower() for t in FEATURE_NODE_TYPES}

# 从真实类型到伪类型的映射，用于把“跳到伪节点”改写为读取具体属性
# 注意：这些 rel 仅供 Planner 参考；真正执行时会改写为 NodeFeature(attr=...)
FEATURE_EDGE_MAP = {
    ("book", "country_code"):      {"rel": "book-has_country_code-country_code",      "attr": "country_code"},
    ("book", "language_code"):     {"rel": "book-has_language_code-language_code",    "attr": "language_code"},
    ("book", "is_ebook"):          {"rel": "book-has_is_ebook-is_ebook",              "attr": "is_ebook"},
    ("book", "title"):             {"rel": "book-has_title-title",                    "attr": "title"},
    ("book", "description"):       {"rel": "book-has_description-description",        "attr": "description"},
    ("book", "format"):            {"rel": "book-has_format-format",                  "attr": "format"},
    ("book", "num_pages"):         {"rel": "book-has_num_pages-num_pages",            "attr": "num_pages"},
    ("book", "publication_year"):  {"rel": "book-has_publication_year-publication_year", "attr": "publication_year"},
    ("book", "url"):               {"rel": "book-has_url-url",                        "attr": "url"},
    ("book", "popular_shelves"):   {"rel": "book-has_popular_shelves-popular_shelves","attr": "popular_shelves"},
    ("book", "genres"):            {"rel": "book-has_genres-genres",                  "attr": "genres"},
    ("series", "description"):     {"rel": "series-has_description-description",      "attr": "description"},
}

# 反查：某个伪类型属于哪个真实类型、对应哪一个属性键（调试/提示用）
FEATURE_OF = {
    "country_code":     {"base": "book",   "attr": "country_code"},
    "language_code":    {"base": "book",   "attr": "language_code"},
    "is_ebook":         {"base": "book",   "attr": "is_ebook"},
    "title":            {"base": "book",   "attr": "title"},
    "description":      {"base": "book",   "attr": "description"},
    "format":           {"base": "book",   "attr": "format"},
    "num_pages":        {"base": "book",   "attr": "num_pages"},
    "publication_year": {"base": "book",   "attr": "publication_year"},
    "url":              {"base": "book",   "attr": "url"},
    "popular_shelves":  {"base": "book",   "attr": "popular_shelves"},
    "genres":           {"base": "book",   "attr": "genres"},
}

# ------------------------------ Aliases --------------------------------------
# 简单同义词与复数归一化（可按需扩展）
ALIAS = {
    "country code": "country_code",
    "language code": "language_code",
    "ebook": "is_ebook",
    "pages": "num_pages",
    "publication year": "publication_year",
    "popular shelf": "popular_shelves",
    "shelves": "popular_shelves",
    "genre": "genres",
    "link": "url",
    "titles": "title",
}

# 自然语言触发词到真实关系名的映射（补齐常见同义词）
RELATION_ALIASES = {
    # 作者
    "by": "author",
    "written by": "author",
    "authored by": "author",
    "penned by": "author",

    # 出版社
    "from": "publisher",
    "published by": "publisher",
    "issued by": "publisher",
    "imprint": "publisher",
    "press": "publisher",
    "publishing house": "publisher",

    # 丛书 / 系列
    "in": "series",
    "in the same series": "series",
    "in series": "series",
    "part of": "series",
    "belongs to": "series",
    "installment of": "series",
    "volume in": "series",

    # 相似图书
    "similar to": "similar_books",
    "similar": "similar_books",
    "like": "similar_books",
    "like this book": "similar_books",
    "related books": "similar_books",
}

