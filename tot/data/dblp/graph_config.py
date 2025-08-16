# -*- coding: utf-8 -*-
"""
Graph configuration for the DBLP dataset (edge-key relations, no predicate strings).

要点：
1) 关系名 = 邻接键：
   - paper → author / venue / references / cited_by
   - author → paper
   - venue → paper
2) 节点类型（全部小写）：paper / author / venue
3) 暴露 Paper 的 abstract/keywords/lang/year 以及 Author 的 organization 作为伪节点特征
"""

# ========================= Few-shots（可选） =========================
RELATION_FEWSHOTS = """
Example 1 >>
Query: What is the number of papers cited by the paper "The roofline model for oceanic climate applications"?
Tokens:
- paper
- The roofline model for oceanic climate applications
assistant: {"relations": [["The roofline model for oceanic climate applications","cited by","paper"]]}

Example 2 >>
Query: What is the most frequently cited paper written by Amanda Minter at Harvard TH Chan Sch Publ Hlth?
Tokens:
- paper
- Amanda Minter
- Harvard TH Chan Sch Publ Hlth
assistant: {"relations": [
  ["Amanda Minter","in","Harvard TH Chan Sch Publ Hlth"],
  ["Amanda Minter","writes","paper"],
  ["paper","cited by","paper"]
]}

Example 3 >>
Query: The most quoted paper of Anna Bogacka in School of English & Center for Speech and Language Processing is what?
Tokens:
- paper
- Anna Bogacka
- School of English & Center for Speech and Language Processing
assistant: {"relations": [
  ["Anna Bogacka","in","School of English & Center for Speech and Language Processing"],
  ["Anna Bogacka","writes","paper"],
  ["paper","cited by","paper"]
]}
""".strip()

KEYWORD_FEWSHOTS = """
Q: "Where has the paper 'On the evaluation of the Eigenvalues of a banded toeplitz block matrix' been published?"
A: ["paper", "venue", "On the evaluation of the Eigenvalues of a banded toeplitz block matrix"]

Q: "Can you tell me the affiliation of the researcher Coke Ferreiro?"
A: ["author", "organization", "Coke Ferreiro"]
""".strip()

# ========================= Graph schema =========================
NODE_TYPES = ["paper", "author", "venue"]
NODETYPE_KEYWORDS = {t.lower() for t in NODE_TYPES}

TYPE_CONSTRAINTS = {
    "paper": {"author", "venue", "references", "cited_by"},
    "author": {"paper"},
    "venue": {"paper"},
}

# 显式 (src_type, rel, dst_type)
TRIPLE_CONSTRAINTS = [
    ("paper", "author", "author"),
    ("paper", "venue", "venue"),
    ("paper", "references", "paper"),
    ("paper", "cited_by", "paper"),
    ("author", "paper", "paper"),
    ("venue", "paper", "paper"),
]

# reverse 合法性（键用“正向关系名”）
REVERSE_MAP = {
    "author": ("paper", "author"),
    "venue": ("paper", "venue"),
    "references": ("paper", "paper"),
    "cited_by": ("paper", "paper"),
    # 注：author/venue 回到 paper 的边名是 "paper"；
    # 从 author/venue 起跳时用 rel="author"/"venue", reverse=True，不需要把 "paper" 写进 REVERSE_MAP。
}

# 自然语言别名（可选）
RELATION_ALIASES = {
    # authorship
    "written by": "author",
    "authored by": "author",
    "penned by": "author",
    "writes": "author",  # 反向时会用 reverse=True

    # venue
    "published in": "venue",
    "appeared in": "venue",
    "venue": "venue",
    "journal": "venue",
    "conference": "venue",

    # citation
    "cites": "references",
    "references": "references",
    "cited by": "cited_by",
    "quoted by": "cited_by",

    # affiliation（feature，而非边）
    "affiliation": "organization",
    "works at": "organization",
    "at organization": "organization",
    "in": "organization",
}

# ========================= Feature-as-pseudo-node =========================
FEATURE_NODE_TYPES = {"abstract", "keywords", "lang", "year", "organization"}
NODETYPE_KEYWORDS |= {t.lower() for t in FEATURE_NODE_TYPES}

FEATURE_EDGE_MAP = {
    ("paper", "abstract"): {"rel": "paper-has_abstract-abstract", "attr": "abstract"},
    ("paper", "keywords"): {"rel": "paper-has_keywords-keywords", "attr": "keywords"},
    ("paper", "lang"):     {"rel": "paper-has_lang-lang",         "attr": "lang"},
    ("paper", "year"):     {"rel": "paper-has_year-year",         "attr": "year"},
    ("author", "organization"): {"rel": "author-has_organization-organization", "attr": "organization"},
}

FEATURE_OF = {
    "abstract": {"base": "paper", "attr": "abstract"},
    "keywords": {"base": "paper", "attr": "keywords"},
    "lang":     {"base": "paper", "attr": "lang"},
    "year":     {"base": "paper", "attr": "year"},
    "organization": {"base": "author", "attr": "organization"},
}




