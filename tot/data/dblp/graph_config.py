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

Example 4 >>
Query: Who has written both the "Energy-Efficient Continuous-Time ΣΔ Modulators for Broadband Wireless Systems" and "Reconfigurable RF-to-Digital CT ΣΔ Modulator with Tunable Notch and FIR-DAC" papers?
Tokens:
- author
- Energy-Efficient Continuous-Time ΣΔ Modulators for Broadband Wireless Systems
- Reconfigurable RF-to-Digital CT ΣΔ Modulator with Tunable Notch and FIR-DAC
assistant: {"relations": [
  ["Energy-Efficient Continuous-Time ΣΔ Modulators for Broadband Wireless Systems","written by","author"],
  ["Reconfigurable RF-to-Digital CT ΣΔ Modulator with Tunable Notch and FIR-DAC","written by","author"]
]}

Example 5 >>
Query: Who within Dept. of Electrical & Computer Engineering, University of Toronto has the highest number of collaborations with author Elena Petrova?
Tokens:
- author
- organization
- Elena Petrova
- Dept. of Electrical & Computer Engineering, University of Toronto
assistant: {"relations": [
  ["Elena Petrova","in","Dept. of Electrical & Computer Engineering, University of Toronto"],
  ["author","in","Dept. of Electrical & Computer Engineering, University of Toronto"],
  ["Elena Petrova","writes","paper"],
  ["author","writes","paper"]
]}
""".strip()


KEYWORD_FEWSHOTS = """
Q: "Where has the paper 'On the evaluation of the Eigenvalues of a banded toeplitz block matrix' been published?"
A: ["paper", "venue", "On the evaluation of the Eigenvalues of a banded toeplitz block matrix"]

Q: "Can you tell me the affiliation of the researcher Coke Ferreiro?"
A: ["author", "organization", "Coke Ferreiro"]

Q: "Who has written both the \\"Energy-Efficient Continuous-Time ΣΔ Modulators for Broadband Wireless Systems\\" and \\"Reconfigurable RF-to-Digital CT ΣΔ Modulator with Tunable Notch and FIR-DAC\\" papers?"
A: ["paper", "paper", "author", "Energy-Efficient Continuous-Time ΣΔ Modulators for Broadband Wireless Systems", "Reconfigurable RF-to-Digital CT ΣΔ Modulator with Tunable Notch and FIR-DAC"]

Q: "Who within Dept. of Electrical & Computer Engineering, University of Toronto has the highest number of collaborations with author Elena Petrova?"
A: ["author", "organization", "Elena Petrova", "Dept. of Electrical & Computer Engineering, University of Toronto"]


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




