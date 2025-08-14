# -*- coding: utf-8 -*-
"""Graph configuration for the dblp dataset.

新增：
- TRIPLE_CONSTRAINTS: (src_type, rel, dst_type)
- RELATION_ALIASES: “written/authored/penned by / published in / cites / cited by …” 等
"""

RELATION_FEWSHOTS = """
Example 1 >>
Query: Which compound can treat both psoriasis and rheumatoid arthritis?
Tokens:
- Compound
- psoriasis
- rheumatoid arthritis
assistant: {"relations": [["Compound","treats",["psoriasis","rheumatoid arthritis"]]]}

Example 2 >>
Query: What disease located in the hippocampus can be alleviated by Ibuprofen?
Tokens:
- Disease
- Ibuprofen
- hippocampus
assistant: {"relations": [["hippocampus","in","Disease"], ["Ibuprofen","alleviates","Disease"]]}

Example 3 >>
Query: Which pathway is participated by most genes downregulated in disease with Vomiting?
Tokens:
- Disease
- Gene
- Pathway
- Vomiting
assistant: {"relations": [["Disease","with","Vomiting"], ["Gene","downregulated in","Disease"], ["Gene","participate in","Pathway"]]}
""".strip()

# 关键词抽取 few-shots（可选）
KEYWORD_FEWSHOTS = 'Q: "What is the disease related to TCTE1 and located in the strand of hair?"\nA: ["disease", "TCTE1", "strand of hair"]'

# Canonical node types in the DBLP knowledge graph
NODE_TYPES = [
    "Paper",
    "Author",
    "Venue",
]

# Lower-cased variants used for quick keyword checks
NODETYPE_KEYWORDS = {t.lower() for t in NODE_TYPES}

TYPE_CONSTRAINTS = {
    "Paper": {
        "Paper-written_by-Author",
        "Paper-published_in-Venue",
        "Paper-references-Paper",
        "Paper-cited_by-Paper",
    },
    "Author": {
        "Author-writes-Paper",
    },
    "Venue": {
        "Venue-publishes-Paper",
    },
}

# 新增：显式 (src_type, rel, dst_type) 三元组
TRIPLE_CONSTRAINTS = [
    ("Paper",  "Paper-written_by-Author", "Author"),
    ("Paper",  "Paper-published_in-Venue","Venue"),
    ("Paper",  "Paper-references-Paper",  "Paper"),
    ("Paper",  "Paper-cited_by-Paper",    "Paper"),
    ("Author", "Author-writes-Paper",     "Paper"),
    ("Venue",  "Venue-publishes-Paper",   "Paper"),
]

REVERSE_MAP = {
    "Paper-written_by-Author": ("Paper", "Author"),
    "Paper-published_in-Venue": ("Paper", "Venue"),
    "Paper-references-Paper": ("Paper", "Paper"),
    "Paper-cited_by-Paper": ("Paper", "Paper"),
    "Author-writes-Paper": ("Author", "Paper"),
    "Venue-publishes-Paper": ("Venue", "Paper"),
}

# ---------------------- (NEW) feature-as-pseudo-node -------------------------
FEATURE_NODE_TYPES = {"Abstract", "Keywords", "Lang", "Year", "Organization"}
NODETYPE_KEYWORDS |= {t.lower() for t in FEATURE_NODE_TYPES}

FEATURE_EDGE_MAP = {
    ("Paper", "Abstract"): {"rel": "Paper-has_abstract-Abstract", "attr": "abstract"},
    ("Paper", "Keywords"): {"rel": "Paper-has_keywords-Keywords", "attr": "keywords"},
    ("Paper", "Lang"): {"rel": "Paper-has_lang-Lang", "attr": "lang"},
    ("Paper", "Year"): {"rel": "Paper-has_year-Year", "attr": "year"},
    ("Author", "Organization"): {"rel": "Author-has_organization-Organization", "attr": "organization"},
}

FEATURE_OF = {
    "Abstract": {"base": "Paper", "attr": "abstract"},
    "Keywords": {"base": "Paper", "attr": "keywords"},
    "Lang": {"base": "Paper", "attr": "lang"},
    "Year": {"base": "Paper", "attr": "year"},
    "Organization": {"base": "Author", "attr": "organization"},
}

ALIAS = {
    "abstracts": "abstract",
    "keyword": "keywords",
    "language": "lang",
    "languages": "lang",
    "years": "year",
    "titles": "title",
    "org": "organization",
    "affiliation": "organization",
}

# 新增：自然语言关系触发词到真实关系名
RELATION_ALIASES = {
    # 作者
    "written by": "Paper-written_by-Author",
    "authored by": "Paper-written_by-Author",
    "penned by": "Paper-written_by-Author",

    # 发表场所
    "published in": "Paper-published_in-Venue",
    "presented at": "Paper-published_in-Venue",
    "appeared in": "Paper-published_in-Venue",

    # 引用关系
    "references": "Paper-references-Paper",
    "cites": "Paper-references-Paper",

    # 被引用
    "cited by": "Paper-cited_by-Paper",

    # 反向（如有需要用于 NL 到反向关系）
    "writes": "Author-writes-Paper",
    "publishes": "Venue-publishes-Paper",
}

