# -*- coding: utf-8 -*-
"""
Graph configuration for the DBLP dataset.

改动要点
--------
1) 加入面向 DBLP 的 Few‑shots：
   - 关键词抽取（2 条）：QID 25、13
   - 关系抽取（3 条）：QID 93、108、109
2) 定义 DBLP 常用关系、三元约束、同义词映射（written/authored/penned by、published in、
   cites / cited by / quoted by、affiliation 等）。
3) 引入“特征即伪节点”建模（Organization 等），便于把作者单位作为可匹配的属性/节点。

这份配置会被：
- 关键词抽取器读取 KEYWORD_FEWSHOTS
- 关系抽取器读取 RELATION_FEWSHOTS 与 RELATION_ALIASES
- 规划/子图构建读取 NODE_TYPES、TYPE_CONSTRAINTS、TRIPLE_CONSTRAINTS、REVERSE_MAP
- 特征边改写读取 FEATURE_NODE_TYPES / FEATURE_EDGE_MAP / FEATURE_OF
"""

# ========================= Few-shots =========================

# 关系抽取 few‑shots（使用你给的 QID: 93, 108, 109）
RELATION_FEWSHOTS = """
Example 1 >>
Query: What is the number of papers cited by the paper "The roofline model for oceanic climate applications"?
Tokens:
- Paper
- The roofline model for oceanic climate applications
assistant: {"relations": [["The roofline model for oceanic climate applications","cited by","Paper"]]}

Example 2 >>
Query: What is the most frequently cited paper written by Amanda Minter at Harvard TH Chan Sch Publ Hlth, Ctr Communicable Dis Dynam, Dept Epidemiol, Boston, MA 02115 USA?
Tokens:
- paper
- Amanda Minter
- Harvard TH Chan Sch Publ Hlth, Ctr Communicable Dis Dynam, Dept Epidemiol, Boston, MA 02115 USA
assistant: {"relations": [["Amanda Minter","at","Harvard TH Chan Sch Publ Hlth, Ctr Communicable Dis Dynam, Dept Epidemiol, Boston, MA 02115 USA"], ["Amanda Minter","writes","Paper"],["Paper","cited by","Paper"]]}

Example 3 >>
Query: The most quoted paper of Anna Bogacka in School of English & Center for Speech and Language Processing|Adam Mickiewicz University is what?
Tokens:
- paper
- Anna Bogacka
- School of English & Center for Speech and Language Processing|Adam Mickiewicz University
assistant: {"relations": [["Anna Bogacka","in","School of English & Center for Speech and Language Processing|Adam Mickiewicz University"], ["Anna Bogacka","writes","Paper"], ["Paper","cited by","Paper"]]}
""".strip()

# 关键词抽取 few‑shots（使用你给的 QID: 25, 13）
KEYWORD_FEWSHOTS = """
Q: "Where has the paper \"On the evaluation of the Eigenvalues of a banded toeplitz block matrix\" been published?"
A: ["Paper", "Venue", "On the evaluation of the Eigenvalues of a banded toeplitz block matrix"]

Q: "Can you tell me the affiliation of the researcher Coke Ferreiro?"
A: ["Author", "Organization", "Coke Ferreiro"]
""".strip()

# ========================= Graph schema =========================

# Canonical node types in the DBLP knowledge graph
NODE_TYPES = [
    "Paper",
    "Author",
    "Venue",
]

# Lower‑cased variants used for quick keyword checks
NODETYPE_KEYWORDS = {t.lower() for t in NODE_TYPES}

# Allowed relations per *source* node type (canonical relation names)
TYPE_CONSTRAINTS = {
    "Paper": {
        "Paper-written_by-Author",
        "Paper-published_in-Venue",
        "Paper-references-Paper",
        "Paper-cited_by-Paper",
    },
    "Author": {
        "Author-writes-Paper",
        # 组织作为“伪节点”时，真正执行阶段会改写为 NodeFeature
        "Author-has_organization-Organization",
    },
    "Venue": {
        "Venue-publishes-Paper",
    },
}

# 显式三元组 (src_type, rel, dst_type)
TRIPLE_CONSTRAINTS = [
    ("Paper",  "Paper-written_by-Author", "Author"),
    ("Paper",  "Paper-published_in-Venue","Venue"),
    ("Paper",  "Paper-references-Paper",  "Paper"),
    ("Paper",  "Paper-cited_by-Paper",    "Paper"),
    ("Author", "Author-writes-Paper",     "Paper"),
    ("Author", "Author-has_organization-Organization", "Organization"),
    ("Venue",  "Venue-publishes-Paper",   "Paper"),
]

# 用于方向校验：键为“正向关系名”，值为(正向 src_type, 正向 dst_type)
REVERSE_MAP = {
    "Paper-written_by-Author": ("Paper", "Author"),
    "Paper-published_in-Venue": ("Paper", "Venue"),
    "Paper-references-Paper": ("Paper", "Paper"),
    "Paper-cited_by-Paper": ("Paper", "Paper"),
    "Author-writes-Paper": ("Author", "Paper"),
    "Author-has_organization-Organization": ("Author", "Organization"),
    "Venue-publishes-Paper": ("Venue", "Paper"),
}

# ========================= Relation aliases =========================
# 将自然语言里的多样表述归一到上面的 canonical 关系名
RELATION_ALIASES = {
    # authorship
    "written by": "Paper-written_by-Author",
    "authored by": "Paper-written_by-Author",
    "penned by": "Paper-written_by-Author",
    "by author": "Paper-written_by-Author",
    "writes": "Author-writes-Paper",

    # venue / publication
    "published in": "Paper-published_in-Venue",
    "published at": "Paper-published_in-Venue",
    "appeared in": "Paper-published_in-Venue",
    "venue": "Paper-published_in-Venue",
    "from publisher": "Paper-published_in-Venue",

    # citation
    "cites": "Paper-references-Paper",
    "references": "Paper-references-Paper",
    "cited by": "Paper-cited_by-Paper",
    "quoted by": "Paper-cited_by-Paper",
    "most quoted": "Paper-cited_by-Paper",
    "most frequently cited": "Paper-cited_by-Paper",

    # affiliation (pseudo-edge -> NodeFeature 改写)
    "affiliation": "Author-has_organization-Organization",
    "has organization": "Author-has_organization-Organization",
    "works at": "Author-has_organization-Organization",
    "at organization": "Author-has_organization-Organization",
}

# ========================= Feature-as-pseudo-node =========================
# 把“属性”暴露为可联结的伪节点，Planner 在线性化时会把 Hop 改写为 NodeFeature/Scan

FEATURE_NODE_TYPES = {"Abstract", "Keywords", "Lang", "Year", "Organization"}
NODETYPE_KEYWORDS |= {t.lower() for t in FEATURE_NODE_TYPES}

FEATURE_EDGE_MAP = {
    ("Paper", "Abstract"): {"rel": "Paper-has_abstract-Abstract", "attr": "abstract"},
    ("Paper", "Keywords"): {"rel": "Paper-has_keywords-Keywords", "attr": "keywords"},
    ("Paper", "Lang"): {"rel": "Paper-has_lang-Lang", "attr": "lang"},
    ("Paper", "Year"): {"rel": "Paper-has_year-Year", "attr": "year"},
    ("Author", "Organization"): {"rel": "Author-has_organization-Organization", "attr": "organization"},
}

# 伪节点到其“宿主类型/属性名”的映射（供运行时回译）
FEATURE_OF = {
    "Abstract": {"base": "Paper", "attr": "abstract"},
    "Keywords": {"base": "Paper", "attr": "keywords"},
    "Lang": {"base": "Paper", "attr": "lang"},
    "Year": {"base": "Paper", "attr": "year"},
    "Organization": {"base": "Author", "attr": "organization"},
}



