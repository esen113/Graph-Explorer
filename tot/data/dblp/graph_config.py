"""Graph configuration for the dblp dataset."""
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

REVERSE_MAP = {
    "Paper-written_by-Author": ("Paper", "Author"),
    "Paper-published_in-Venue": ("Paper", "Venue"),
    "Paper-references-Paper": ("Paper", "Paper"),
    "Paper-cited_by-Paper": ("Paper", "Paper"),
    "Author-writes-Paper": ("Author", "Paper"),
    "Venue-publishes-Paper": ("Venue", "Paper"),
}

# ---------------------- (NEW) feature-as-pseudo-node -------------------------
# Expose pseudo node types to upstream components; runtime planner rewrites them
# into NodeFeature accesses.
FEATURE_NODE_TYPES = {"Abstract", "Keywords", "Lang", "Year", "Organization"}

# Allow keyword classification to match these pseudo node types
NODETYPE_KEYWORDS |= {t.lower() for t in FEATURE_NODE_TYPES}

# Declare virtual edges from real types to pseudo types and annotate the
# underlying attribute name. The planner uses this to rewrite hops into
# NodeFeature operations. There is no need to include these edges in
# TYPE_CONSTRAINTS or REVERSE_MAP; they are only recognized during planning.
FEATURE_EDGE_MAP = {
    ("Paper", "Abstract"): {"rel": "Paper-has_abstract-Abstract", "attr": "abstract"},
    ("Paper", "Keywords"): {"rel": "Paper-has_keywords-Keywords", "attr": "keywords"},
    ("Paper", "Lang"): {"rel": "Paper-has_lang-Lang", "attr": "lang"},
    ("Paper", "Year"): {"rel": "Paper-has_year-Year", "attr": "year"},
    ("Author", "Organization"): {"rel": "Author-has_organization-Organization", "attr": "organization"},
}

# (Optional) reverse lookup: which real type a pseudo type belongs to and the
# attribute key. Useful for debugging or prompting.
FEATURE_OF = {
    "Abstract": {"base": "Paper", "attr": "abstract"},
    "Keywords": {"base": "Paper", "attr": "keywords"},
    "Lang": {"base": "Paper", "attr": "lang"},
    "Year": {"base": "Paper", "attr": "year"},
    "Organization": {"base": "Author", "attr": "organization"},
}

# (Optional) simple aliases. If keyword extraction already normalizes, this can
# be empty.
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

