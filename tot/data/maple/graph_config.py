"""Graph configuration for the maple dataset."""

# Canonical node types in the Maple knowledge graph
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
FEATURE_NODE_TYPES = {"Abstract", "Year", "Label"}

# Allow keyword classification to match these pseudo node types
NODETYPE_KEYWORDS |= {t.lower() for t in FEATURE_NODE_TYPES}

# Declare virtual edges from real types to pseudo types and annotate the
# underlying attribute name. The planner uses this to rewrite hops into
# NodeFeature operations. There is no need to include these edges in
# TYPE_CONSTRAINTS or REVERSE_MAP; they are only recognized during planning.
FEATURE_EDGE_MAP = {
    ("Paper", "Abstract"): {"rel": "Paper-has_abstract-Abstract", "attr": "abstract"},
    ("Paper", "Year"): {"rel": "Paper-has_year-Year", "attr": "year"},
    ("Paper", "Label"): {"rel": "Paper-has_label-Label", "attr": "label"},
}

# (Optional) reverse lookup: which real type a pseudo type belongs to and the
# attribute key. Useful for debugging or prompting.
FEATURE_OF = {
    "Abstract": {"base": "Paper", "attr": "abstract"},
    "Year": {"base": "Paper", "attr": "year"},
    "Label": {"base": "Paper", "attr": "label"},
}

# (Optional) simple aliases. If keyword extraction already normalizes, this can
# be empty.
ALIAS = {
    "abstracts": "abstract",
    "years": "year",
    "labels": "label",
    "titles": "title",
}
