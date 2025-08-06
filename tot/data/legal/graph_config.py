"""Graph configuration for the legal dataset."""

# Canonical node types in the Legal knowledge graph
NODE_TYPES = [
    "Opinion",
    "Opinion_cluster",
    "Docket",
    "Court",
]

# Lower-cased variants used for quick keyword checks
NODETYPE_KEYWORDS = {t.lower() for t in NODE_TYPES}

TYPE_CONSTRAINTS = {
    "Opinion": {
        "Opinion-references-Opinion",
        "Opinion-cited_by-Opinion",
        "Opinion-belongs_to-Opinion_cluster",
    },
    "Opinion_cluster": {
        "Opinion_cluster-includes-Opinion",
        "Opinion_cluster-belongs_to-Docket",
    },
    "Docket": {
        "Docket-includes-Opinion_cluster",
        "Docket-belongs_to-Court",
    },
    "Court": {
        "Court-includes-Docket",
    },
}

REVERSE_MAP = {
    "Opinion-references-Opinion": ("Opinion", "Opinion"),
    "Opinion-cited_by-Opinion": ("Opinion", "Opinion"),
    "Opinion-belongs_to-Opinion_cluster": ("Opinion", "Opinion_cluster"),
    "Opinion_cluster-includes-Opinion": ("Opinion_cluster", "Opinion"),
    "Opinion_cluster-belongs_to-Docket": ("Opinion_cluster", "Docket"),
    "Docket-includes-Opinion_cluster": ("Docket", "Opinion_cluster"),
    "Docket-belongs_to-Court": ("Docket", "Court"),
    "Court-includes-Docket": ("Court", "Docket"),
}

