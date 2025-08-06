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
