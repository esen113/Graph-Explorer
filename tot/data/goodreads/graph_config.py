"""Graph configuration for the goodreads dataset."""

# Canonical node types in the Goodreads knowledge graph
NODE_TYPES = [
    "Book",
    "Author",
    "Publisher",
    "Series",
]

# Lower-cased variants used for quick keyword checks
NODETYPE_KEYWORDS = {t.lower() for t in NODE_TYPES}

TYPE_CONSTRAINTS = {
    "Book": {
        "Book-written_by-Author",
        "Book-published_by-Publisher",
        "Book-belongs_to-Series",
        "Book-similar_to-Book",
    },
    "Author": {
        "Author-writes-Book",
    },
    "Publisher": {
        "Publisher-publishes-Book",
    },
    "Series": {
        "Series-includes-Book",
    },
}

REVERSE_MAP = {
    "Book-written_by-Author": ("Book", "Author"),
    "Book-published_by-Publisher": ("Book", "Publisher"),
    "Book-belongs_to-Series": ("Book", "Series"),
    "Book-similar_to-Book": ("Book", "Book"),
    "Author-writes-Book": ("Author", "Book"),
    "Publisher-publishes-Book": ("Publisher", "Book"),
    "Series-includes-Book": ("Series", "Book"),
}

