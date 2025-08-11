"""Graph configuration for the biomedical dataset."""

# Canonical node types in the biomedical knowledge graph
NODE_TYPES = [
    "Anatomy",
    "Biological Process",
    "Cellular Component",
    "Compound",
    "Disease",
    "Gene",
    "Molecular Function",
    "Pathway",
    "Pharmacologic Class",
    "Side Effect",
    "Symptom",
]

# Lower-cased variants used for quick keyword checks
NODETYPE_KEYWORDS = {t.lower() for t in NODE_TYPES}

TYPE_CONSTRAINTS = {
    "Anatomy": {
        "Anatomy-downregulates-Gene",
        "Anatomy-expresses-Gene",
        "Anatomy-upregulates-Gene",
    },
    "Compound": {
        "Compound-binds-Gene",
        "Compound-causes-Side Effect",
        "Compound-downregulates-Gene",
        "Compound-palliates-Disease",
        "Compound-resembles-Compound",
        "Compound-treats-Disease",
        "Compound-upregulates-Gene",
    },
    "Disease": {
        "Disease-associates-Gene",
        "Disease-downregulates-Gene",
        "Disease-localizes-Anatomy",
        "Disease-presents-Symptom",
        "Disease-resembles-Disease",
        "Disease-upregulates-Gene",
    },
    "Gene": {
        "Gene-covaries-Gene",
        "Gene-interacts-Gene",
        "Gene-participates-Biological Process",
        "Gene-participates-Cellular Component",
        "Gene-participates-Molecular Function",
        "Gene-participates-Pathway",
        "Gene-regulates-Gene",
    },
    "Pharmacologic Class": {
        "Pharmacologic Class-includes-Compound",
    },
}

REVERSE_MAP = {
    # Anatomy →
    "Anatomy-downregulates-Gene": ("Anatomy", "Gene"),
    "Anatomy-expresses-Gene": ("Anatomy", "Gene"),
    "Anatomy-upregulates-Gene": ("Anatomy", "Gene"),
    # Compound →
    "Compound-binds-Gene": ("Compound", "Gene"),
    "Compound-causes-Side Effect": ("Compound", "Side Effect"),
    "Compound-downregulates-Gene": ("Compound", "Gene"),
    "Compound-palliates-Disease": ("Compound", "Disease"),
    "Compound-resembles-Compound": ("Compound", "Compound"),
    "Compound-treats-Disease": ("Compound", "Disease"),
    "Compound-upregulates-Gene": ("Compound", "Gene"),
    # Disease →
    "Disease-associates-Gene": ("Disease", "Gene"),
    "Disease-downregulates-Gene": ("Disease", "Gene"),
    "Disease-localizes-Anatomy": ("Disease", "Anatomy"),
    "Disease-presents-Symptom": ("Disease", "Symptom"),
    "Disease-resembles-Disease": ("Disease", "Disease"),
    "Disease-upregulates-Gene": ("Disease", "Gene"),
    # Gene →
    "Gene-covaries-Gene": ("Gene", "Gene"),
    "Gene-interacts-Gene": ("Gene", "Gene"),
    "Gene-participates-Biological Process": ("Gene", "Biological Process"),
    "Gene-participates-Cellular Component": ("Gene", "Cellular Component"),
    "Gene-participates-Molecular Function": ("Gene", "Molecular Function"),
    "Gene-participates-Pathway": ("Gene", "Pathway"),
    "Gene-regulates-Gene": ("Gene", "Gene"),
    # Pharmacologic Class →
    "Pharmacologic Class-includes-Compound": (
        "Pharmacologic Class",
        "Compound",
    ),
}

# ---------------------- (NEW) feature-as-pseudo-node -------------------------
# This dataset currently exposes no pseudo feature nodes, but we define the
# structures for interface consistency.
FEATURE_NODE_TYPES = set()

# Allow keyword classification to match these pseudo node types (no-op here).
NODETYPE_KEYWORDS |= {t.lower() for t in FEATURE_NODE_TYPES}

FEATURE_EDGE_MAP = {
    # (no pseudo-feature nodes for biomedical dataset)
}

FEATURE_OF = {
    # (no pseudo-feature nodes for biomedical dataset)
}

ALIAS = {
    # (no pseudo-feature nodes for biomedical dataset)
}
