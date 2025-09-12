"""Graph configuration for the biomedical dataset."""

# 关系抽取 few-shots（可按需改/增删）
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
Query: what is the symptoms of disease Vomiting?
Tokens:
- symptoms
- Vomiting
assistant: {"relations": [["symptoms","of","Vomiting"]]}

Example 4 >>
Query: Can you count how many compounds are there like Xylotrate?
Tokens:
- Compound
- Xylotrate
assistant: {"relations": [["Compound","like","Xylotrate"]]}
""".strip()


KEYWORD_FEWSHOTS = 'Example 1 >>Query: "What is the disease related to TCTE1 and located in the strand of hair?"\nA: ["disease", "gene TCTE1", "hair shaft"],Example 2 >>Query: "what is the symptoms of disease Vomiting?"\nA: ["symptoms", "Vomiting"],Example 3 >>Query: "Can you tell me about a compound that can tackle both peripheral nerve tumor and brain neoplasm?"\nA: ["compound", "peripheral nerve tumor", "brain neoplasm"],Example 4 >>Query: "Can you tell me what the symptoms of ureteral carcinoma are?"\nA: ["symptoms", "ureteral carcinoma"],Example 5 >>Query: "What are the biological processes of gene REZY1C?"\nA: ["biological processes", "REZY1C"]'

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

# Configure automatic reverse edge detection
AUTO_REVERSE_SOURCE = "reverse_map"   # 让 GraphAgent 用 REVERSE_MAP 的键全量作为候选
AUTO_REVERSE_ENABLED = True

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
