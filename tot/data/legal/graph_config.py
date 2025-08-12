"""Graph configuration for the legal dataset."""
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

# ---------------------- (NEW) feature-as-pseudo-node -------------------------
# Expose pseudo node types to upstream components; runtime planner rewrites them
# into NodeFeature accesses.
FEATURE_NODE_TYPES = {
    "Judges",
    "Case_Name",
    "Attorneys",
    "Start_Date",
    "End_Date",
    "Citation_String",
}

# Allow keyword classification to match these pseudo node types
NODETYPE_KEYWORDS |= {t.lower() for t in FEATURE_NODE_TYPES}

# Declare virtual edges from real types to pseudo types and annotate the
# underlying attribute name. The planner uses this to rewrite hops into
# NodeFeature operations. There is no need to include these edges in
# TYPE_CONSTRAINTS or REVERSE_MAP; they are only recognized during planning.
FEATURE_EDGE_MAP = {
    ("Opinion_cluster", "Judges"): {"rel": "Opinion_cluster-has_judges-Judges", "attr": "judges"},
    ("Opinion_cluster", "Case_Name"): {"rel": "Opinion_cluster-has_case_name-Case_Name", "attr": "case_name"},
    ("Opinion_cluster", "Attorneys"): {"rel": "Opinion_cluster-has_attorneys-Attorneys", "attr": "attorneys"},
    ("Court", "Start_Date"): {"rel": "Court-has_start_date-Start_Date", "attr": "start_date"},
    ("Court", "End_Date"): {"rel": "Court-has_end_date-End_Date", "attr": "end_date"},
    ("Court", "Citation_String"): {"rel": "Court-has_citation_string-Citation_String", "attr": "citation_string"},
}

# (Optional) reverse lookup: which real type a pseudo type belongs to and the
# attribute key. Useful for debugging or prompting.
FEATURE_OF = {
    "Judges": {"base": "Opinion_cluster", "attr": "judges"},
    "Case_Name": {"base": "Opinion_cluster", "attr": "case_name"},
    "Attorneys": {"base": "Opinion_cluster", "attr": "attorneys"},
    "Start_Date": {"base": "Court", "attr": "start_date"},
    "End_Date": {"base": "Court", "attr": "end_date"},
    "Citation_String": {"base": "Court", "attr": "citation_string"},
}

# (Optional) simple aliases. If keyword extraction already normalizes, this can
# be empty.
ALIAS = {
    "judge": "judges",
    "attorney": "attorneys",
    "case name": "case_name",
    "start date": "start_date",
    "end date": "end_date",
    "citation string": "citation_string",
    "citation": "citation_string",
}

