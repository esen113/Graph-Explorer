"""Graph configuration for the goodreads dataset."""
RELATION_FEWSHOTS = """
Example 2 >>
Query: Are there any books by the same author and from the same publisher as the book The Fires of Merlin (The Lost Years of Merlin, #3)?
Tokens:
- books
- author
- publisher
- The Fires of Merlin (The Lost Years of Merlin, #3)
assistant: {"relations": [
  ["The Fires of Merlin (The Lost Years of Merlin, #3)","has_author","auther"],
  ["books","has_author",auther],
  ["The Fires of Merlin (The Lost Years of Merlin, #3)","has_publisher","publisher"],
  ["books","has_publisher","publisher"]
]}

""".strip()

# 关键词抽取 few-shots（可选）
KEYWORD_FEWSHOTS = 'Q: "Are there any books by the same author and from the same publisher as the book The Fires of Merlin (The Lost Years of Merlin, #3)?"
A: ["books", "author", "publisher", "The Fires of Merlin (The Lost Years of Merlin, #3)"]
'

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

# ---------------------- (NEW) feature-as-pseudo-node -------------------------
# Expose pseudo node types to upstream components; runtime planner rewrites them
# into NodeFeature accesses.
FEATURE_NODE_TYPES = {
    "Country_Code",
    "Language_Code",
    "Is_Ebook",
    "Description",
    "Format",
    "Num_Pages",
    "Publication_Year",
    "Url",
    "Popular_Shelves",
    "Genres",
}

# Allow keyword classification to match these pseudo node types
NODETYPE_KEYWORDS |= {t.lower() for t in FEATURE_NODE_TYPES}

# Declare virtual edges from real types to pseudo types and annotate the
# underlying attribute name. The planner uses this to rewrite hops into
# NodeFeature operations. There is no need to include these edges in
# TYPE_CONSTRAINTS or REVERSE_MAP; they are only recognized during planning.
FEATURE_EDGE_MAP = {
    ("Book", "Country_Code"): {"rel": "Book-has_country_code-Country_Code", "attr": "country_code"},
    ("Book", "Language_Code"): {"rel": "Book-has_language_code-Language_Code", "attr": "language_code"},
    ("Book", "Is_Ebook"): {"rel": "Book-has_is_ebook-Is_Ebook", "attr": "is_ebook"},
    ("Book", "Description"): {"rel": "Book-has_description-Description", "attr": "description"},
    ("Book", "Format"): {"rel": "Book-has_format-Format", "attr": "format"},
    ("Book", "Num_Pages"): {"rel": "Book-has_num_pages-Num_Pages", "attr": "num_pages"},
    ("Book", "Publication_Year"): {"rel": "Book-has_publication_year-Publication_Year", "attr": "publication_year"},
    ("Book", "Url"): {"rel": "Book-has_url-Url", "attr": "url"},
    ("Book", "Popular_Shelves"): {"rel": "Book-has_popular_shelves-Popular_Shelves", "attr": "popular_shelves"},
    ("Book", "Genres"): {"rel": "Book-has_genres-Genres", "attr": "genres"},
    ("Series", "Description"): {"rel": "Series-has_description-Description", "attr": "description"},
}

# (Optional) reverse lookup: which real type a pseudo type belongs to and the
# attribute key. Useful for debugging or prompting.
FEATURE_OF = {
    "Country_Code": {"base": "Book", "attr": "country_code"},
    "Language_Code": {"base": "Book", "attr": "language_code"},
    "Is_Ebook": {"base": "Book", "attr": "is_ebook"},
    "Description": {"base": "Book", "attr": "description"},
    "Format": {"base": "Book", "attr": "format"},
    "Num_Pages": {"base": "Book", "attr": "num_pages"},
    "Publication_Year": {"base": "Book", "attr": "publication_year"},
    "Url": {"base": "Book", "attr": "url"},
    "Popular_Shelves": {"base": "Book", "attr": "popular_shelves"},
    "Genres": {"base": "Book", "attr": "genres"},
}

# (Optional) simple aliases. If keyword extraction already normalizes, this can
# be empty.
ALIAS = {
    "country code": "country_code",
    "country codes": "country_code",
    "language code": "language_code",
    "language codes": "language_code",
    "ebook": "is_ebook",
    "ebooks": "is_ebook",
    "descriptions": "description",
    "formats": "format",
    "pages": "num_pages",
    "publication year": "publication_year",
    "popular shelves": "popular_shelves",
    "popular shelf": "popular_shelves",
    "genre": "genres",
    "genres": "genres",
    "link": "url",
    "titles": "title",
}

