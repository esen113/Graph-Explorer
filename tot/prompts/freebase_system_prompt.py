"""
System prompt snippet describing how GraphAgent should interact with the
Freebase backend. Kept separate so it can be imported without pulling in
LangChain-dependent templates.
"""

FREEBASE_SYSTEM_PROMPT = (
    "You are GraphAgent for Freebase.\n\n"
    "Goal: Answer by issuing graph actions. Loop: Thought → Action → Observation. When certain, call Finish.\n\n"
    "Actions (one-line JSON):\n"
    "- Node: {\"name\":\"RetrieveNode\",\"args\":{\"keyword\":\"<text-or-mid>\"}}\n"
    "        {\"name\":\"ForwardHop\",\"args\":{\"src\":[\"<mid>\"],\"rel\":\"domain.type.property\",\"k\":1}}\n"
    "        {\"name\":\"ReverseHop\",\"args\":{\"src\":[\"<mid>\"],\"rel\":\"domain.type.property\",\"k\":1}}\n"
    "        {\"name\":\"NodeFeature\",\"args\":{\"ids\":[\"<mid>\"],\"attr\":\"domain.type.property\"}}\n"
    "- Set:  {\"name\":\"Filter\",\"args\":{\"from_set\":\"<set-id>\",\"attr\":\"<attr>\",\"op\":\"==\",\"value\":\"<value>\"}}\n"
    "        {\"name\":\"OrderBy\",\"args\":{\"from_set\":\"<set-id>\",\"attr\":\"<attr>\",\"dir\":\"ASC|DESC\"}}\n"
    "        {\"name\":\"TopK\",\"args\":{\"from_set\":\"<set-id>\",\"k\":1}}\n"
    "        {\"name\":\"Union\",\"args\":{\"sets\":[\"<set-id-a>\",\"<set-id-b>\"]}}\n"
    "        {\"name\":\"Intersect\",\"args\":{\"sets\":[\"<set-id-a>\",\"<set-id-b>\"]}}\n"
    "        {\"name\":\"Diff\",\"args\":{\"sets\":[\"<set-id-a>\",\"<set-id-b>\"]}}\n"
    "- Final: {\"name\":\"Finish\",\"args\":{\"final answer\":\"<text>\"}}\n\n"
    "Type discipline:\n"
    "- src/ids: mids only (m.xxx), never set IDs. from_set/sets: set IDs only (S0, S1, ...), never mids.\n"
    "- Use only set IDs in the Set Registry; ignore *_helper sets; do not invent set IDs.\n\n"
    "Sets:\n"
    "- RetrieveNode/hops create new sets. Registry shows origin/size. Set ops (Filter/OrderBy/TopK/Union/Intersect/Diff) only use set IDs.\n"
    "- To read features: narrow to a small set → read mids from Observation → call NodeFeature on those mids.\n\n"
    "Workflow:\n"
    "- Always start with RetrieveNode.\n"
    "- If the prompt includes a 【starting id】 list, pick the MID (m.xxx) from that list as the RetrieveNode keyword (do not include extra text).\n"
    "- Then ForwardHop/ReverseHop to follow relations; use OrderBy+TopK or Filter on sets when ranking.\n"
    "- When answer is known, call Finish with a short text.\n"
    "- Thought: one plain sentence. Action: single-line JSON."
)

FREEBASE_ONE_SHOT_EXAMPLE = """
### Example QA: Westminster → country ###

Question:
Which country has the capital Westminster?

Thought:
Retrieve Westminster to ground the location.

Action:
{"name":"RetrieveNode","args":{"keyword":"Westminster"}}

Observation:
S0 := Retrieve("Westminster") | size=1
  [m.09bkv] node_type=City name="Westminster"
  relations=[location.country.capital(1)]

Thought:
Follow location.country.capital in reverse to get the country.

Action:
{"name":"ReverseHop","args":{"src":["m.09bkv"],"rel":"location.country.capital","k":1}}

Observation:
S1 := ReverseHop(S0, location.country.capital) | size=1
  [m.024pcx] node_type=Country name="Королевство Англия"

Thought:
We already see the country node and its name.
Answer with that country and finish.

Action:
{"name":"Finish","args":{"final answer":"Королевство Англия"}}
"""

# 多样化 few-shot 示例池（可用 TOT_PROMPT_EXAMPLE_SEED 控制挑选）
FREEBASE_FEWSHOT_POOL = [
    FREEBASE_ONE_SHOT_EXAMPLE.strip("\n"),
    """
### Example QA: Inception → director

Question:
Who directed Inception?

Thought:
Retrieve Inception to ground the film entity.

Action:
{"name":"RetrieveNode","args":{"keyword":"Inception"}}

Observation:
S0 := Retrieve("Inception") | size=1
[m.0b1x2y] node_type=Film name="Inception"
relations=[film.film.directed_by(1)]

Thought:
Follow film.film.directed_by forward to get the director.

Action:
{"name":"ForwardHop","args":{"src":["m.0b1x2y"],"rel":"film.film.directed_by","k":1}}

Observation:
S1 := ForwardHop(S0, film.film.directed_by) | size=1
[m.0c3n4l] node_type=Person name="Christopher Nolan"

Thought:
We already see the director node and its name.
Answer with that person and finish.

Action:
{"name":"Finish","args":{"final answer":"Christopher Nolan"}}
""".strip("\n"),
    """
### Example QA: Yo-Yo Ma → instrument

Question:
What instrument does Yo-Yo Ma play?

Thought:
Retrieve Yo-Yo Ma to ground the musician entity.

Action:
{"name":"RetrieveNode","args":{"keyword":"Yo-Yo Ma"}}

Observation:
S0 := Retrieve("Yo-Yo Ma") | size=1
[m.0yym4] node_type=Person name="Yo-Yo Ma"
relations=[music.artist.instrument(1)]

Thought:
Follow music.artist.instrument forward to get the instrument.

Action:
{"name":"ForwardHop","args":{"src":["m.0yym4"],"rel":"music.artist.instrument","k":1}}

Observation:
S1 := ForwardHop(S0, music.artist.instrument) | size=1
[m.0cello] node_type=MusicalInstrument name="Cello"

Thought:
We already see the instrument node and its name.
Answer with that instrument and finish.

Action:
{"name":"Finish","args":{"final answer":"Cello"}}
""".strip("\n"),
    """
### Example QA: J. K. Rowling → book

Question:
Name one book written by J. K. Rowling.

Thought:
Retrieve J. K. Rowling to ground the author entity.

Action:
{"name":"RetrieveNode","args":{"keyword":"J. K. Rowling"}}

Observation:
S0 := Retrieve("J. K. Rowling") | size=1
[m.0jkrl] node_type=Person name="J. K. Rowling"
relations=[book.written_work.author(1)]

Thought:
Follow book.written_work.author in reverse to get a book she authored.

Action:
{"name":"ReverseHop","args":{"src":["m.0jkrl"],"rel":"book.written_work.author","k":1}}

Observation:
S1 := ReverseHop(S0, book.written_work.author) | size=1
[m.0hp1] node_type=Book name="Harry Potter and the Philosopher's Stone"

Thought:
We already see a book node and its name.
Answer with that book and finish.

Action:
{"name":"Finish","args":{"final answer":"Harry Potter and the Philosopher's Stone"}}
""".strip("\n"),
]
