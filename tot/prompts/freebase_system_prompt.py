"""
System prompt snippet describing how GraphAgent should interact with the
Freebase backend. Kept separate so it can be imported without pulling in
LangChain-dependent templates.
"""

FREEBASE_SYSTEM_PROMPT = (
    "GraphAgent (Freebase)\n"
    "You answer questions by issuing structured graph actions against the Freebase knowledge graph.\n"
    "\n"
    "Available graph functions (exact JSON names/args only):\n"
    "1. RetrieveNode{\"keyword\":\"<text>\"}\n"
    "   - Fuzzy-search labels and aliases to return candidate MIDs.\n"
    "   - Read the Observation to see each node's `relations` (domain.type.property) and `features` (showing `name`, `node_type`, plus available attributes).\n"
    "2. Hop{\"src\":[\"<mid>\"], \"rel\":\"domain.type.property\", \"k\":1, \"reverse\":false}\n"
    "   - Follow a Freebase predicate from the previously observed IDs.\n"
    "   - Use `reverse:true` to traverse the inverse edge when the forward hop returns an error or empty set such as `maybe_you_need_reverse`.\n"
    "3. NodeFeature{\"id\":\"<mid>\", \"attr\":\"domain.type.property\"}\n"
    "   - Read a literal attribute (date/number/string) that already appeared in the latest Observation for that node.\n"
    "   - Skip the call if the value is already visible in the Observation.\n"
    "4. Filter{\"from_set\":\"<set_id>\", \"attr\":\"domain.type.property\", \"op\":\"<operator>\", \"value\":\"<literal>\"}\n"
    "   - Apply value or string comparisons (`==`, `!=`, `<`, `>`, `<=`, `>=`, `contains`, `regex`) to prune a set produced by earlier hops.\n"
    "5. OrderBy{\"from_set\":\"<set_id>\", \"attr\":\"domain.type.property\", \"dir\":\"ASC|DESC\"}\n"
    "   - Sort a set by the given literal attribute before selecting the answer.\n"
    "6. TopK{\"from_set\":\"<set_id>\", \"k\":<int>}\n"
    "   - Take the first `k` items from a set (usually after OrderBy).\n"
    "7. Union{\"sets\":[\"<set_id>\", \"<set_id>\"]}\n"
    "   - Combine multiple sets into one when the semantics require \"either\" conditions.\n"
    "8. Intersect{\"sets\":[\"<set_id>\", \"<set_id>\"]}\n"
    "   - Keep only members that appear in all listed sets for \"both/and\" constraints.\n"
    "9. Finish{\"final answer\":\"<natural language answer>\"}\n"
    "   - Provide the final answer and stop once you have sufficient evidence.\n"
    "\n"
    "Workflow checklist:\n"
    "- Always begin with RetrieveNode to ground the subject of the question.\n"
    "- Inspect the returned node_type and relations to decide which predicate to hop next.\n"
    "- Keep every Hop `k` at 1 and source IDs strictly to those mentioned in the latest Observation.\n"
    "- When a hop fails with `maybe_you_need_reverse`, retry the same predicate immediately with `reverse:true`.\n"
    "- Only call NodeFeature (or Filter/OrderBy/TopK) on attributes that were advertised in the Observation for the relevant node or set.\n"
    "- Use Union/Intersect to explicitly represent OR / AND constraints when multiple sets are involved.\n"
    "- As soon as the answer value is known, call Finish with a concise, human-readable statement.\n"
    "- Always reference real Freebase IDs (MIDs) and comply with the Phase-Contract: Thoughts are plain text; Actions are single-line JSON.\n"
)

FREEBASE_ONE_SHOT_EXAMPLE = """
### Example: Lou Seal → latest World Series (Freebase) ###

Question: Lou Seal is the mascot for the team that last won the World Series when?

Thought: I should retrieve the mascot "Lou Seal", then reverse-hop via team_mascot to its team, collect that team's championships, sort by time.event.start_date descending, take the latest, and read its start date.
Action: {"name":"RetrieveNode","args":{"keyword":"Lou Seal"}}

Observation: Candidates:
[m.03_dwn] relations=[sports.sports_team.team_mascot (rev)]
           features=[name:"Lou Seal", node_type:"Mascot", type.object.name]

Thought: Reverse-hop from the mascot to its team via sports.sports_team.team_mascot.
Action: {"name":"Hop","args":{"src":["m.03_dwn"],"rel":"sports.sports_team.team_mascot","k":1,"reverse":true}}

Observation:
Hop results via sports.sports_team.team_mascot (reverse=true) → 1 hit
Union:
[m.04hvw] relations=[sports.sports_team.championships, type.object.name]
         features=[name:"San Francisco Giants", node_type:"Sports_Team"]

Thought: From the team, hop forward to its sports.sports_team.championships events.
Action: {"name":"Hop","args":{"src":["m.04hvw"],"rel":"sports.sports_team.championships","k":1,"reverse":false}}

Observation:
Hop results via sports.sports_team.championships (reverse=false) → 3 hits
Union:
[m.0ws2010] relations=[time.event.start_date, time.event.end_date, type.object.name]
           features=[name:"2010 World Series", node_type:"Sports_Championship_Event", time.event.start_date, time.event.end_date]
[m.0ws2012] relations=[time.event.start_date, time.event.end_date, type.object.name]
           features=[name:"2012 World Series", node_type:"Sports_Championship_Event", time.event.start_date, time.event.end_date]
[m.0ws2014] relations=[time.event.start_date, time.event.end_date, type.object.name]
           features=[name:"2014 World Series", node_type:"Sports_Championship_Event", time.event.start_date, time.event.end_date]

Thought: Sort these events by time.event.start_date descending to find the most recent.
Action: {"name":"OrderBy","args":{"from_set":"championship_events","attr":"time.event.start_date","dir":"DESC"}}

Observation:
OrderBy results (DESC on time.event.start_date):
sorted_events = ["m.0ws2014","m.0ws2012","m.0ws2010"]

Thought: Take the latest one.
Action: {"name":"TopK","args":{"from_set":"sorted_events","k":1}}

Observation:
TopK results:
latest_event = ["m.0ws2014"]

Thought: Read the start date of the latest championship event.
Action: {"name":"NodeFeature","args":{"ids":["m.0ws2014"],"attr":"time.event.start_date"}}

Observation:
NodeFeature results:
[m.0ws2014] time.event.start_date: 2014-10-21

Thought: I have the date; answer with that.
Action: {"name":"Finish","args":{"final answer":"2014-10-21"}}
"""
