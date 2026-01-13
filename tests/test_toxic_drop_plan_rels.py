from tot.agent.GraphAgent import GraphAgent


def test_toxic_drop_plan_rels_filters_relation_display_and_evidence():
    ag = GraphAgent.__new__(GraphAgent)
    ag.detector = None
    ag.relation_filter = None
    ag.plan_linear = []
    ag.toxic_drop_plan_rels = True
    ag._toxic_drop_plan_rels = {"r2"}
    ag._pending_step_evidence = {"step_idx": 0, "shown_nodes": {}}

    out = ag._format_relation_display(
        "node1",
        [("r1", "r1(1)"), ("r2", "r2(0)"), ("r3", "r3(2)")],
    )

    assert "r1(1)" in out
    assert "r3(2)" in out
    assert "r2" not in out

    rels = ag._pending_step_evidence["shown_nodes"]["node1"]["rels"]
    assert rels == {"r1", "r3"}


def test_toxic_drop_plan_rels_redacts_set_registry_creator_rel():
    ag = GraphAgent.__new__(GraphAgent)
    ag.set_id_remap = False
    ag.toxic_drop_plan_rels = True
    ag._toxic_drop_plan_rels = {"r2"}

    meta = {"actual": {"kind": "hop", "rel": "r2", "reverse": False, "k": 1, "src_ids": ["S0"]}}
    out = ag._format_set_creator_for_display({}, meta)
    assert "rel=<hidden_rel>" in out

