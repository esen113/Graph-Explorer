import sys, json
from collections import defaultdict


PLACEHOLDER_WORDS = {"compound", "gene", "drug"}  # 可扩展

# 定义辅助函数将关系三元组转换为子图JSON表示
def relations_to_subgraph(relations_json):
    relations = relations_json.get("relations", [])
    node_map = {}  # 映射实体字符串到节点信息

    for triple in relations:
        if not triple or len(triple) < 3:
            continue
        subj, rel, obj = triple[0], triple[1], triple[2]

        # 处理主语和宾语两个实体
        for ent in [subj, obj]:
            if ent in node_map:
                continue  # 已经添加过节点则跳过
            ent_lower = ent.lower()
            if ent_lower == "items":
                node_map[ent] = {"id": "items", "name": "items", "type": "Product*"}
            elif ent_lower == "brand":
                node_map[ent] = {"id": "brand", "name": "brand", "type": "Brand"}
            elif ent_lower == "category":
                node_map[ent] = {"id": "category", "name": "category", "type": "Category"}
            elif ent_lower == "compound":
                # Compound 默认视为锚点，稍后根据主体统计可能改为变量
                node_map[ent] = {"id": "anchor", "name": ent, "type": "Product"}
            else:
                anchor_id = "anchor"
                if "anchor" in [node["id"] for node in node_map.values()]:
                    anchor_id = f"anchor_{len(node_map)+1}"  # 若已有anchor则生成唯一id
                node_map[ent] = {"id": anchor_id, "name": ent, "type": "Product"}

    # ------- 找 anchor / variable -------------------------------
    subj_cnt = defaultdict(int)
    for triple in relations:
        if not triple or len(triple) < 3:
            continue
        subj_cnt[triple[0]] += 1

    anchor = max(subj_cnt, key=subj_cnt.get) if subj_cnt else None
    variable = next((s for s, c in subj_cnt.items() if c == 1 and s != anchor), None)

    # ✱ 允许只有占位变量的场景（Compound/Gene/Drug 等）
    if not variable and anchor and anchor.lower() in PLACEHOLDER_WORDS:
        orig_anchor = anchor
        variable = f"{anchor.lower()}Var"
        if anchor in node_map:
            node_map[anchor]["id"] = variable
            node_map[anchor]["type"] = f"{anchor.title()}*"
        anchor = None

        def _guess_type(name: str) -> str:
            lower = name.lower()
            if "disease" in lower:
                return "Disease"
            if "sideeffect" in lower or "side_effect" in lower:
                return "Side_Effect"
            if "gene" in lower:
                return "Gene"
            if "drug" in lower:
                return "Drug"
            return "Entity"

        for ent, node in node_map.items():
            if ent != orig_anchor and not node["type"].endswith("*"):
                node["type"] = _guess_type(ent)

    # 按预期顺序组织节点列表（anchor, items, brand, category）
    node_order = {"anchor": 0, "items": 1, "brand": 2, "category": 3}
    nodes_list = sorted(node_map.values(), key=lambda node: node_order.get(node["id"], 99))

    # 构建边列表，使用节点id引用
    edges_list = []
    for triple in relations:
        if not triple or len(triple) < 3:
            continue
        subj, rel, obj = triple[0], triple[1], triple[2]
        # 如果关系中obj是一个列表（例如复杂关系），这里暂未处理
        if isinstance(obj, list):
            continue
        if subj in node_map and obj in node_map:
            edges_list.append([node_map[subj]["id"], node_map[obj]["id"], rel])

    return {"nodes": nodes_list, "edges": edges_list}

# 作为脚本执行：从文件或标准输入读取关系JSON并输出子图JSON
if __name__ == "__main__":
    # 获取输入数据
    if len(sys.argv) > 1:
        # 第一个参数为输入JSON文件路径
        with open(sys.argv[1], 'r', encoding='utf-8') as f:
            input_data = json.load(f)
    else:
        # 从标准输入读取
        input_text = sys.stdin.read()
        input_data = json.loads(input_text) if input_text else {}

    # 转换关系为子图
    subgraph = relations_to_subgraph(input_data)

    # 将结果子图JSON输出到标准输出或文件
    output_json = json.dumps(subgraph, ensure_ascii=False, indent=2)
    if len(sys.argv) > 2:
        # 第二个参数为输出文件路径
        with open(sys.argv[2], 'w', encoding='utf-8') as out:
            out.write(output_json)
    else:
        print(output_json)
