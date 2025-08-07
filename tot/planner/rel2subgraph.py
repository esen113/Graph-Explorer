import sys, json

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
            # 根据实体内容判定节点类型和id
            if ent.lower() == "items":
                node_map[ent] = {"id": "items", "name": "items", "type": "Product*"}
            elif ent.lower() == "brand":
                node_map[ent] = {"id": "brand", "name": "brand", "type": "Brand"}
            elif ent.lower() == "category":
                node_map[ent] = {"id": "category", "name": "category", "type": "Category"}
            else:
                # 将其他实体视为查询中的锚定实体(如具体商品)
                # 第一个出现的非预定义实体作为anchor。如果已有anchor，则可命名为anchor_2等（当前场景通常只有一个）。
                anchor_id = "anchor"
                if "anchor" in [node["id"] for node in node_map.values()]:
                    anchor_id = f"anchor_{len(node_map)+1}"  # 若已有anchor则生成唯一id
                node_map[ent] = {"id": anchor_id, "name": ent, "type": "Product"}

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
