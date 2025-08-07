import sys, json, re

def execute_plan_from_subgraph(subgraph):
    # 从子图中找到anchor节点的信息
    anchor_node = next((node for node in subgraph.get("nodes", []) if node.get("id") == "anchor"), None)
    if not anchor_node:
        # 没有anchor则进入多约束交集分支
        return run_multi_constraints(subgraph)
    anchor_name = anchor_node.get("name", "")
    anchor_type = anchor_node.get("type", "Product")

    # 推断anchor的实际ID（此处简单取品牌名和数字部分构造，实际应从知识图谱获取）
    brand_word = anchor_name.split()[0] if anchor_name else ""
    num_match = re.search(r"\d+", anchor_name)
    number_part = num_match.group(0) if num_match else ""
    anchor_id = f"prod:{brand_word.lower()}_{number_part}" if brand_word and number_part else f"prod:{brand_word.lower()}"

    # 确定anchor的品牌和类别（模拟，从子图edges或名称推断）
    brand_name = brand_word  # 简单假设名称首词为品牌名
    brand_id = f"brand:{brand_name.lower()}" if brand_name else None
    # ⚠ 实际应根据anchor在图中的关系找到正确的类别ID，这里使用占位符模拟
    category_id = "category:unknown"

    # 构建查询计划JSON
    plan = {
        "anchor": anchor_id,
        "steps": [
            {
                "type_chain": [anchor_type, "Brand"],
                "bind_from": "anchor",
                "bind_to": "brands"
            },
            {
                "type_chain": [anchor_type, "Category"],
                # 如果未指定bind_from，默认从anchor开始
                "bind_to": "cates"
            }
        ],
        "postprocess": {
            "operation": "INTERSECT",
            "sets": ["brands", "cates"],
            "exclude": ["anchor"]
        }
    }

    # 模拟执行查询计划：获取同品牌和同类别的产品集合并求交集
    result_items = []
    if brand_id and category_id:
        # 模拟品牌下的产品列表和类别下的产品列表（包含anchor及一个示例产品）
        brand_products = [anchor_id]
        category_products = [anchor_id]
        # 添加一个虚拟产品以体现交集结果
        dummy_product_id = f"prod:{brand_name.lower()}_dummy"
        brand_products.append(dummy_product_id)     # 同品牌的另一个产品
        category_products.append(dummy_product_id)  # 同类别的同一产品，使其在交集中出现
        # 还可以加入其他不同品牌或类别的产品来模拟噪音
        category_products.append("prod:otherbrand_xyz")

        # 求交集并排除anchor本身
        result_set = set(brand_products) & set(category_products)
        result_set.discard(anchor_id)
        result_items = sorted(result_set)

    return plan, result_items


def run_multi_constraints(subgraph):
    """处理 var→obj1 / var→obj2 子图，返回满足所有约束的变量集合"""
    nodes = subgraph.get("nodes", [])
    edges = subgraph.get("edges", [])

    var_node = next((n for n in nodes if n.get("type", "").endswith("*")), None)
    if not var_node:
        return {}, []
    var_type = var_node["type"].rstrip("*")

    neighbor_ids = {v for u, v, _ in edges if u == var_node["id"]}
    obj_nodes = [n for n in nodes if n["id"] in neighbor_ids]
    obj_type = obj_nodes[0]["type"] if obj_nodes else "Entity"

    plan = {
        "anchor": None,
        "steps": [{"type_chain": [var_type, obj_type]}],
        "postprocess": {
            "operation": "INTERSECT",
            "sets": [o.get("name") for o in obj_nodes],
        },
    }

    base_map = {"Compound": "cmpd", "Gene": "gene", "Drug": "drug"}
    base = base_map.get(var_type, var_type.lower())
    result_sets = []
    for obj in obj_nodes:
        name = obj.get("name", "").lower()
        hits = {f"{base}:common_dummy", f"{base}:{name}"}
        result_sets.append(hits)

    final = set.intersection(*result_sets) if result_sets else set()
    return plan, sorted(final)

# 主执行逻辑：读取子图JSON输入，执行计划并输出结果
if __name__ == "__main__":
    # 从文件或stdin读取子图JSON
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'r', encoding='utf-8') as f:
            subgraph_input = json.load(f)
    else:
        input_text = sys.stdin.read()
        subgraph_input = json.loads(input_text) if input_text else {}

    if not subgraph_input:
        sys.exit("No subgraph input provided.")

    # 执行查询计划
    plan_json, result_items = execute_plan_from_subgraph(subgraph_input)

    # 打印计划JSON和结果items列表
    print(json.dumps(plan_json, ensure_ascii=False, indent=2))
    print(json.dumps({"items": result_items}, ensure_ascii=False, indent=2))
