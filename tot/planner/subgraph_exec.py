import sys, json, re

def execute_plan_from_subgraph(subgraph):
    # 从子图中找到anchor节点的信息
    anchor_node = next((node for node in subgraph.get("nodes", []) if node.get("id") == "anchor"), None)
    if not anchor_node:
        # 没有anchor则进入多疾病交集分支
        return run_multi_disease(subgraph)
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


def run_multi_disease(subgraph):
    """处理 Compound→DiseaseA / Compound→DiseaseB 子图，返回交集化合物"""
    nodes = subgraph.get("nodes", [])
    var_node = next((n for n in nodes if n.get("type", "").startswith("Compound*")), None)
    disease_nodes = [n for n in nodes if n.get("type") == "Disease"]

    # 构建模拟查询计划
    plan = {
        "anchor": None,
        "steps": [
            {"type_chain": ["Compound", "Disease"]}
        ],
        "postprocess": {
            "operation": "INTERSECT",
            "sets": [d.get("name") for d in disease_nodes]
        }
    }

    # 简单模拟：每个疾病返回一个包含公共化合物的集合
    result_sets = []
    for dis in disease_nodes:
        name = dis.get("name", "").lower()
        compounds = {"cmpd:common_dummy", f"cmpd:{name}"}
        result_sets.append(compounds)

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
