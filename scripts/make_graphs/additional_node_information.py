import json, os, csv
import networkx as nx

from .utils import sentence_ids, is_verb_edge

COLUMNS = [
    "Node ID",
    "First node with additional information",
    "Verb label",
    "Other node",
    "Second node with additional information",
    "Sentence ID",
]

def save_additional_info(additional_info_graphs, graphs_output_dir):
    for name, graph in additional_info_graphs.items():
        json_graph = nx.node_link_data(graph, edges="edges")
        rows = build_rows(json_graph)
        output_path = os.path.join(graphs_output_dir,f"additional_info_graph_{name}.csv")

        with open(output_path, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

        print(f"Additional information on the nodes in the graph(s) saved in {output_path} with {len(rows):,} rows.")


def context_for_node(node, sentence_id, in_edges):
    """Expand a node with all same-sentence IN edges directly touching it.

    Edge direction is retained:
      source --label--> node  =>  source --label--> node
      node --label--> target  =>  node --label--> target

    If there is no matching IN edge, return the node name unchanged.
    """
    phrases = []
    for edge in in_edges:
        if sentence_id not in sentence_ids(edge):
            continue

        source = edge.get("source", "")
        target = edge.get("target", "")
        label = edge.get("label", "")

        if target == node:
            phrase = f"{source} —{label}→ {node}"
        elif source == node:
            phrase = f"{node} —{label}→ {target}"
        else:
            continue

        if phrase not in phrases:
            phrases.append(phrase)

    return " ; ".join(phrases) if phrases else ""


def build_rows(graph):
    edges = graph.get("edges", [])
    in_edges = [edge for edge in edges if edge.get("pos") == "IN"]
    rows = []

    for edge in edges:
        if not is_verb_edge(edge):
            continue

        first_node = edge.get("source", "")
        second_node = edge.get("target", "")
        ids = sentence_ids(edge)

        # An edge with no sentence ID still gets a row, with no added context.
        if not ids:
            ids = [""]

        for sid in ids:
            rows.append({
                "Node ID": first_node,
                "First node with additional information": (
                    context_for_node(first_node, sid, in_edges) if sid else str(first_node)
                ),
                "Sentence ID": sid,
                "Verb label": edge.get("label", ""),
                "Other node": second_node,
                "Second node with additional information": (
                    context_for_node(second_node, sid, in_edges) if sid else str(second_node)
                ),
            })
    rows.sort(key=lambda row: (str(row["Node ID"]), str(row["Verb label"])))
    return rows