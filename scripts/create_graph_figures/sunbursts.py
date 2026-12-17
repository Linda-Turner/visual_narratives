from collections import defaultdict
import os

import networkx as nx
import pandas as pd
import plotly.express as px


def create_df_for_sunburst(
    graph: nx.Graph, ego: str, min_weight: int = 2
) -> pd.DataFrame:
    """
    Build a DataFrame of (root, label, node, weight) rows for a sunburst chart
    centered on `ego` from a NetworkX MultiDiGraph.
    """
    if ego not in graph:
        raise ValueError(f"Node '{ego}' not found in graph.")

    label2weight: dict[str, dict[str, float]] = defaultdict(dict)
    for neighbor in graph.neighbors(ego):
        edge_bundle = graph[ego][neighbor]
        # Support both MultiDiGraph ({key: data}) and DiGraph (data)
        if isinstance(graph, (nx.MultiGraph, nx.MultiDiGraph)):
            items = edge_bundle.values()
        else:
            items = [edge_bundle]

        for data in items:
            label = data.get("label")
            weight = data.get("weight", 1)
            if not label:
                continue
            label2weight[label][neighbor] = label2weight[label].get(neighbor, 0) + weight

    label2total = {label: sum(w.values()) for label, w in label2weight.items()}
    sorted_labels = sorted(label2total.items(), key=lambda x: x[1], reverse=True)

    rows = []
    for label, total_weight in sorted_labels:
        if total_weight < min_weight:
            break
        sorted_neighbors = sorted(
            label2weight[label].items(), key=lambda x: x[1], reverse=True
        )
        for neighbor, weight in sorted_neighbors:
            if weight < min_weight:
                break
            rows.append([ego, label, neighbor, weight])

    return pd.DataFrame(rows, columns=["root", "label", "node", "weight"])


def write_dfs_for_sunbursts(
    name2graph: dict[str, nx.Graph],
    ego: str,
    output_dir: str,
    min_weight_m: int = 2,
    min_weight_c: int = 1,
) -> dict[str, str]:
    """
    Export sunburst edge DataFrames as CSV files for each graph in `name2graph`.
    """
    os.makedirs(output_dir, exist_ok=True)
    written: dict[str, str] = {}
    for graph_name, graph in name2graph.items():
        if ego not in graph:
            print(f"Skipping sunburst DF for '{ego}' in {graph_name}: node not in graph")
            continue
        min_weight = min_weight_c if graph_name.endswith("_c") else min_weight_m
        df = create_df_for_sunburst(graph, ego, min_weight=min_weight)
        out_path = os.path.join(output_dir, f"{graph_name}_ego_{ego}_edges.csv")
        df.to_csv(out_path, index=False)
        written[graph_name] = out_path
    return written


def plot_sunburst_from_df(
    df: pd.DataFrame,
    output_path: str | None = None,
    width: int = 900,
    height: int = 900,
    insidetextorientation: str = "auto",
    show: bool = False,
):
    """
    Create a Plotly sunburst chart from a DataFrame with columns
    ['root', 'label', 'node', 'weight'] and optionally save to HTML.
    """
    clean_df = df.dropna(subset=["label"]).copy()
    if clean_df.empty:
        print("Sunburst DataFrame is empty after cleaning; skipping plot.")
        return None

    clean_df.loc[clean_df["label"] == "are", "label"] = "is"

    fig = px.sunburst(
        clean_df,
        path=["root", "label", "node"],
        values="weight",
    )
    fig.update_traces(
        textinfo="label",
        insidetextorientation=insidetextorientation,
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        width=width,
        height=height,
    )

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        fig.write_html(output_path)
        print(f"Sunburst saved to: {output_path}")

    if show:
        fig.show()

    return fig


def generate_sunbursts(
    name2graph: dict[str, nx.Graph],
    egos: list[str],
    output_dir: str,
    save_html: bool = True,
    show: bool = False,
) -> dict[str, dict[str, str]]:
    """
    Generate sunburst CSVs (in `output_dir/sunburst_dfs`) and Plotly HTML charts
    (in `output_dir/sunbursts`) for a list of ego nodes.
    """
    dfs_dir = os.path.join(output_dir, "sunburst_dfs")
    html_dir = os.path.join(output_dir, "sunbursts")
    os.makedirs(dfs_dir, exist_ok=True)
    if save_html:
        os.makedirs(html_dir, exist_ok=True)

    all_outputs: dict[str, dict[str, str]] = {}
    for ego in egos:
        csv_paths = write_dfs_for_sunbursts(name2graph, ego, output_dir=dfs_dir)
        all_outputs[ego] = csv_paths
        if save_html:
            for graph_name, csv_path in csv_paths.items():
                df = pd.read_csv(csv_path)
                html_path = os.path.join(html_dir, f"{graph_name}_ego_{ego}_sunburst.html")
                plot_sunburst_from_df(df, output_path=html_path, show=show)
    return all_outputs
