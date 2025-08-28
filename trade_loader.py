"""
Trade network utilities with minimal public API.

Public functions:
- graph_from_network(yaml_path) -> nx.MultiDiGraph
    Load a complete network graph from a node-link YAML file.
- export_to_network(goods_xml_path, distances_csv_path, out_yaml_path, assume_undirected=True) -> None
    Parse a diagrams.net goods XML and a distances matrix CSV and write a
    combined node-link YAML representing the full network.

Implementation notes (internal):
- Nodes use canonical ASCII labels as IDs (e.g., "Malmo", "Lubeck").
- Node attributes may include label/raw_label and optional node_type/bipartite.
- Edge attributes may include relation (e.g., "produces", "transforms_to", "distance").
"""

from __future__ import annotations

import csv
import html
import re
import unicodedata
import xml.etree.ElementTree as ET
from typing import Any, Dict, Optional, Tuple

import networkx as nx
import yaml
from networkx.readwrite import json_graph

# Optional type hints used for bipartite convenience
TYPE_CITY = "city"
TYPE_GOOD = "good"
TYPE_UNKNOWN = "unknown"


def _strip_html(value: str) -> str:
    """Remove HTML tags and unescape entities from a diagrams.net cell value."""
    if not value:
        return ""
    # diagrams.net may store rich text like <div>Label</div>
    no_tags = re.sub(r"<[^>]+>", " ", value)
    unescaped = html.unescape(no_tags)
    # Normalize whitespace
    return re.sub(r"\s+", " ", unescaped).strip()


def _canonical_label(text: str) -> str:
    """Return an ASCII, Title-Case canonical label (e.g., "Malmö" -> "Malmo")."""
    # Trim and collapse whitespace
    text = re.sub(r"\s+", " ", text or "").strip()
    # Normalize to ASCII
    text_ascii = (
        unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    )
    # Title-case common tokens
    canon = " ".join(w.capitalize() for w in text_ascii.split())
    # Known aliases for spelling variants across files
    aliases = {
        "Aalborg": "Alborg",
        "Edinburgh": "Edinburg",
    }
    return aliases.get(canon, canon)


def _bipartite_from_type(node_type: str) -> Optional[int]:
    if node_type == TYPE_CITY:
        return 0
    if node_type == TYPE_GOOD:
        return 1
    return None


# (Type mapping from YAML removed from public API to keep the module minimal.)


def _graph_from_goods_xml(xml_path: str) -> nx.MultiDiGraph:
    """Parse diagrams.net goods.xml into a NetworkX MultiDiGraph.

    Node types are unknown by default; edges are created with a generic relation.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    id_to_node: Dict[str, Dict[str, Any]] = {}
    for cell in root.findall(".//mxCell"):
        if cell.get("vertex") == "1":
            raw_val = cell.get("value") or ""
            label = _strip_html(raw_val)
            if not label:
                continue
            can = _canonical_label(label)
            id_to_node[cell.get("id")] = {
                "label": can,
                "raw_label": label,
                "node_type": TYPE_UNKNOWN,
            }

    G = nx.MultiDiGraph()
    for meta in id_to_node.values():
        label = meta["label"]
        ntype = meta["node_type"]
        if label not in G:
            bip = _bipartite_from_type(ntype)
            G.add_node(
                label,
                label=label,
                raw_label=meta["raw_label"],
                node_type=ntype,
                bipartite=bip,
            )

    for cell in root.findall(".//mxCell"):
        if cell.get("edge") == "1":
            src_id = cell.get("source")
            tgt_id = cell.get("target")
            if not src_id or not tgt_id:
                continue
            src_meta = id_to_node.get(src_id)
            tgt_meta = id_to_node.get(tgt_id)
            if not src_meta or not tgt_meta:
                continue
            u = src_meta["label"]
            v = tgt_meta["label"]
            G.add_edge(u, v, relation="related")

    return G


def graph_from_network(yaml_path: str) -> nx.MultiDiGraph:
    """Load a graph from a node-link YAML file representing the full network."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    G = json_graph.node_link_graph(data, directed=True, multigraph=True, edges="links")
    if not isinstance(G, nx.MultiDiGraph):
        G = nx.MultiDiGraph(G)
    return G


# (Replaced by graph_from_network)


def _infer_missing_node_types(G: nx.MultiDiGraph) -> None:
    """Infer node_type for nodes marked as unknown using edge patterns.

    Heuristic:
    - Nodes with indegree > 0 are treated as goods (TYPE_GOOD).
    - Nodes with indegree == 0 are treated as cities (TYPE_CITY).
    Then assigns bipartite accordingly for newly typed nodes.
    """
    for n, d in G.nodes(data=True):
        if d.get("node_type") in (None, "", TYPE_UNKNOWN):
            indeg = G.in_degree(n)
            ntype = TYPE_GOOD if indeg > 0 else TYPE_CITY
            d["node_type"] = ntype
            d["bipartite"] = _bipartite_from_type(ntype)


def _write_node_link_yaml(G: nx.MultiDiGraph, out_yaml_path: str) -> None:
    data = json_graph.node_link_data(G, edges="links")
    with open(out_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def _matrix_distance_rows(reader: csv.DictReader) -> Tuple[str, list[str]]:
    """Return (row_label_col, dest_cols) for matrix-style distance CSV.

    Assumes first column is the row (source city) and the rest are destination
    city columns.
    """
    fns = reader.fieldnames or []
    if not fns:
        raise ValueError("Empty CSV header for distances")
    row_label_col = fns[0]
    dest_cols = [c for c in fns[1:] if c]
    return row_label_col, dest_cols


def export_to_network(
    goods_xml_path: str,
    distances_csv_path: str,
    out_yaml_path: str,
    assume_undirected: bool = True,
) -> None:
    """Combine goods.xml and distances.csv into a single network YAML."""
    G = _graph_from_goods_xml(goods_xml_path)
    _infer_missing_node_types(G)

    with open(distances_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        row_label_col, dest_cols = _matrix_distance_rows(reader)
        for row in reader:
            raw_u = (row.get(row_label_col) or "").strip()
            if not raw_u:
                continue
            u = _canonical_label(raw_u)
            if u not in G:
                G.add_node(
                    u,
                    label=u,
                    raw_label=raw_u,
                    node_type=TYPE_CITY,
                    bipartite=_bipartite_from_type(TYPE_CITY),
                )
            for raw_v_col in dest_cols:
                d_str = row.get(raw_v_col)
                if d_str in (None, ""):
                    continue
                try:
                    dval = float(str(d_str).strip())
                except Exception:
                    continue
                raw_v = raw_v_col
                v = _canonical_label(raw_v)
                if u == v:
                    continue
                if v not in G:
                    G.add_node(
                        v,
                        label=v,
                        raw_label=raw_v,
                        node_type=TYPE_CITY,
                        bipartite=_bipartite_from_type(TYPE_CITY),
                    )
                G.add_edge(u, v, relation="distance", distance=dval)
                if assume_undirected:
                    G.add_edge(v, u, relation="distance", distance=dval)

    _write_node_link_yaml(G, out_yaml_path)


__all__ = [
    "graph_from_network",
    "export_to_network",
]
