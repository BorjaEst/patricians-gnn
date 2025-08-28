import os

import networkx as nx
import yaml

from trade_loader import export_to_network, graph_from_network

DATA_DIR = os.path.dirname(__file__) + "/assets"
XML_PATH = os.path.join(DATA_DIR, "goods.xml")


def test_load_graph_from_xml_via_export_and_load(tmp_path):
    # Create a minimal distances CSV to allow export_to_network to run
    distances_csv = tmp_path / "distances.csv"
    distances_csv.write_text("City,Alborg,Hamburg\nAlborg,0,2.4\nHamburg,2.4,0\n")

    out_yaml = tmp_path / "network.yml"
    export_to_network(XML_PATH, str(distances_csv), str(out_yaml))
    G = graph_from_network(str(out_yaml))
    assert isinstance(G, nx.MultiDiGraph)
    assert G.number_of_nodes() > 0
    assert G.number_of_edges() > 0
    # Edges created from XML should be preserved (generic relation acceptable)
    # At least one edge should have relation set
    assert any(d.get("relation") for *_, d in G.edges(data=True))


def test_node_link_roundtrip_with_types(tmp_path):
    # Build a tiny graph, serialize to YAML, load via helper
    H = nx.MultiDiGraph()
    H.add_node("FooCity", node_type="city", bipartite=0)
    H.add_node("BarGood", node_type="good", bipartite=1)
    H.add_edge("FooCity", "BarGood", relation="produces")

    from networkx.readwrite import json_graph

    data = json_graph.node_link_data(H)
    nl_yaml = tmp_path / "graph.yaml"
    nl_yaml.write_text(yaml.safe_dump(data, sort_keys=False))

    G = graph_from_network(str(nl_yaml))
    assert isinstance(G, nx.MultiDiGraph)
    assert G.nodes["FooCity"]["node_type"] == "city"
    assert G.nodes["BarGood"]["node_type"] == "good"
    assert any(d.get("relation") == "produces" for *_, d in G.edges(data=True))


def test_export_network_yaml_from_goods_and_distances(tmp_path):
    # Build a minimal goods graph with two cities so distances can connect them
    H = nx.MultiDiGraph()
    H.add_node("Alborg", node_type="city", bipartite=0)
    H.add_node("Hamburg", node_type="city", bipartite=0)
    from networkx.readwrite import json_graph

    goods_xml = XML_PATH  # reuse real XML for node presence
    # Minimal distances CSV (header plus one row/col)
    distances_csv = tmp_path / "distances.csv"
    distances_csv.write_text("City,Alborg,Hamburg\nAlborg,0,2.4\nHamburg,2.4,0\n")

    out_yaml = tmp_path / "network.yml"
    export_to_network(str(goods_xml), str(distances_csv), str(out_yaml))

    # Load combined network and validate edges exist both ways
    G = graph_from_network(str(out_yaml))
    assert G.has_edge("Alborg", "Hamburg")
    assert G.has_edge("Hamburg", "Alborg")
    # Check relation and distance attribute
    assert any(
        d.get("relation") == "distance" and abs(float(d.get("distance")) - 2.4) < 1e-9
        for *_, d in G.edges("Alborg", data=True)
    )
