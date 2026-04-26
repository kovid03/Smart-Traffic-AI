import networkx as nx
from infomap import Infomap
import pandas as pd
import json
import os

def detect_communities(graph_path="data/dual_network.graphml", traffic_csv="data/simulated/traffic_density.csv", time_step="step_100", output_dir="data/clusters/"):
    """
    Runs the Infomap community detection algorithm on the dual graph
    for a specific time step's traffic data.
    """
    print(f"Loading dual graph from {graph_path}...")
    try:
        G = nx.read_graphml(graph_path)
    except FileNotFoundError:
        print("Dual graph not found.")
        return None

    try:
        df = pd.read_csv(traffic_csv, index_col="node_id")
    except FileNotFoundError:
        print("Traffic data not found.")
        return None

    if time_step not in df.columns:
        print(f"Time step {time_step} not found in traffic data.")
        return None

    # We need to import the update function from traffic_simulation
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from data.traffic_simulation import update_graph_weights
    
    # Update weights for the current time step
    density_series = df[time_step].to_dict()
    G = update_graph_weights(G, density_series)

    print("Initializing Infomap...")
    # Initialize Infomap
    # --two-level: Find a simple partition
    # --directed: The graph might be undirected but Infomap uses flow
    # Since our roads can be directed, and the dual graph edges just mean "connected at intersection",
    # let's treat the dual graph edges as undirected for simplicity unless we have directional flow.
    # We'll use undirected transitions for the random walk.
    im = Infomap("--two-level --directed")

    # Add links to Infomap
    # Node IDs must be integers
    node_mapping = {n: i for i, n in enumerate(G.nodes())}
    reverse_mapping = {i: n for n, i in node_mapping.items()}
    
    for u, v, data in G.edges(data=True):
        weight = data.get('weight', 1.0)
        im.add_link(node_mapping[u], node_mapping[v], weight)
        # Add reverse link since intersection connections are bidirectional
        im.add_link(node_mapping[v], node_mapping[u], weight)

    print("Running Infomap...")
    im.run()
    
    print(f"Found {im.num_top_modules} top-level modules.")
    
    # Extract clusters
    clusters = {}
    for node in im.tree:
        if node.is_leaf:
            orig_node_id = reverse_mapping[node.node_id]
            clusters[orig_node_id] = node.module_id
            
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, f"clusters_{time_step}.json")
    with open(out_file, 'w') as f:
        json.dump(clusters, f)
        
    print(f"Saved cluster assignments to {out_file}")
    return clusters

if __name__ == "__main__":
    detect_communities()
