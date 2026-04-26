import networkx as nx
import numpy as np
import pandas as pd
import os

def generate_traffic_data(dual_graph_path="data/dual_network.graphml", output_dir="data/simulated/", num_steps=24*6):
    """
    Generates synthetic traffic density data (k) for each road segment in the dual graph
    over a sequence of time steps (e.g., 5-minute intervals for 24 hours = 288 steps).
    Also calculates edge weights w_ij = |k_i - k_j|^gamma.
    """
    print(f"Loading dual graph from {dual_graph_path}...")
    try:
        G = nx.read_graphml(dual_graph_path)
    except FileNotFoundError:
        print("Dual graph not found. Run dual_graph.py first.")
        return

    os.makedirs(output_dir, exist_ok=True)
    nodes = list(G.nodes())
    num_nodes = len(nodes)
    
    # We'll simulate traffic density using a combination of base density and sine waves to mimic rush hours
    time_steps = np.arange(num_steps)
    
    # Create a base profile: Morning rush (step 8*12=96), Evening rush (step 17*12=204)
    # Assuming 5 min intervals, 288 steps per day
    base_profile = 0.2 + 0.3 * np.exp(-0.5 * ((time_steps - 96) / 20)**2) + \
                   0.4 * np.exp(-0.5 * ((time_steps - 204) / 24)**2)
                   
    # Add random noise and node-specific scaling
    traffic_data = []
    
    for i, node in enumerate(nodes):
        # Node-specific capacity/importance factor
        factor = np.random.uniform(0.5, 1.5)
        
        # Add random noise
        noise = np.random.normal(0, 0.05, num_steps)
        
        # Calculate density k_i (clipped between 0 and 1)
        density_profile = np.clip(base_profile * factor + noise, 0.0, 1.0)
        
        # Add some random anomalies (congestion spikes) to 5% of nodes
        if np.random.rand() < 0.05:
            spike_start = np.random.randint(0, num_steps - 12)
            density_profile[spike_start:spike_start+12] = np.clip(density_profile[spike_start:spike_start+12] + 0.4, 0.0, 1.0)
            
        traffic_data.append(density_profile)
        
    # traffic_data shape: (num_nodes, num_steps)
    traffic_data = np.array(traffic_data)
    
    # Save as CSV
    df = pd.DataFrame(traffic_data, index=nodes, columns=[f"step_{t}" for t in range(num_steps)])
    df.index.name = "node_id"
    csv_path = os.path.join(output_dir, "traffic_density.csv")
    df.to_csv(csv_path)
    print(f"Generated synthetic traffic data for {num_nodes} segments over {num_steps} steps. Saved to {csv_path}")

def update_graph_weights(G, density_series, gamma=1.0):
    """
    Updates the edge weights of the dual graph based on the current traffic densities.
    w_ij = |k_i - k_j|^gamma
    """
    # Assign densities to nodes
    for node in G.nodes():
        G.nodes[node]['density_k'] = density_series.get(node, 0.0)
        
    # Calculate edge weights
    for u, v in G.edges():
        k_u = float(G.nodes[u]['density_k'])
        k_v = float(G.nodes[v]['density_k'])
        weight = abs(k_u - k_v) ** gamma
        
        # Infomap usually works with flow/similarity, so we might need to invert this?
        # The paper says w_ij = |ki - kj|^gamma is the weight. 
        # If w_ij is high, density difference is high (heterogeneous). 
        # If we want homogenous clusters, random walker should stay where differences are low.
        # Thus transition probability should be inversely proportional to w_ij.
        # We will set 'weight' attribute directly, clustering step will handle the inversion if needed.
        # Let's add a small epsilon to avoid zero weights if inverted
        G[u][v]['weight_diff'] = weight
        G[u][v]['weight'] = 1.0 / (weight + 0.01) # Similarity weight

    return G

if __name__ == "__main__":
    generate_traffic_data()
