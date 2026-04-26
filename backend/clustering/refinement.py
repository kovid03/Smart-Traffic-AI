import networkx as nx
import numpy as np
import pandas as pd
import json
import os

def calculate_tvn(G, clusters, density_dict):
    """
    Calculates Total Variance Normalization (TVN) as defined in the paper.
    TVN = (sum(N_c * var(c))) / (N * var(total))
    Lower TVN indicates better homogeneity within clusters.
    """
    N = len(G.nodes)
    
    # Global variance
    all_densities = [density_dict.get(n, 0) for n in G.nodes]
    if len(all_densities) < 2:
        return 0.0
    var_total = np.var(all_densities)
    if var_total == 0:
        return 1.0 # If there's no global variance, any clustering is "perfect" but meaningless
        
    # Per-cluster variance
    cluster_groups = {}
    for node, c_id in clusters.items():
        if c_id not in cluster_groups:
            cluster_groups[c_id] = []
        cluster_groups[c_id].append(density_dict.get(str(node), 0)) # Keys might be strings from JSON
        
    numerator = 0
    for c_id, densities in cluster_groups.items():
        N_c = len(densities)
        if N_c > 1:
            var_c = np.var(densities)
            numerator += N_c * var_c
            
    tvn = numerator / (N * var_total)
    return tvn

def refine_clusters(graph_path="data/dual_network.graphml", 
                    clusters_path="data/clusters/clusters_step_100.json",
                    traffic_csv="data/simulated/traffic_density.csv",
                    time_step="step_100",
                    output_dir="data/clusters/"):
    """
    Refines the communities detected by Infomap to improve homogeneity and contiguity.
    """
    print("Loading data for refinement...")
    try:
        G = nx.read_graphml(graph_path)
        with open(clusters_path, 'r') as f:
            clusters = json.load(f)
        df = pd.read_csv(traffic_csv, index_col="node_id")
    except Exception as e:
        print(f"Error loading data: {e}")
        return
        
    density_dict = {str(k): v for k, v in df[time_step].to_dict().items()}
    
    # 1. Calculate initial TVN
    initial_tvn = calculate_tvn(G, clusters, density_dict)
    print(f"Initial TVN: {initial_tvn:.4f}")
    
    refined_clusters = clusters.copy()
    
    # 2. Refinement Algorithm (simplified version of the paper's heuristic)
    # The paper uses boundary nodes to move them between communities to lower variance
    
    # Find boundary nodes (nodes with neighbors in different clusters)
    boundary_nodes = []
    for node in G.nodes():
        node_str = str(node)
        if node_str not in refined_clusters: continue
        my_cluster = refined_clusters[node_str]
        
        for neighbor in G.neighbors(node):
            neigh_str = str(neighbor)
            if neigh_str in refined_clusters and refined_clusters[neigh_str] != my_cluster:
                boundary_nodes.append((node_str, my_cluster, refined_clusters[neigh_str]))
                
    # Try moving boundary nodes to neighboring clusters if it improves their local variance difference
    # A full optimization would recalculate TVN, but that's expensive.
    # We do a greedy pass.
    moves = 0
    for node, old_c, new_c in boundary_nodes:
        # Check current cluster mean
        old_c_nodes = [n for n, c in refined_clusters.items() if c == old_c]
        new_c_nodes = [n for n, c in refined_clusters.items() if c == new_c]
        
        if not old_c_nodes or not new_c_nodes: continue
        
        old_mean = np.mean([density_dict.get(n, 0) for n in old_c_nodes])
        new_mean = np.mean([density_dict.get(n, 0) for n in new_c_nodes])
        
        node_density = density_dict.get(node, 0)
        
        # If the node is closer to the new cluster's mean, move it
        if abs(node_density - new_mean) < abs(node_density - old_mean):
            refined_clusters[node] = new_c
            moves += 1
            
    print(f"Performed {moves} boundary node reassignments to improve homogeneity.")
    
    # 3. Ensure Contiguity
    # Check if any cluster is disconnected in the dual graph
    # If a component is disconnected, assign the smaller disconnected part to an adjacent cluster
    final_clusters = {}
    
    # Build a subgraph for each cluster and find connected components
    cluster_ids = set(refined_clusters.values())
    
    next_new_c_id = max(cluster_ids) + 1 if cluster_ids else 0
    
    for c_id in cluster_ids:
        c_nodes = [n for n, c in refined_clusters.items() if c == c_id]
        # Nodes in GraphML are read as strings if they were written as strings.
        # But `G` nodes are whatever networkx kept them as. We need to match types.
        # Our clusters keys are strings from JSON. G nodes are likely strings too.
        sub_G = G.subgraph(c_nodes)
        
        # In a directed graph (which nx.line_graph might produce as directed or we treat as undirected for contiguity)
        # we check weak connectedness.
        components = list(nx.weakly_connected_components(sub_G)) if G.is_directed() else list(nx.connected_components(sub_G))
        
        if len(components) == 1:
            for n in components[0]: final_clusters[n] = c_id
        else:
            print(f"Cluster {c_id} is fragmented into {len(components)} components. Repairing contiguity...")
            # Keep the largest component as the original cluster
            components.sort(key=len, reverse=True)
            for n in components[0]: final_clusters[n] = c_id
            
            # The smaller components need to be absorbed into neighboring clusters
            # For simplicity, we just make them new clusters for now, or assign to the most common neighbor
            for comp in components[1:]:
                for n in comp:
                    # Find neighbors in the full graph
                    neighbors = list(G.neighbors(n))
                    neighbor_clusters = [final_clusters.get(str(neigh)) for neigh in neighbors if str(neigh) in final_clusters]
                    if neighbor_clusters:
                        # Assign to most frequent neighbor cluster
                        from collections import Counter
                        most_common = Counter(neighbor_clusters).most_common(1)[0][0]
                        final_clusters[n] = most_common
                    else:
                        # Fallback to a new cluster
                        final_clusters[n] = next_new_c_id
                next_new_c_id += 1

    # 4. Calculate final TVN
    final_tvn = calculate_tvn(G, final_clusters, density_dict)
    print(f"Final TVN after refinement: {final_tvn:.4f}")
    
    # Save results
    out_file = os.path.join(output_dir, f"refined_clusters_{time_step}.json")
    with open(out_file, 'w') as f:
        json.dump(final_clusters, f)
        
    print(f"Saved refined cluster assignments to {out_file}")
    
    return final_clusters, initial_tvn, final_tvn

if __name__ == "__main__":
    refine_clusters()
