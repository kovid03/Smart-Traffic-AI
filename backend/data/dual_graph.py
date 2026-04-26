import networkx as nx
import os

def create_dual_graph(primal_graph_path="data/network.graphml", dual_graph_path="data/dual_network.graphml", gamma=1.0):
    """
    Converts a primal road network graph into a dual graph where:
    - Nodes are road segments (edges in the primal graph).
    - Edges exist if two road segments share an intersection.
    """
    print(f"Loading primal graph from {primal_graph_path}...")
    # Load primal graph. osmnx uses MultiDiGraph
    try:
        primal_G = nx.read_graphml(primal_graph_path)
    except FileNotFoundError:
        print("Primal graph not found. Run download_network.py first.")
        return None

    print("Creating dual graph...")
    # A line graph of a directed graph has nodes representing the edges of the original graph.
    # networkx's line_graph does exactly this.
    dual_G = nx.line_graph(primal_G)
    
    # In networkx, the nodes of the line graph are tuples of the original edge: (u, v, key)
    # We need to map these tuple nodes to integer IDs for easier processing with Infomap, 
    # but we'll keep the mapping.
    
    # Relabel nodes to integers and store the original edge mapping as a node attribute
    mapping = {node: i for i, node in enumerate(dual_G.nodes())}
    dual_G_int = nx.relabel_nodes(dual_G, mapping)
    
    # Store the original edge IDs in the dual graph nodes
    for orig_edge, int_node in mapping.items():
        # orig_edge is (u, v, key)
        dual_G_int.nodes[int_node]['primal_u'] = orig_edge[0]
        dual_G_int.nodes[int_node]['primal_v'] = orig_edge[1]
        if len(orig_edge) > 2:
            dual_G_int.nodes[int_node]['primal_key'] = orig_edge[2]
            
        # Initialize default traffic density (k) if not present
        # In a real scenario, this will be updated dynamically
        dual_G_int.nodes[int_node]['density_k'] = 0.0

    print(f"Dual graph created with {len(dual_G_int.nodes)} nodes and {len(dual_G_int.edges)} edges.")
    
    # Save dual graph
    nx.write_graphml(dual_G_int, dual_graph_path)
    print(f"Saved dual graph to {dual_graph_path}")
    
    return dual_G_int

if __name__ == "__main__":
    create_dual_graph()
