import osmnx as ox
import networkx as nx
import os

def download_road_network(place_name="Connaught Place, New Delhi, India", filepath="data/network.graphml"):
    """
    Downloads the drivable road network for a given place using OpenStreetMap.
    """
    print(f"Downloading road network for: {place_name}...")
    
    # Download drivable roads
    try:
        G = ox.graph_from_place(place_name, network_type="drive")
    except Exception as e:
        print(f"Error downloading place, falling back to a point. Error: {e}")
        # Fallback to a point with a 1000m radius
        point = (28.6315, 77.2167) # Approx center of Connaught Place
        G = ox.graph_from_point(point, dist=1000, network_type="drive")

    # Add edge speeds and travel times (static data from OSM)
    G = ox.routing.add_edge_speeds(G, fallback=40)
    G = ox.routing.add_edge_travel_times(G)
    
    # Save the primal graph
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    ox.save_graphml(G, filepath=filepath)
    print(f"Saved primal graph to {filepath} with {len(G.nodes)} nodes and {len(G.edges)} edges.")
    return G

if __name__ == "__main__":
    download_road_network()
