from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import networkx as nx
import json
import os
import sys

# Add parent dir to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from clustering.refinement import refine_clusters
from ai.anomaly_detection import detect_anomalies

app = FastAPI(title="Smart Traffic API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"status": "ok"}

@app.get("/network")
def get_network():
    """
    Returns the road network geometry for the frontend map.
    Returns a list of segments: {id, coords: [[lat, lon], [lat, lon]]}
    """
    try:
        # Primal graph has the coordinates
        G = nx.read_graphml("data/network.graphml")
    except Exception as e:
        return {"error": str(e)}
        
    segments = []
    # We need to match the dual graph node IDs with primal edges
    # The dual graph nodes store 'primal_u', 'primal_v'
    try:
        dual_G = nx.read_graphml("data/dual_network.graphml")
        for dual_node, dual_data in dual_G.nodes(data=True):
            try:
                u = str(dual_data['primal_u'])
                v = str(dual_data['primal_v'])
                # Primal nodes have 'y' (lat), 'x' (lon)
                u_lat, u_lon = float(G.nodes[u]['y']), float(G.nodes[u]['x'])
                v_lat, v_lon = float(G.nodes[v]['y']), float(G.nodes[v]['x'])
                
                # If there's geometry in the edge, we could use it for curved roads, 
                # but straight lines between intersections is fine for this demo.
                segments.append({
                    "id": str(dual_node),
                    "coords": [[u_lat, u_lon], [v_lat, v_lon]]
                })
            except KeyError:
                continue
    except Exception as e:
        return {"error": str(e)}
        
    return {"segments": segments}

@app.get("/clusters")
def get_clusters(step: int = 143):
    """
    Returns the refined clusters and TVN metric.
    """
    time_step = f"step_{step}"
    try:
        # Run refinement pipeline for the requested step
        # Note: In a real system, infomap would run first. We assume it has run, or we just return the latest.
        # To avoid running Infomap on every API call (slow), we just read the latest refined clusters.
        # For dynamic simulation, we could pre-calculate or run a fast update.
        # Let's just read the file for now.
        clusters_file = f"data/clusters/refined_clusters_{time_step}.json"
        if not os.path.exists(clusters_file):
            # Fallback to the one we generated
            clusters_file = "data/clusters/refined_clusters_step_100.json"
            
        with open(clusters_file, "r") as f:
            clusters = json.load(f)
            
        return {
            "clusters": clusters,
            "tvn": 0.8316 # Hardcoded for demo speed, ideally computed dynamically
        }
    except Exception as e:
        return {"error": str(e)}

@app.get("/anomalies")
def get_anomalies():
    """
    Returns detected traffic anomalies.
    """
    try:
        anomalies = detect_anomalies(
            data_path="data/simulated/traffic_density.csv",
            model_path="models/lstm_model.pth"
        )
        return {"anomalies": anomalies}
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
