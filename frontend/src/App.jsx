import React, { useEffect, useState } from 'react';
import { MapContainer, TileLayer, Polyline, Popup } from 'react-leaflet';
import { Line } from 'react-chartjs-2';
import 'chart.js/auto';

// Color palette for clusters
const CLUSTER_COLORS = [
  '#ef4444', '#3b82f6', '#10b981', '#f59e0b', '#8b5cf6',
  '#ec4899', '#14b8a6', '#f97316', '#6366f1', '#84cc16',
  '#06b6d4', '#d946ef', '#eab308', '#a855f7', '#22c55e'
];

function App() {
  const [network, setNetwork] = useState([]);
  const [clusters, setClusters] = useState({});
  const [anomalies, setAnomalies] = useState({});
  const [tvn, setTvn] = useState(1.0);
  const [timeStep, setTimeStep] = useState(100);

  // Default to Connaught Place, New Delhi coordinates
  const center = [28.6315, 77.2167];

  useEffect(() => {
    // Fetch network geometry
    fetch('http://localhost:8000/network')
      .then(res => res.json())
      .then(data => {
        if (data.segments) setNetwork(data.segments);
      })
      .catch(err => console.error("Error fetching network:", err));
  }, []);

  useEffect(() => {
    // Polling simulation
    const interval = setInterval(() => {
      fetch(`http://localhost:8000/clusters?step=${timeStep}`)
        .then(res => res.json())
        .then(data => {
          if (data.clusters) {
            setClusters(data.clusters);
            setTvn(data.tvn);
          }
        })
        .catch(err => console.error("Error fetching clusters:", err));

      fetch('http://localhost:8000/anomalies')
        .then(res => res.json())
        .then(data => {
          if (data.anomalies) setAnomalies(data.anomalies);
        })
        .catch(err => console.error("Error fetching anomalies:", err));

      setTimeStep(prev => prev >= 143 ? 0 : prev + 1); // Loop through the day
    }, 5000); // Poll every 5s

    return () => clearInterval(interval);
  }, [timeStep]);

  // Chart data for TVN history (mocked history)
  const chartData = {
    labels: ['T-4', 'T-3', 'T-2', 'T-1', 'Now'],
    datasets: [
      {
        label: 'Total Variance Normalization (TVN)',
        data: [0.95, 0.92, 0.88, 0.85, tvn],
        borderColor: '#3b82f6',
        tension: 0.4,
      }
    ]
  };

  return (
    <div className="flex h-screen bg-slate-900 text-white font-sans overflow-hidden">
      {/* Sidebar Panel */}
      <div className="w-96 bg-slate-800 p-6 shadow-2xl z-10 flex flex-col gap-6 overflow-y-auto">
        <div>
          <h1 className="text-2xl font-bold bg-gradient-to-r from-blue-400 to-emerald-400 bg-clip-text text-transparent">
            Smart Traffic Systems
          </h1>
          <p className="text-slate-400 text-sm mt-1">Real-time Community Detection & Prediction</p>
        </div>

        {/* Metrics Card */}
        <div className="bg-slate-700/50 rounded-xl p-4 border border-slate-600">
          <h2 className="text-sm font-semibold text-slate-300 uppercase tracking-wider mb-4">Cluster Cohesion</h2>
          <div className="flex items-end gap-2 mb-4">
            <span className="text-4xl font-light text-blue-400">{tvn.toFixed(4)}</span>
            <span className="text-slate-400 mb-1">TVN</span>
          </div>
          <div className="h-32">
            <Line data={chartData} options={{ maintainAspectRatio: false, plugins: { legend: { display: false } } }} />
          </div>
          <p className="text-xs text-slate-400 mt-2">Lower TVN indicates better traffic homogeneity within clusters.</p>
        </div>

        {/* Anomalies Card */}
        <div className="bg-slate-700/50 rounded-xl p-4 border border-slate-600 flex-1">
          <h2 className="text-sm font-semibold text-slate-300 uppercase tracking-wider mb-4 flex items-center justify-between">
            AI Anomaly Detection
            <span className="bg-red-500/20 text-red-400 text-xs px-2 py-1 rounded-full animate-pulse">
              {Object.keys(anomalies).length} Active
            </span>
          </h2>

          <div className="space-y-3">
            {Object.keys(anomalies).length === 0 ? (
              <p className="text-sm text-slate-400 italic text-center py-4">No congestion anomalies detected.</p>
            ) : (
              Object.entries(anomalies).map(([id, data]) => (
                <div key={id} className="bg-red-500/10 border border-red-500/30 rounded-lg p-3">
                  <div className="flex justify-between items-center mb-2">
                    <span className="font-mono text-xs text-slate-300">Segment #{id}</span>
                    <span className="text-xs font-bold text-red-400">High Residual</span>
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-sm">
                    <div><span className="text-slate-400">Actual:</span> {(data.actual * 100).toFixed(0)}%</div>
                    <div><span className="text-slate-400">Predicted:</span> {(data.predicted * 100).toFixed(0)}%</div>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        <div className="text-xs text-slate-500 text-center">
          Simulating Time Step: {timeStep} / 144
        </div>
      </div>

      {/* Main Map Area */}
      <div className="flex-1 relative">
        <MapContainer
          center={center}
          zoom={15}
          className="h-full w-full"
          zoomControl={false}
        >
          <TileLayer
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>'
          />

          {network.map(segment => {
            const clusterId = clusters[segment.id];
            const color = clusterId !== undefined
              ? CLUSTER_COLORS[clusterId % CLUSTER_COLORS.length]
              : '#334155'; // Default gray

            const isAnomaly = anomalies[segment.id] !== undefined;

            return (
              <Polyline
                key={segment.id}
                positions={segment.coords}
                color={isAnomaly ? '#ef4444' : color}
                weight={isAnomaly ? 6 : 4}
                opacity={0.8}
                pathOptions={{
                  className: isAnomaly ? 'animate-pulse' : 'transition-colors duration-1000'
                }}
              >
                <Popup>
                  <div className="text-slate-800">
                    <p className="font-bold">Segment ID: {segment.id}</p>
                    <p>Cluster: {clusterId !== undefined ? clusterId : 'None'}</p>
                    {isAnomaly && <p className="text-red-500 font-bold mt-1">Anomaly Detected!</p>}
                  </div>
                </Popup>
              </Polyline>
            )
          })}
        </MapContainer>
      </div>
    </div>
  );
}

export default App;
