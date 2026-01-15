# 🚚 AI for Route Optimization in Logistics and Delivery

An Agentic AI-powered route optimization system that simulates real-world logistics and last‑mile delivery using intelligent agents, environmental factors (traffic, weather), and multiple optimization algorithms — Genetic Algorithm (GA), Hill Climbing (HC), Ant Colony Optimization (ACO), and Google OR-Tools.

---

## 🧠 Agentic AI at a glance
Each vehicle acts like an agent that:
- Extracts features from its assigned stops (count, urgency ratio, spacing, time-window slack).
- Uses a tiny PyTorch model to pick a suitable optimizer (HC/GA/ACO/OR-Tools) for its route.
- Re-optimizes when urgent or canceled orders appear or conditions change.

Note: the bundled model is an untrained demo; you can train offline and load weights.

---

## 🌍 Key Features
- Multi-Algorithm Optimization (GA, ACO, HC, OR-Tools with time windows).
- Traffic (TomTom) and Weather (OpenWeather) factors influence travel time (with safe fallbacks when APIs are absent).
- 5 Warehouses × 2 Vehicles each, capacity 5 per vehicle.
- Dynamic events — random cancel, add urgent order, auto re-optimization.
- Maps via OSMnx (optional) or a fast synthetic grid fallback.
- Streamlit dashboard + Folium map with per‑vehicle colored polylines and sidebar metrics.

---

## ⚙️ Installation
```bash
pip install -r requirements.txt
```

### requirements.txt (suggested)
```
torch
osmnx            # optional; enables real city maps & caching
networkx
pandas
numpy
folium
streamlit
streamlit-folium
matplotlib
requests
ortools
```

💡 Why optional OSMnx? First run may take time to download the city road network; subsequent runs use a cached pune.graphml and typically start in ~10 seconds. If OSMnx is not installed, the app automatically uses a synthetic grid.

---

## 🔑 Environment Variables
Create a .env or export these before running:
```
TOMTOM_API_KEY=your_tomtom_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
```
If absent, the app falls back to neutral factors (no live traffic/weather). Keys are read from environment; placeholders in code are not real secrets.

---

## ▶️ Run the App
```bash
streamlit run route-optimizer.py
```
Dashboard controls:
- Use OSMnx (if installed) toggle, place name (default Pune, India), grid size for synthetic map, and random seed.
- Click Run full simulation to build the map/graph, generate deliveries, assign vehicles, and optimize.

What you’ll see:
- Warehouses (green), deliveries (red urgent / blue normal / gray canceled), and color‑coded routes per vehicle.
- Sidebar: vehicle loads, algorithm distribution, average route distance, percent active, percent on‑time deliveries.

---

## 🧩 Architecture (high level)
```
Deliveries + Warehouses ─► Feature Extractor ─► Tiny PyTorch Model ─► Pick Optimizer
        │                                                     │
        └──────────────────────────── Graph (OSMnx/Synthetic) ┴─► HC / GA / ACO / OR‑Tools
                                           │
                                           └► Folium Map + Streamlit Dashboard
```

---

## 🔎 Notes & Limits
- OR‑Tools uses time windows; others minimize travel time with simple penalties.
- Traffic/Weather multipliers are coarse (demo-friendly) and resilient to API failures/timeouts.
- Seeding is optional; seed 0 = fully random.
- File name: route-optimizer.py (updated run command accordingly).

---

## 👩‍💻 Author
**Gayatri Shelar**
- B.Sc. IT (2022–2026), NM College, Mumbai
