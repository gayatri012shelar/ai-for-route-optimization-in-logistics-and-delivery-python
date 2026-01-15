"""
Simplified version of AAI Mini Project
- Uses only 5 warehouses
- Each warehouse has 2 vehicles
- Each vehicle capacity = 5 (max 50 deliveries total)
- Random number of deliveries generated each run
- Optimizes vehicles independently using GA, HC, ACO
- Displays warehouse, vehicle ID, chosen algorithm, and path
- Shows deliveries (urgent=red, normal=blue, canceled=gray)
- Auto-cancels random orders (system-driven)
- Removes manual add/cancel order buttons
- OSMnx loads smaller bounding box (5 km around city center)
"""

from __future__ import annotations
import random, math, os, requests
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

import matplotlib.cm as cm
import matplotlib.colors as mcolors

import numpy as np
import pandas as pd
import networkx as nx
import itertools
import folium
import streamlit as st
from streamlit_folium import st_folium

# API keys (replace placeholders or set environment variables)
TOMTOM_API_KEY = os.getenv("TOMTOM_API_KEY", "traffic_key")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "weather_key")

# Try to import OSMnx
try:
    import osmnx as ox
    OSMNX_AVAILABLE = True
except Exception:
    OSMNX_AVAILABLE = False

priority_weight = {
    'medicine': 3,
    'food': 2,
    'groceries': 1,
    'gadgets': 1,
    'fashion': 1
}

# ----------------------------
# Model
# ----------------------------
class OptimizerSelector(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 16)
        self.fc2 = nn.Linear(16, 16)
        self.fc3 = nn.Linear(16, 4)  # 4 optimizers: HC, GA, ACO, OR-Tools

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)  # logits

# Initialize PyTorch model (untrained demo version)
optimizer_selector_model = OptimizerSelector()

# For demo, we won't train here. But you can train offline and load weights.
optimizer_selector_model.eval()

# ----------------------------
# Data classes
# ----------------------------
@dataclass
class Warehouse:
    id: int
    node: int
    lat: float
    lon: float
    vehicles: List['Vehicle'] = field(default_factory=list)

@dataclass
class Vehicle:
    id: int
    warehouse_id: int
    capacity: int = 5
    assigned_deliveries: List[int] = field(default_factory=list)
    route: List[int] = field(default_factory=list)
    best_algo: str = ""

@dataclass
class Delivery:
    id: int
    lat: float
    lon: float
    node: int
    category: str
    time_window: Tuple[int, int] = (30, 120)
    warehouse_id: Optional[int] = None
    assigned_vehicle_id: Optional[int] = None
    urgent: bool = False
    completed: bool = False
    canceled: bool = False

# ----------------------------
# Utility
# ----------------------------
def haversine(a: Tuple[float,float], b: Tuple[float,float]) -> float:
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    R = 6371000
    x = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    return 2*R*math.asin(math.sqrt(x))

# ----------------------------
# Graph builders
# ----------------------------
def build_city_graph_from_osm(place_name: str = "Pune, India", dist: int = 5000):
    if not OSMNX_AVAILABLE:
        raise RuntimeError("OSMnx not installed")
    st.info(f"Downloading OSM graph for: {place_name} (within {dist}m). This can take time.")
    center = ox.geocode(place_name)
    G = ox.graph_from_point(center, dist=dist, network_type='drive')
    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)
    for n in G.nodes:
        if 'x' not in G.nodes[n] and 'lon' in G.nodes[n]:
            G.nodes[n]['x'] = G.nodes[n].get('lon')
            G.nodes[n]['y'] = G.nodes[n].get('lat')
    return G

def build_synthetic_grid_graph(nx_size: int = 30, spacing_m: int = 200) -> nx.DiGraph:
    G = nx.DiGraph()
    node_id = 0
    for i in range(nx_size):
        for j in range(nx_size):
            lat = i * (spacing_m/111000.0)
            lon = j * (spacing_m/111000.0)
            G.add_node(node_id, y=lat, x=lon)
            node_id += 1
    for i in range(nx_size):
        for j in range(nx_size):
            n = i*nx_size + j
            for di,dj in [(1,0),(-1,0),(0,1),(0,-1)]:
                ni, nj = i+di, j+dj
                if 0 <= ni < nx_size and 0 <= nj < nx_size:
                    m = ni*nx_size+nj
                    dist = spacing_m
                    travel_time = dist / 11.11
                    G.add_edge(n, m, length=dist, travel_time=travel_time)
    return G


# ----------------------------
# API integrations (placeholders)
# ----------------------------

def fetch_traffic_from_tomtom(lat: float, lon: float):
    url = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
    params = {"point": f"{lat},{lon}", "unit": "KMPH", "key": TOMTOM_API_KEY}
    try:
        resp = requests.get(url, params=params, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            current_speed = data.get("flowSegmentData", {}).get("currentSpeed")
            free_speed = data.get("flowSegmentData", {}).get("freeFlowSpeed")
            if current_speed and free_speed:
                return free_speed / max(current_speed, 1)
    except Exception:
        pass
    return 1.0   # <-- always fallback


def fetch_weather_from_openweather(lat: float, lon: float):
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"lat": lat, "lon": lon, "appid": OPENWEATHER_API_KEY, "units": "metric"}
    try:
        resp = requests.get(url, params=params, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            weather = data.get("weather", [{}])[0].get("main", "")
            if "Rain" in weather or "Storm" in weather:
                return 1.5
            elif "Snow" in weather:
                return 1.8
            return 1.0
    except Exception:
        pass
    return 1.0   # <-- always fallback


# ----------------------------
# Warehouses, vehicles, deliveries
# ----------------------------
def place_warehouses(G, k: int = 5, seed: int = 42):
    random.seed(seed)
    nodes = list(G.nodes)
    warehouses = []
    samples = np.linspace(0,len(nodes)-1,k,dtype=int)
    for idx,s in enumerate(samples):
        n = nodes[int(s)]
        wh = Warehouse(id=idx,node=n,lat=G.nodes[n]['y'],lon=G.nodes[n]['x'])
        warehouses.append(wh)
    return warehouses

def create_vehicles_for_warehouses(warehouses, n_per_wh=2):
    vehicles = []
    for w in warehouses:
        for i in range(n_per_wh):
            vid = f"{w.id}_V{i}"
            v = Vehicle(id=vid, warehouse_id=w.id, capacity=5)
            vehicles.append(v)
            w.vehicles.append(v)
    return vehicles

def optimize_all_vehicles(vehicles, deliveries, warehouses, G):
    """Optimize all vehicles in the system."""
    for v in vehicles:
        if v.assigned_deliveries:
            optimize_vehicle(v, deliveries, warehouses, G)

def generate_random_deliveries(G: nx.Graph, vehicles, seed: Optional[int] = None) -> Dict[int, Delivery]:
    # Only set seed if explicitly passed
    if seed is not None:
        random.seed(seed)

    nodes = list(G.nodes)
    categories = ['food', 'medicine', 'groceries', 'gadgets', 'fashion']

    # Each vehicle has its own capacity
    max_deliveries = sum(v.capacity for v in vehicles)
    # Randomly decide number of deliveries (at least 1, at most system capacity)
    num_deliveries = random.randint(1, max_deliveries)

    deliveries = {}
    for i in range(num_deliveries):
        node = random.choice(nodes)
        x = G.nodes[node].get('x', 0)
        y = G.nodes[node].get('y', 0)
        cat = random.choice(categories)
        urgent = random.random() < 0.15
        tw = (0, 20) if urgent else (30, random.randint(60, 120))
        deliveries[i] = Delivery(
            id=i,
            lat=y,
            lon=x,
            node=node,
            category=cat,
            time_window=tw,
            urgent=urgent
        )
    return deliveries


def assign_deliveries_to_vehicles(deliveries, warehouses, vehicles):
    """
    Assign deliveries to nearest warehouse, then distribute fairly across that
    warehouse's vehicles (respecting per-vehicle capacity).
    """
    # Clear previous assignments
    for v in vehicles:
        v.assigned_deliveries = []

    # Group deliveries by warehouse
    wh_deliveries = {}
    for d in deliveries.values():
        if d.warehouse_id is None:
            d.warehouse_id = warehouses[0].id  # fallback
        wh_deliveries.setdefault(d.warehouse_id, []).append(d)

    # Assign per warehouse
    for wh in warehouses:
        vehs = [v for v in vehicles if v.warehouse_id == wh.id]
        if not vehs:
            continue
        del_list = wh_deliveries.get(wh.id, [])
        random.shuffle(del_list)  # shuffle so assignment is not biased

        vi = 0
        for d in del_list:
            assigned = False
            for _ in range(len(vehs)):
                v = vehs[vi % len(vehs)]
                if len(v.assigned_deliveries) < v.capacity:
                    v.assigned_deliveries.append(d.id)
                    d.assigned_vehicle_id = v.id
                    assigned = True
                    break
                vi += 1
            if not assigned:
                # no capacity left in this warehouse
                pass
            vi += 1

def extract_features(vehicle, deliveries, G):
    delivery_ids = vehicle.assigned_deliveries
    if not delivery_ids:
        return torch.tensor([0, 0, 0, 0], dtype=torch.float32)

    # Feature 1: number of deliveries
    num_deliveries = len(delivery_ids)

    # Feature 2: urgent ratio
    urgent_ratio = sum(1 for d_id in delivery_ids if deliveries[d_id].urgent) / num_deliveries

    # Feature 3: average pairwise distance
    nodes = [deliveries[d_id].node for d_id in delivery_ids]
    dists = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            try:
                dists.append(nx.shortest_path_length(G, nodes[i], nodes[j], weight="travel_time"))
            except:
                dists.append(1000)
    avg_dist = np.mean(dists) if dists else 0

    # Feature 4: max time window slack
    tw_slack = max((d.time_window[1] - d.time_window[0]) for d in deliveries.values() if d.id in delivery_ids)

    return torch.tensor([num_deliveries, urgent_ratio, avg_dist, tw_slack], dtype=torch.float32)


# ----------------------------
# Assignment
# ----------------------------
def assign_deliveries_to_nearest_warehouse(deliveries: Dict[int, Delivery], warehouses: List[Warehouse]) -> None:
    wh_coords = [(wh.id, (wh.lat, wh.lon)) for wh in warehouses]
    for d in deliveries.values():
        best_wh = None
        best_dist = float('inf')
        for wh_id, (lat, lon) in wh_coords:
            dist = haversine((d.lat, d.lon), (lat, lon))
            if dist < best_dist:
                best_dist = dist
                best_wh = wh_id
        d.warehouse_id = best_wh

def is_delivery_reached(route_node, delivery_node, G, tolerance=30):
    """Check if a route node corresponds to a delivery node (or is very close)."""
    if route_node == delivery_node:
        return True
    # fallback: check Euclidean distance between nodes
    if 'y' in G.nodes[route_node] and 'x' in G.nodes[route_node]:
        if 'y' in G.nodes[delivery_node] and 'x' in G.nodes[delivery_node]:
            lat1, lon1 = G.nodes[route_node]['y'], G.nodes[route_node]['x']
            lat2, lon2 = G.nodes[delivery_node]['y'], G.nodes[delivery_node]['x']
            dist = haversine((lat1, lon1), (lat2, lon2))
            return dist <= tolerance   # within 30 meters
    return False

# ----------------------------
# Route cost & path builder
# ----------------------------

def route_distance(G: nx.Graph, route: List[int], env_factors=None, warehouse_id=None) -> float:
    from functools import lru_cache
    @lru_cache(maxsize=None)
    def cached_distance(a, b):
        try:
            return nx.shortest_path_length(G, a, b, weight="travel_time")
        except:
            return 99999

    dist = 0.0
    for i in range(len(route)-1):
        base = cached_distance(route[i], route[i+1])
        if env_factors and warehouse_id is not None:
            traffic_factor, weather_factor = env_factors.get(warehouse_id, (1.0, 1.0))
        else:
            traffic_factor, weather_factor = 1.0, 1.0
        dist += base * traffic_factor * weather_factor
    return dist


def build_full_path_from_sequence(node_sequence: List[int], G: nx.Graph) -> List[int]:
    full = []
    for a,b in zip(node_sequence, node_sequence[1:]):
        try:
            path = nx.shortest_path(G, a, b, weight='travel_time')
        except Exception:
            path = [a,b]
        if not full:
            full.extend(path)
        else:
            if full[-1] == path[0]:
                full.extend(path[1:])
            else:
                full.extend(path)
    return full

# ----------------------------
# Optimization algorithms (with safety checks)
# ----------------------------

def ortools_optimize(G, delivery_ids, start_node, end_node, deliveries):
    if not delivery_ids:
        return [start_node, end_node], route_distance(G, [start_node, end_node])

    # Map deliveries to indices
    all_nodes = [start_node] + [deliveries[d_id].node for d_id in delivery_ids] + [end_node]
    node_index = {node: idx for idx, node in enumerate(all_nodes)}
    size = len(all_nodes)

    # Distance matrix
    dist_matrix = [[0] * size for _ in range(size)]
    for i in range(size):
        for j in range(size):
            if i != j:
                try:
                    dist_matrix[i][j] = nx.shortest_path_length(
                        G, all_nodes[i], all_nodes[j], weight="travel_time"
                    )
                except:
                    dist_matrix[i][j] = 100000  # large fallback

    # OR-Tools manager + routing model
    manager = pywrapcp.RoutingIndexManager(size, 1, [0], [size - 1])
    routing = pywrapcp.RoutingModel(manager)

    # Distance callback
    def distance_callback(from_index, to_index):
        return dist_matrix[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    # Time dimension (same as distance here)
    def time_callback(from_index, to_index):
        return dist_matrix[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]

    time_callback_index = routing.RegisterTransitCallback(time_callback)
    routing.AddDimension(
        time_callback_index,
        300,    # waiting slack (5 minutes)
        14400,  # max route time (4h)
        False,
        "Time"
    )
    time_dimension = routing.GetDimensionOrDie("Time")

    # Apply time windows (skip depots)
    for d_id in delivery_ids:
        node = deliveries[d_id].node
        idx = node_index[node]
        index = manager.NodeToIndex(idx)

        start_tw, end_tw = deliveries[d_id].time_window
        # Convert to seconds
        start_tw, end_tw = max(0, start_tw * 60), max(0, end_tw * 60)

        # Ensure valid range
        if end_tw < start_tw:
            end_tw = start_tw + 60  # add 1 min slack

        # Apply range safely
        try:
            time_dimension.CumulVar(index).SetRange(start_tw, end_tw)
        except Exception:
            # if anything fails, fall back to relaxed constraint
            time_dimension.CumulVar(index).SetRange(0, 14400)

    # Search parameters
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_parameters.time_limit.seconds = 10  # increased for stability

    # Solve
    try:
        solution = routing.SolveWithParameters(search_parameters)
    except Exception:
        return [start_node, end_node], 99999

    if not solution:
        return [start_node, end_node], 99999

    # Extract route
    route_nodes = []
    index = routing.Start(0)
    while not routing.IsEnd(index):
        node = all_nodes[manager.IndexToNode(index)]
        route_nodes.append(node)
        index = solution.Value(routing.NextVar(index))
    route_nodes.append(all_nodes[manager.IndexToNode(index)])

    return route_nodes, route_distance(G, route_nodes)


def hill_climbing(G, nodes, start_node, end_node, max_iter=50):
    if not nodes:
        return [start_node, end_node], route_distance(G, [start_node, end_node])
    if len(nodes) < 2:
        route = [start_node] + nodes + [end_node]
        return route, route_distance(G, route)
    current = nodes[:]
    best_route = [start_node] + current + [end_node]
    best_cost = route_distance(G, best_route)
    for _ in range(max_iter):
        i, j = random.sample(range(len(current)), 2)
        neighbor = current[:]
        neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
        route = [start_node] + neighbor + [end_node]
        cost = route_distance(G, route)
        if cost < best_cost:
            current = neighbor
            best_cost = cost
            best_route = route
    return best_route, best_cost

def ga_optimize(G, delivery_ids, start_node, end_node, deliveries, pop_size=20, generations=20):
    for did in delivery_ids:
        if did not in deliveries:
            st.error(f"Internal error: delivery id {did} not in deliveries dict")
            raise KeyError(did)
    if not delivery_ids:
        return [start_node, end_node], route_distance(G, [start_node, end_node])
    if len(delivery_ids) < 2:
        route = [start_node] + [deliveries[d_id].node for d_id in delivery_ids] + [end_node]
        return route, route_distance(G, route)

    def fitness(order_ids):
        route_nodes = [start_node] + [deliveries[d_id].node for d_id in order_ids] + [end_node]
        base_time = route_distance(G, route_nodes)
        lateness_penalty = 0
        for d_id in order_ids:
            d = deliveries[d_id]
            if base_time > d.time_window[1] * 60:
                lateness_penalty += priority_weight.get(d.category, 1) * (base_time - d.time_window[1] * 60)
        return -(base_time + lateness_penalty)

    population = [random.sample(delivery_ids, len(delivery_ids)) for _ in range(pop_size)]
    for _ in range(generations):
        scored = sorted([(fitness(ind), ind) for ind in population], reverse=True)
        survivors = [ind for _, ind in scored[:max(2, pop_size // 2)]]
        children = []
        while len(children) < pop_size // 2 and len(survivors) >= 2:
            p1, p2 = random.sample(survivors, 2)
            cut = random.randint(1, len(delivery_ids) - 1)
            child = p1[:cut] + [x for x in p2 if x not in p1[:cut]]
            if random.random() < 0.15 and len(child) >= 2:
                i, j = random.sample(range(len(child)), 2)
                child[i], child[j] = child[j], child[i]
            children.append(child)
        population = survivors + children
    best = max(population, key=fitness)
    best_route = [start_node] + [deliveries[d_id].node for d_id in best] + [end_node]
    return best_route, route_distance(G, best_route)


def aco_optimize(G, delivery_ids, start_node, end_node, deliveries, ants=10, iterations=15, alpha=1, beta=2, rho=0.4):
    for did in delivery_ids:
        if did not in deliveries:
            st.error(f"Internal error: delivery id {did} not in deliveries dict")
            raise KeyError(did)
    if not delivery_ids:
        return [start_node, end_node], route_distance(G, [start_node, end_node])

    all_nodes = [start_node] + [deliveries[d_id].node for d_id in delivery_ids] + [end_node]
    pher = {(i, j): 1.0 for i in all_nodes for j in all_nodes if i != j}
    best_route, best_cost = None, float('inf')

    for _ in range(iterations):
        all_routes = []
        for _ in range(ants):
            unvisited = delivery_ids[:]
            current = start_node
            route = [start_node]
            while unvisited:
                probs = []
                for d_id in unvisited:
                    nxt = deliveries[d_id].node
                    tau = pher.get((current, nxt), 1.0) ** alpha
                    try:
                        dist = nx.shortest_path_length(G, current, nxt, weight='travel_time')
                    except:
                        dist = 1e6
                    eta = (1.0 / dist) ** beta if dist > 0 else 0
                    probs.append((nxt, tau * eta, d_id))
                s = sum(p for _, p, _ in probs)
                if s == 0:
                    nxt_did = random.choice(unvisited)
                else:
                    r = random.random() * s
                    cum = 0
                    nxt_did = unvisited[-1]
                    for nxt, p, d_id in probs:
                        cum += p
                        if r <= cum:
                            nxt_did = d_id
                            break
                nxt_node = deliveries[nxt_did].node
                route.append(nxt_node)
                unvisited.remove(nxt_did)
                current = nxt_node
            route.append(end_node)
            cost = route_distance(G, route)
            all_routes.append((route, cost))
            if cost < best_cost:
                best_cost = cost
                best_route = route
        for k in list(pher.keys()):
            pher[k] *= (1 - rho)
        for route, cost in all_routes:
            contrib = 1.0 / (cost + 1e-9)
            for i in range(len(route) - 1):
                pher[(route[i], route[i + 1])] = pher.get((route[i], route[i + 1]), 1.0) + contrib
    return best_route, best_cost


# ----------------------------
# Vehicle optimizer selector
# ----------------------------

def optimize_vehicle(vehicle, deliveries, warehouses, G, env_factors=None, progress=None):
    if not vehicle.assigned_deliveries:
        return None
    wh = next((w for w in warehouses if w.id == vehicle.warehouse_id), None)
    if not wh:
        return None

    start = end = wh.node
    delivery_ids = vehicle.assigned_deliveries
    nodes = [deliveries[d_id].node for d_id in delivery_ids]

    # Use PyTorch to pick optimizer
    features = extract_features(vehicle, deliveries, G)
    with torch.no_grad():
        logits = optimizer_selector_model(features)
        pred = torch.argmax(logits).item()

    if pred == 0:  # HC
        algo = "HC"
        route, cost = hill_climbing(G, nodes, start, end)

    elif pred == 1:  # GA
        algo = "GA"
        pop, gen = 5, 5   # fixed defaults
        route, cost = ga_optimize(
            G, delivery_ids, start, end, deliveries,
            pop_size=pop, generations=gen
        )

    elif pred == 2:  # ACO
        algo = "ACO"
        ants, iters = 5, 5   # fixed defaults
        route, cost = aco_optimize(
            G, delivery_ids, start, end, deliveries,
            ants=ants, iterations=iters
        )

    else:  # OR-Tools
        algo = "OR-Tools"
        route, cost = ortools_optimize(G, delivery_ids, start, end, deliveries)

    vehicle.route = build_full_path_from_sequence(route, G)
    vehicle.best_algo = algo
    cost = route_distance(G, vehicle.route, env_factors, vehicle.warehouse_id)
    return algo, cost, route


# ----------------------------
# Dynamic events
# ----------------------------
def cancel_random_order(deliveries, vehicles, warehouses, G):
    """Cancel one random not-yet-completed order and re-optimize its vehicle."""
    active = [d for d in deliveries.values() if not d.completed and not d.canceled]
    if not active:
        return None
    victim = random.choice(active)
    victim.canceled = True  # mark as canceled
    # remove from vehicle assignment
    if victim.assigned_vehicle_id is not None:
        v = next((x for x in vehicles if x.id == victim.assigned_vehicle_id), None)
        if v and victim.id in v.assigned_deliveries:
            v.assigned_deliveries.remove(victim.id)
            # re-optimize this vehicle
            optimize_vehicle(v, deliveries, warehouses, G)
    return victim

def add_urgent_order(G, deliveries, warehouses, vehicles, next_id: int):
    """Add a new urgent order to the nearest warehouse and re-optimize vehicle."""
    nodes = list(G.nodes)
    node = random.choice(nodes)
    x, y = G.nodes[node]['x'], G.nodes[node]['y']
    new_del = Delivery(id=next_id, lat=y, lon=x, node=node, category='urgent', urgent=True, time_window=(0,20))
    # assign nearest warehouse
    best_wh, best_dist = None, float('inf')
    for wh in warehouses:
        d = haversine((y,x), (wh.lat, wh.lon))
        if d < best_dist:
            best_dist = d; best_wh = wh
    new_del.warehouse_id = best_wh.id
    deliveries[next_id] = new_del
    # assign to vehicle with least load
    wh = best_wh
    if wh.vehicles:
        v = min(wh.vehicles, key=lambda v: len(v.assigned_deliveries))
        v.assigned_deliveries.append(next_id)
        new_del.assigned_vehicle_id = v.id
        optimize_vehicle(v, deliveries, warehouses, G)
    return new_del

# ----------------------------
# Dashboard & wiring
# ----------------------------

def run_full_pipeline(use_osm=False, place_name="Pune, India", nx_size=30, seed=1):
    if seed is not None and seed > 0:
        random.seed(seed)
        np.random.seed(seed)
    else:
        # don't call random.seed() to keep full randomness
        pass
    if use_osm and OSMNX_AVAILABLE:
        if os.path.exists("pune.graphml"):
            G = ox.load_graphml("pune.graphml")
        else:
            G = build_city_graph_from_osm(place_name=place_name, dist=5000)
            ox.save_graphml(G, "pune.graphml")
    else:
        # fallback to synthetic grid (fast)
        G = build_synthetic_grid_graph(nx_size)

    warehouses = place_warehouses(G, k=5, seed=seed)
    vehicles = create_vehicles_for_warehouses(warehouses, n_per_wh=2)
    deliveries = generate_random_deliveries(G, vehicles)
    assign_deliveries_to_nearest_warehouse(deliveries, warehouses)   # ✅ assign nearest WH first
    assign_deliveries_to_vehicles(deliveries, warehouses, vehicles)  # ✅ then split across vehicles
    optimize_all_vehicles(vehicles, deliveries, warehouses, G)

    # --- Step 2: Optimize remaining deliveries ---
    env_factors = get_environment_factors(warehouses)

    # Optimize all vehicles with cached factors
    for v in vehicles:
        if v.assigned_deliveries:
            optimize_vehicle(v, deliveries, warehouses, G, env_factors=env_factors)


    return G, warehouses, vehicles, deliveries


def get_vehicle_colors(vehicles):
    # Generate distinct colors using matplotlib's tab20 colormap
    cmap = cm.get_cmap('tab20', len(vehicles))
    return {v.id: mcolors.to_hex(cmap(i)) for i, v in enumerate(vehicles)}



def render_dashboard(G, warehouses, vehicles, deliveries):
    st.title("🚚 Route Optimization Dashboard — Full Simulation")
    
    # --- Vehicle colors (compute once) ---
    vehicle_colors = get_vehicle_colors(vehicles)
    
    # --- Vehicle load summary (deliveries per vehicle) ---
    st.sidebar.markdown("### 📦 Vehicle Load Summary")
    for w in warehouses:
        st.sidebar.markdown(f"**Warehouse {w.id}:**")
        for v in [veh for veh in vehicles if veh.warehouse_id == w.id]:
            st.sidebar.markdown(f"- {v.id}: {len(v.assigned_deliveries)} deliveries")
    st.sidebar.markdown("---")
    
    # --- Debug: Vehicle Assignments ---
    if st.sidebar.checkbox("Show vehicle assignments", value=False):
        st.subheader("🔍 Vehicle Assignments (Debug)")

        st.markdown("**Global vehicle list:**")
        for v in vehicles:
            st.write(f"- {v.id} — warehouse {v.warehouse_id}")

        st.markdown("**Warehouse-wise vehicles:**")
        for w in warehouses:
            st.write(f"- Warehouse {w.id}: {[v.id for v in w.vehicles]}")

    # --- Sidebar Stats ---
    total_del = len(deliveries)
    delivered = sum(1 for d in deliveries.values() if d.completed and not d.canceled)
    canceled_del = sum(1 for d in deliveries.values() if d.canceled)
    active_del = sum(1 for d in deliveries.values() if not d.completed and not d.canceled)
    st.sidebar.markdown("### 📦 Delivery Stats")
    st.sidebar.markdown(f"**Total:** {total_del}")
    st.sidebar.markdown(f"**Delivered:** {delivered}")
    st.sidebar.markdown(f"**Canceled:** {canceled_del}")
    st.sidebar.markdown(f"**Active:** {active_del}")
    st.sidebar.markdown("---")

    algo_counts = {'GA':0,'HC':0,'ACO':0}
    for v in vehicles:
        if v.best_algo in algo_counts:
            algo_counts[v.best_algo] += 1
    st.sidebar.markdown("### ⚙️ Algorithms")
    st.sidebar.write("**Algorithm distribution**")
    st.sidebar.bar_chart(pd.Series(algo_counts))
    st.sidebar.markdown("---")
    
    # --- Vehicle legend grouped by warehouse ---
    st.sidebar.markdown("### 🚛 Vehicle Colors")
    st.sidebar.write("**Vehicle Colors**")
    for w in warehouses:
        st.sidebar.markdown(f"**Warehouse {w.id}:**")
        for v in [veh for veh in vehicles if veh.warehouse_id == w.id]:
            st.sidebar.markdown(
                f"&nbsp;&nbsp;<span style='color:{vehicle_colors[v.id]};'>■</span> {v.id}",
                unsafe_allow_html=True
            )
    st.sidebar.markdown("---")

    # --- Map ---
    mean_lat = np.mean([w.lat for w in warehouses])
    mean_lon = np.mean([w.lon for w in warehouses])
    m = folium.Map(location=[mean_lat, mean_lon], zoom_start=12)

    # Warehouses (blue homes)
    for w in warehouses:
        folium.Marker(
            [w.lat, w.lon],
            icon=folium.Icon(color='green', icon='home'),
            tooltip=f"Warehouse {w.id}"
        ).add_to(m)

    # Deliveries (red urgent / blue normal / gray canceled)
    for d in deliveries.values():
        if d.canceled:
            color = 'gray'
            icon_type = 'remove'
            status = "CANCELED"
        else:
            color = 'red' if d.urgent else 'blue'
            icon_type = 'shopping-cart'
            status = "Active" if not d.completed else "Delivered"
    
        folium.Marker(
            [d.lat, d.lon],
            icon=folium.Icon(color=color, icon=icon_type),
            tooltip=f"Delivery {d.id} ({d.category}) | WH {d.warehouse_id} | V {d.assigned_vehicle_id} | TW {d.time_window} | {status}"
        ).add_to(m)
    st.sidebar.write("### 📍 Map Colors")
    st.sidebar.markdown("🟢 Warehouse")
    st.sidebar.markdown("🔴 Urgent")
    st.sidebar.markdown("🔵 Normal")
    st.sidebar.markdown("⚪ Gray = Canceled")
    st.sidebar.markdown("---")


    # Vehicle routes
    for v in vehicles:
        if v.route:
            coords = [
                (G.nodes[n]['y'], G.nodes[n]['x'])
                for n in v.route if 'y' in G.nodes[n] and 'x' in G.nodes[n]
            ]
            if len(coords) >= 2:
                folium.PolyLine(
                    coords,
                    color=vehicle_colors[v.id],   # unique color per vehicle
                    weight=3,
                    tooltip=f"Vehicle {v.id} ({v.best_algo}) | Deliveries {v.assigned_deliveries}"
                ).add_to(m)

    st_folium(m, width=950, height=600)

    # --- Vehicle routes in text (detailed path) ---
    st.subheader("Vehicle Routes & Algorithms")
    for v in vehicles:
        if v.route:
            path_desc = []
            for d_id in v.assigned_deliveries:
                d = deliveries[d_id]
                if not d.canceled:
                    path_desc.append(f"Delivery {d.id} ({d.category})")
            if path_desc:
                st.text(
                    f"WH{v.warehouse_id} -> " +
                    " -> ".join(path_desc) +
                    f" -> WH{v.warehouse_id}   ({v.id}, {v.best_algo})"
                )
            else:
                st.text(f"WH{v.warehouse_id} -> WH{v.warehouse_id}   ({v.id}, {v.best_algo})")


    # --- Metrics ---
    st.sidebar.markdown("### 📊 Metrics")
    route_lengths = [route_distance(G, v.route) for v in vehicles if v.route]
    avg_distance = float(np.mean(route_lengths)) if route_lengths else 0.0
    st.sidebar.metric("Avg Route Distance (s)", f"{avg_distance:.1f}")
    total_del = len(deliveries)
    active_del = sum(1 for d in deliveries.values() if not d.canceled)
    pct_active = (100 * active_del / total_del) if total_del > 0 else 0.0
    st.sidebar.metric("% Still Active (not canceled)", f"{pct_active:.1f}%")
    
    on_time = 0
    for v in vehicles:
        if not v.route:
            continue
        cumulative_time = 0
        for i in range(len(v.route) - 1):
            cumulative_time += route_distance(G, [v.route[i], v.route[i+1]])
            # Check deliveries
            for d_id in v.assigned_deliveries:
                d = deliveries[d_id]
                if not d.canceled and is_delivery_reached(v.route[i+1], d.node, G):
                    if cumulative_time <= d.time_window[1] * 60:
                        on_time += 1
    if total_del > 0:
        st.sidebar.metric("% On-Time Deliveries", f"{(100 * on_time / total_del):.1f}%")


def get_environment_factors(warehouses):
    """Fetch traffic & weather factors once per warehouse location."""
    factors = {}
    for w in warehouses:
        traffic_factor = fetch_traffic_from_tomtom(w.lat, w.lon)
        weather_factor = fetch_weather_from_openweather(w.lat, w.lon)
        factors[w.id] = (traffic_factor, weather_factor)
    return factors

# ----------------------------
# Streamlit app
# ----------------------------

def main():
    st.set_page_config(layout='wide')
    st.sidebar.title("Simulation Controls")

    if "last_result" not in st.session_state:
        st.session_state.last_result = None

    use_osm = st.sidebar.checkbox("Use OSMnx (if installed)", value=False)
    place_name = st.sidebar.text_input("Place name (for OSM)", value="Pune, India")
    nx_size = st.sidebar.slider("Synthetic grid size", 10, 60, 30)
    seed = st.sidebar.number_input("Random seed (0 = fully random)", value=0, step=1, min_value=0)

    # --- Run simulation ---
    if st.sidebar.button("Run full simulation"):
        run_seed = seed if seed and seed > 0 else None
        with st.spinner("Running simulation and optimizing routes..."):
            st.session_state.last_result = run_full_pipeline(use_osm, place_name, nx_size, run_seed)

    # --- Show dashboard ---
    if st.session_state.last_result:
        G, warehouses, vehicles, deliveries = st.session_state.last_result
        render_dashboard(G, warehouses, vehicles, deliveries)
    else:
        st.info("Configure options and click 'Run full simulation'")


if __name__=='__main__':
    main()