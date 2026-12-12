"""Location intelligence: learned street-risk model + safest-route planner.

* The city is a graph (nodes = junctions, edges = street segments) with per-edge attributes:
  length, crime index, street-lighting, traffic, footfall and 12-month incident history.
* A gradient-boosting regressor turns those attributes + time of day into a 0-1 edge risk.
* The planner runs Dijkstra on  length * (1 + alpha * risk)  ("safest") and compares it with the
  plain fastest route.
Data: `data/city_graph.json` is generated synthetically around Tirupati; load your own street
network + crime records with `RouteEngine.from_edges_csv(...)` or build it from OpenStreetMap
(see README).
"""
import json
import math

import joblib
import networkx as nx
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from .. import config

MODEL_PATH = config.MODEL_DIR / "route_risk_model.joblib"
ORIGIN = (13.6000, 79.3900)   # lat, lon of grid corner (Tirupati area)
STEP = 0.0030                 # ~330 m
N = 14
SERVICES = [  # nearby emergency services shown/sent in alerts "where available"
    {"type": "police", "name": "Central Police Station", "rc": (3, 4)},
    {"type": "police", "name": "Women Police Station", "rc": (9, 10)},
    {"type": "police", "name": "Traffic Police Outpost", "rc": (11, 2)},
    {"type": "hospital", "name": "Government General Hospital", "rc": (6, 7)},
    {"type": "hospital", "name": "City Care Hospital", "rc": (2, 11)},
]
FEATURES = ["crime", "lighting", "traffic", "footfall", "incidents", "hour_sin", "hour_cos", "night"]


def haversine(a, b):
    R = 6371000.0
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dphi, dl = p2 - p1, math.radians(b[1] - a[1])
    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def _time_feats(hour):
    night = 1.0 if (hour >= 20 or hour < 5) else (0.5 if hour >= 18 or hour < 6 else 0.0)
    return math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24), night


def generate_city(seed=7):
    rng = np.random.default_rng(seed)
    hotspots = [(rng.uniform(0, N - 1), rng.uniform(0, N - 1), rng.uniform(1.5, 2.8)) for _ in range(4)]
    nodes = {f"{r}_{c}": {"lat": ORIGIN[0] + r * STEP, "lon": ORIGIN[1] + c * STEP, "r": r, "c": c}
             for r in range(N) for c in range(N)}
    edges = []
    centre = (N - 1) / 2
    for r in range(N):
        for c in range(N):
            for dr, dc in ((0, 1), (1, 0)):
                r2, c2 = r + dr, c + dc
                if r2 >= N or c2 >= N or rng.random() < 0.04:
                    continue
                mr, mc = r + dr / 2, c + dc / 2
                crime = sum(h * math.exp(-((mr - hr) ** 2 + (mc - hc) ** 2) / 4.5) for hr, hc, h in hotspots) / 2.0
                crime = float(np.clip(crime + rng.normal(0, 0.06), 0, 1))
                dist_c = math.hypot(mr - centre, mc - centre) / (centre * 1.42)
                arterial = (r % 4 == 0 and dr == 0) or (c % 4 == 0 and dc == 0)
                lighting = float(np.clip(1 - 0.7 * dist_c + 0.2 * arterial + rng.normal(0, 0.12), 0.05, 1))
                traffic = float(np.clip(0.25 + 0.5 * arterial + 0.2 * (1 - dist_c) + rng.normal(0, 0.1), 0, 1))
                footfall = float(np.clip(0.6 * traffic + 0.4 * (1 - dist_c) + rng.normal(0, 0.1), 0, 1))
                incidents = int(rng.poisson(1 + 9 * crime))
                a, b = f"{r}_{c}", f"{r2}_{c2}"
                length = haversine((nodes[a]["lat"], nodes[a]["lon"]), (nodes[b]["lat"], nodes[b]["lon"]))
                edges.append(dict(u=a, v=b, length=length, crime=crime, lighting=lighting, traffic=traffic,
                                  footfall=footfall, incidents=incidents, arterial=bool(arterial)))
    services = [dict(type=s["type"], name=s["name"], **{k: nodes[f"{s['rc'][0]}_{s['rc'][1]}"][k] for k in ("lat", "lon")})
                for s in SERVICES]
    return {"nodes": nodes, "edges": edges, "services": services}


def _true_risk(crime, lighting, traffic, footfall, incidents, night, rng=None):
    nw = 0.35 + 0.65 * night
    r = 0.45 * crime + 0.25 * (1 - lighting) * nw + 0.15 * (1 - footfall) * nw + 0.15 * np.minimum(incidents / 10, 1)
    if rng is not None:
        r = r + rng.normal(0, 0.02, size=np.shape(r))
    return np.clip(r, 0, 1)


def train_risk_model(seed=0, n=8000):
    """Learns edge risk from (synthetic) historical incident records."""
    rng = np.random.default_rng(seed)
    crime, light, traf, foot = (rng.random(n) for _ in range(4))
    inc = rng.poisson(1 + 9 * crime)
    hour = rng.uniform(0, 24, n)
    tf = np.array([_time_feats(h) for h in hour])
    y = _true_risk(crime, light, traf, foot, inc, tf[:, 2], rng)
    X = np.column_stack([crime, light, traf, foot, inc, tf])
    m = GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=seed).fit(X, y)
    joblib.dump(m, MODEL_PATH)
    return m


class RouteEngine:
    def __init__(self, graph=None, model=None):
        if graph is None:
            if not config.GRAPH_PATH.exists():
                config.GRAPH_PATH.write_text(json.dumps(generate_city()))
            graph = json.loads(config.GRAPH_PATH.read_text())
        if model is None:
            try:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    model = joblib.load(MODEL_PATH)
            except Exception:  # missing, or saved by another scikit-learn version -> retrain
                model = train_risk_model()
        self.model = model
        self.nodes = graph["nodes"]
        self.edges = graph["edges"]
        self.services = graph.get("services", [])
        self.G = nx.Graph()
        for k, n in self.nodes.items():
            self.G.add_node(k, **n)
        for e in self.edges:
            self.G.add_edge(e["u"], e["v"], **e)
        self._ids = list(self.nodes)
        self._coords = np.array([[self.nodes[k]["lat"], self.nodes[k]["lon"]] for k in self._ids])
        self._edge_X = np.array([[e["crime"], e["lighting"], e["traffic"], e["footfall"], e["incidents"]] for e in self.edges])
        self._cache = {}

    # ---- risk ---------------------------------------------------------------
    def edge_risks(self, hour):
        key = round(float(hour) * 2) / 2
        if key not in self._cache:
            s, c, night = _time_feats(key)
            X = np.column_stack([self._edge_X, np.tile([s, c, night], (len(self.edges), 1))])
            self._cache[key] = np.clip(self.model.predict(X), 0, 1)
        return self._cache[key]

    def _annotate(self, hour):
        risks = self.edge_risks(hour)
        for e, r in zip(self.edges, risks):
            self.G[e["u"]][e["v"]]["risk"] = float(r)
        return risks

    def nearest_node(self, lat, lon):
        d = np.hypot(self._coords[:, 0] - lat, (self._coords[:, 1] - lon) * math.cos(math.radians(lat)))
        i = int(d.argmin())
        return self._ids[i], float(haversine((lat, lon), tuple(self._coords[i])))

    def in_coverage(self, lat, lon, margin_m=600):
        return self.nearest_node(lat, lon)[1] <= margin_m

    def risk_at(self, lat, lon, hour):
        """Context risk (0-1) of the street the user is on; 0.3 if outside the mapped area."""
        node, dist = self.nearest_node(lat, lon)
        if dist > 600:
            return 0.3
        self._annotate(hour)
        rs = [d["risk"] for _, _, d in self.G.edges(node, data=True)]
        return float(np.mean(rs)) if rs else 0.3

    def nearest_services(self, lat, lon, k=3):
        out = [dict(s, distance_m=round(haversine((lat, lon), (s["lat"], s["lon"])))) for s in self.services]
        return sorted(out, key=lambda s: s["distance_m"])[:k]

    # ---- routing ------------------------------------------------------------
    def _path_stats(self, path, hour):
        dist = dur = 0.0
        risks, dark = [], 0.0
        for a, b in zip(path[:-1], path[1:]):
            d = self.G[a][b]
            dist += d["length"]
            dur += d["length"] / 1.4 * (1 + 0.6 * d["traffic"])  # walking, crowds slow you down
            risks.append((d["risk"], d["length"]))
            dark += d["length"] * (d["lighting"] < 0.35)
        if risks:
            w = np.array([l for _, l in risks])
            r = np.array([x for x, _ in risks])
        else:
            w, r = np.array([1.0]), np.array([0.0])
        return {
            "distance_m": round(dist), "duration_min": round(dur / 60, 1),
            "avg_risk": round(float((r * w).sum() / w.sum()), 3), "max_risk": round(float(r.max()), 3),
            "poorly_lit_pct": round(100 * dark / max(dist, 1), 1),
            "coords": [[self.nodes[p]["lat"], self.nodes[p]["lon"]] for p in path],
        }

    def plan(self, start, end, hour=12.0, mode="safest"):
        """start/end = (lat, lon).  mode: safest | balanced."""
        self._annotate(hour)
        s, ds = self.nearest_node(*start)
        t, dt = self.nearest_node(*end)
        alpha = {"safest": 8.0, "balanced": 3.0}.get(mode, 8.0)
        fast = nx.shortest_path(self.G, s, t, weight=lambda u, v, d: d["length"] * (1 + 0.6 * d["traffic"]))
        safe = nx.shortest_path(self.G, s, t, weight=lambda u, v, d: d["length"] * (1 + alpha * d["risk"] ** 1.5 * 2))
        f, sa = self._path_stats(fast, hour), self._path_stats(safe, hour)
        red = 100 * (f["avg_risk"] - sa["avg_risk"]) / max(f["avg_risk"], 1e-6)
        return {"fastest": f, "safest": sa, "hour": hour, "mode": mode,
                "risk_reduction_pct": round(red, 1),
                "extra_time_min": round(sa["duration_min"] - f["duration_min"], 1),
                "snapped_start_m": round(ds), "snapped_end_m": round(dt),
                "services_near_destination": self.nearest_services(*end, k=2)}

    def risk_map(self, hour):
        risks = self.edge_risks(hour)
        out = []
        for e, r in zip(self.edges, risks):
            a, b = self.nodes[e["u"]], self.nodes[e["v"]]
            out.append({"a": [a["lat"], a["lon"]], "b": [b["lat"], b["lon"]], "risk": round(float(r), 3),
                        "lighting": round(e["lighting"], 2)})
        return out

    def bounds(self):
        la, lo = self._coords[:, 0], self._coords[:, 1]
        return {"min": [float(la.min()), float(lo.min())], "max": [float(la.max()), float(lo.max())],
                "center": [float(la.mean()), float(lo.mean())]}

    @classmethod
    def from_edges_csv(cls, nodes_csv, edges_csv):
        """nodes.csv: id,lat,lon   edges.csv: u,v,crime,lighting,traffic,footfall,incidents (length optional)"""
        import csv
        nodes = {}
        for row in csv.DictReader(open(nodes_csv)):
            nodes[row["id"]] = {"lat": float(row["lat"]), "lon": float(row["lon"])}
        edges = []
        for row in csv.DictReader(open(edges_csv)):
            a, b = nodes[row["u"]], nodes[row["v"]]
            length = float(row.get("length") or haversine((a["lat"], a["lon"]), (b["lat"], b["lon"])))
            edges.append(dict(u=row["u"], v=row["v"], length=length, arterial=False,
                              **{k: float(row[k]) for k in ("crime", "lighting", "traffic", "footfall", "incidents")}))
        return cls({"nodes": nodes, "edges": edges, "services": []})
