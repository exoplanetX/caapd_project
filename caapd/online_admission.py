from __future__ import annotations

import random
from typing import Dict, List, Tuple, Any

from .data_structures import Instance, Request, PathRecord
from .pricing import exact_labeling_pricing



def sample_online_requests(instance: Instance, seed: int = 0) -> List[Request]:
    rng = random.Random(seed)
    base = instance.requests
    n = instance.params.get("num_online_requests", 0)
    sampled: List[Request] = []
    for i in range(n):
        proto = rng.choice(base)
        sampled.append(Request(
            request_id=f"online_{i}",
            origin=proto.origin,
            destination=proto.destination,
            release_time=min(instance.time_horizon - 1, proto.release_time + rng.randint(0, 5)),
            latest_arrival=min(instance.time_horizon, proto.latest_arrival + rng.randint(0, 5)),
            payload_kg=proto.payload_kg,
            battery_budget=proto.battery_budget,
            revenue=proto.revenue,
        ))
    return sampled



def evaluate_online(instance: Instance, dual_prices: Dict[Tuple[str, str, int], float], threshold: float | None = None, seed: int = 0) -> Dict[str, Any]:
    threshold = instance.params.get("online_threshold", 0.0) if threshold is None else threshold
    requests = sample_online_requests(instance, seed)
    accepted: List[PathRecord] = []
    rejected = 0
    high_congestion_rejections = 0
    for req in requests:
        rec = exact_labeling_pricing(instance, req, dual_prices, threshold=threshold)
        if rec is not None and rec.reduced_cost <= threshold:
            accepted.append(rec)
        else:
            rejected += 1
            # proxy: expensive dual regions
            if sum(dual_prices.values()) > 0:
                high_congestion_rejections += 1
    return {
        "online_arrival_rate": instance.params.get("online_arrival_rate", None),
        "num_online_requests": len(requests),
        "accepted": len(accepted),
        "rejected": rejected,
        "Admission_Rate": len(accepted) / max(1, len(requests)),
        "Rejected_High_Congestion_Ratio": high_congestion_rejections / max(1, len(requests)),
        "avg_reduced_cost_accepted": sum(p.reduced_cost for p in accepted) / max(1, len(accepted)),
    }
