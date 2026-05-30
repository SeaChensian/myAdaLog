import argparse
import json
import os
import random
import re
from typing import Dict, List, Tuple

import numpy as np


EPS = 1e-12


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def parse_bit_sum_from_key(bit_config: str) -> float:
    nums = [int(x) for x in re.findall(r"\d+", bit_config)]
    if len(nums) >= 2:
        return float(nums[0] + nums[1])
    if len(nums) == 1:
        return float(nums[0])
    return 0.0


def load_latency_table(path: str) -> Dict[str, Dict[str, float]]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Support multiple formats.
    if isinstance(data, dict) and "module_results" in data and isinstance(data["module_results"], dict):
        data = data["module_results"]

    table: Dict[str, Dict[str, float]] = {}
    if not isinstance(data, dict):
        return table

    for module_name, module_info in data.items():
        if not isinstance(module_info, dict):
            continue
        table[module_name] = {}
        for bit_key, val in module_info.items():
            if isinstance(val, dict):
                latency = val.get("latency_ms", val.get("latency", val.get("lat_ms")))
            else:
                latency = val
            if latency is None:
                continue
            table[module_name][bit_key] = float(latency)
    return table


def normalize_candidates(candidates: List[dict]) -> List[dict]:
    fixed = []
    for item in candidates:
        bit_config = item.get("bit_config") or item.get("combo_key")
        if not bit_config:
            continue
        rel_l2 = float(item.get("rel_l2", 0.0))
        model_size = item.get("model_size_proxy")
        if model_size is None:
            model_size = parse_bit_sum_from_key(bit_config)

        cand = {
            "bit_config": bit_config,
            "rel_l2": rel_l2,
            "model_size_proxy": float(model_size),
        }
        if "acc1" in item:
            cand["acc1"] = float(item["acc1"])
        if "latency" in item:
            cand["latency"] = float(item["latency"])
        if "latency_ms" in item:
            cand["latency"] = float(item["latency_ms"])
        fixed.append(cand)

    fixed.sort(key=lambda x: (x["model_size_proxy"], x["rel_l2"], x["bit_config"]))
    return fixed


def load_module_pareto_results(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    module_results = data.get("module_results", {})
    modules: Dict[str, dict] = {}
    for module_name, info in module_results.items():
        cands = []
        if isinstance(info.get("pareto_front"), list) and len(info.get("pareto_front", [])) > 0:
            cands = normalize_candidates(info["pareto_front"])
        elif isinstance(info.get("results"), dict):
            cands = normalize_candidates([
                {"bit_config": bit_key, **metrics}
                for bit_key, metrics in info["results"].items()
            ])

        if len(cands) == 0:
            continue

        modules[module_name] = {
            "module_type": info.get("module_type", "Unknown"),
            "candidates": cands,
        }

    fp32_acc = None
    if isinstance(data.get("fp32_baseline"), dict) and "acc1" in data["fp32_baseline"]:
        fp32_acc = float(data["fp32_baseline"]["acc1"])

    return {
        "raw": data,
        "modules": modules,
        "fp32_acc": fp32_acc,
    }


def module_type_onehot(module_type: str) -> List[float]:
    t = module_type.lower()
    return [
        1.0 if "linear" in t else 0.0,
        1.0 if "conv" in t else 0.0,
        1.0 if "matmul" in t else 0.0,
    ]


def build_module_features(modules: Dict[str, dict]) -> Tuple[List[str], np.ndarray]:
    module_names = sorted(modules.keys())
    feats = []
    for name in module_names:
        cands = modules[name]["candidates"]
        rel = np.array([c["rel_l2"] for c in cands], dtype=np.float64)
        size = np.array([c["model_size_proxy"] for c in cands], dtype=np.float64)
        feature = [
            float(np.min(rel)),
            float(np.mean(rel)),
            float(np.std(rel)),
            float(np.min(size)),
            float(np.mean(size)),
            float(np.std(size)),
            float(len(cands)),
        ]
        feature.extend(module_type_onehot(modules[name].get("module_type", "Unknown")))
        feats.append(feature)

    X = np.asarray(feats, dtype=np.float64)
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma < EPS] = 1.0
    X = (X - mu) / sigma
    return module_names, X


def dbscan(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    n = X.shape[0]
    if n == 0:
        return np.array([], dtype=np.int64)

    labels = np.full(n, -99, dtype=np.int64)  # -99: unvisited, -1: noise
    visited = np.zeros(n, dtype=bool)
    dist = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)

    cluster_id = 0

    def region_query(i: int) -> List[int]:
        return np.where(dist[i] <= eps)[0].tolist()

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        neighbors = region_query(i)
        if len(neighbors) < min_samples:
            labels[i] = -1
            continue

        labels[i] = cluster_id
        seed_set = set(neighbors)
        seed_set.discard(i)

        while seed_set:
            j = seed_set.pop()
            if not visited[j]:
                visited[j] = True
                nbr_j = region_query(j)
                if len(nbr_j) >= min_samples:
                    seed_set.update(nbr_j)
            if labels[j] in (-1, -99):
                labels[j] = cluster_id

        cluster_id += 1

    # Turn noise points into singleton clusters so every module is assigned.
    for i in range(n):
        if labels[i] == -1:
            labels[i] = cluster_id
            cluster_id += 1

    return labels


def build_clusters(module_names: List[str], labels: np.ndarray) -> List[List[str]]:
    cluster_map: Dict[int, List[str]] = {}
    for idx, name in enumerate(module_names):
        cluster_id = int(labels[idx])
        cluster_map.setdefault(cluster_id, []).append(name)
    clusters = []
    for cluster_id in sorted(cluster_map.keys()):
        clusters.append(sorted(cluster_map[cluster_id]))
    return clusters


def dominates(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> bool:
    no_worse = np.all(a <= b + eps)
    strictly_better = np.any(a < b - eps)
    return bool(no_worse and strictly_better)


def nondominated_indices(F: List[np.ndarray]) -> List[int]:
    keep = []
    for i in range(len(F)):
        dominated_flag = False
        for j in range(len(F)):
            if i == j:
                continue
            if dominates(F[j], F[i]):
                dominated_flag = True
                break
        if not dominated_flag:
            keep.append(i)
    return keep


def tchebycheff(f: np.ndarray, w: np.ndarray, z: np.ndarray) -> float:
    w_safe = np.maximum(w, 1e-6)
    return float(np.max(w_safe * np.abs(f - z)))


def crossover_mutation(p1: np.ndarray, p2: np.ndarray, mutation_prob: float, mutation_sigma: float) -> np.ndarray:
    alpha = np.random.rand()
    child = alpha * p1 + (1.0 - alpha) * p2
    mask = np.random.rand(child.shape[0]) < mutation_prob
    if np.any(mask):
        child[mask] = child[mask] + np.random.normal(loc=0.0, scale=mutation_sigma, size=int(np.sum(mask)))
    child = np.clip(child, 0.0, 1.0)
    return child


def get_latency(module_name: str, cand: dict, latency_table: Dict[str, Dict[str, float]], latency_size_scale: float) -> float:
    if "latency" in cand:
        return float(cand["latency"])
    bit_key = cand["bit_config"]
    if module_name in latency_table and bit_key in latency_table[module_name]:
        return float(latency_table[module_name][bit_key])
    return float(cand["model_size_proxy"]) * latency_size_scale


def optimize_with_moead(
    modules: Dict[str, dict],
    clusters: List[List[str]],
    args,
    fp32_acc: float,
    latency_table: Dict[str, Dict[str, float]],
) -> Tuple[List[dict], dict]:
    num_clusters = len(clusters)
    module_order = sorted(modules.keys())

    # Decision variables: one scalar in [0,1] per cluster.
    pop_size = args.pop_size
    weights = np.random.dirichlet(np.ones(3), size=pop_size)
    corner = np.eye(3)
    for i in range(min(3, pop_size)):
        weights[i] = corner[i]

    dist_w = np.linalg.norm(weights[:, None, :] - weights[None, :, :], axis=2)
    neighbors = np.argsort(dist_w, axis=1)[:, : max(2, args.neighbor_size)]

    population = np.random.rand(pop_size, num_clusters)

    eval_cache: Dict[Tuple[Tuple[str, str], ...], Tuple[np.ndarray, dict]] = {}

    def decode_controls(controls: np.ndarray) -> Dict[str, dict]:
        alloc: Dict[str, dict] = {}
        for cluster_idx, module_names in enumerate(clusters):
            t = float(np.clip(controls[cluster_idx], 0.0, 1.0))
            for m in module_names:
                cands = modules[m]["candidates"]
                if len(cands) == 1:
                    pick = cands[0]
                else:
                    k = int(round(t * (len(cands) - 1)))
                    k = max(0, min(k, len(cands) - 1))
                    pick = cands[k]
                alloc[m] = pick
        return alloc

    def evaluate_controls(controls: np.ndarray) -> Tuple[np.ndarray, dict]:
        alloc = decode_controls(controls)
        key = tuple((m, alloc[m]["bit_config"]) for m in module_order)
        if key in eval_cache:
            return eval_cache[key]

        total_rel = 0.0
        total_size = 0.0
        total_latency = 0.0
        total_drop = 0.0
        has_acc = fp32_acc is not None

        for m in module_order:
            cand = alloc[m]
            rel = float(cand["rel_l2"])
            size = float(cand["model_size_proxy"])
            lat = get_latency(m, cand, latency_table, args.latency_size_scale)
            total_rel += rel
            total_size += size
            total_latency += lat
            if "acc1" in cand and fp32_acc is not None:
                total_drop += max(0.0, fp32_acc - float(cand["acc1"]))
            else:
                has_acc = False

        if args.accuracy_mode == "single_module_acc" and has_acc:
            acc_loss = total_drop
        else:
            acc_loss = args.acc_l2_scale * total_rel

        pred_acc = None
        if fp32_acc is not None:
            pred_acc = max(0.0, fp32_acc - acc_loss)

        obj = np.array([total_latency, total_size, acc_loss], dtype=np.float64)
        metrics = {
            "latency": float(total_latency),
            "model_size": float(total_size),
            "acc_loss": float(acc_loss),
            "predicted_acc": None if pred_acc is None else float(pred_acc),
            "total_rel_l2": float(total_rel),
            "allocation": {
                m: {
                    "bit_config": alloc[m]["bit_config"],
                    "rel_l2": float(alloc[m]["rel_l2"]),
                    "model_size_proxy": float(alloc[m]["model_size_proxy"]),
                    "latency": float(get_latency(m, alloc[m], latency_table, args.latency_size_scale)),
                }
                for m in module_order
            },
        }

        eval_cache[key] = (obj, metrics)
        return obj, metrics

    F: List[np.ndarray] = []
    metrics_list: List[dict] = []
    for i in range(pop_size):
        obj, metrics = evaluate_controls(population[i])
        F.append(obj)
        metrics_list.append(metrics)

    z = np.min(np.vstack(F), axis=0)

    for _ in range(args.generations):
        for i in range(pop_size):
            nbr = neighbors[i]
            p1, p2 = np.random.choice(nbr, size=2, replace=True)
            child = crossover_mutation(population[p1], population[p2], args.mutation_prob, args.mutation_sigma)
            f_child, m_child = evaluate_controls(child)
            z = np.minimum(z, f_child)

            for j in nbr:
                g_old = tchebycheff(F[j], weights[j], z)
                g_new = tchebycheff(f_child, weights[j], z)
                if g_new <= g_old:
                    population[j] = child
                    F[j] = f_child
                    metrics_list[j] = m_child

    # Collect unique solutions from final population.
    seen = set()
    uniq_F: List[np.ndarray] = []
    uniq_M: List[dict] = []
    uniq_ctrl: List[np.ndarray] = []

    for i in range(pop_size):
        alloc_key = tuple((m, metrics_list[i]["allocation"][m]["bit_config"]) for m in module_order)
        if alloc_key in seen:
            continue
        seen.add(alloc_key)
        uniq_F.append(F[i])
        uniq_M.append(metrics_list[i])
        uniq_ctrl.append(population[i].copy())

    nd_idx = nondominated_indices(uniq_F)

    records = []
    for idx in nd_idx:
        rec = {
            "objectives": {
                "latency": float(uniq_M[idx]["latency"]),
                "model_size": float(uniq_M[idx]["model_size"]),
                "accuracy": uniq_M[idx]["predicted_acc"],
                "acc_loss": float(uniq_M[idx]["acc_loss"]),
                "total_rel_l2": float(uniq_M[idx]["total_rel_l2"]),
            },
            "cluster_controls": {str(k): float(uniq_ctrl[idx][k]) for k in range(num_clusters)},
            "allocation": uniq_M[idx]["allocation"],
        }
        records.append(rec)

    records.sort(
        key=lambda r: (
            r["objectives"]["latency"],
            r["objectives"]["model_size"],
            1e9 if r["objectives"]["accuracy"] is None else -r["objectives"]["accuracy"],
        )
    )

    if args.max_solutions > 0:
        records = records[: args.max_solutions]

    summary = {
        "evaluations": len(eval_cache),
        "population_size": pop_size,
        "generations": args.generations,
        "nondominated_solutions": len(records),
    }

    return records, summary


def get_args_parser():
    parser = argparse.ArgumentParser("Cluster + MOEA/D Multi-objective Optimization")
    parser.add_argument(
        "--pareto-results",
        type=str,
        default="./checkpoints/mixed_precision/module_pareto_search_results.json",
        help="Path to module pareto search json",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./checkpoints/mixed_precision/cluster_moead_results.json",
        help="Output json path",
    )
    parser.add_argument("--seed", type=int, default=5)

    parser.add_argument("--dbscan-eps", type=float, default=1.25)
    parser.add_argument("--dbscan-min-samples", type=int, default=2)

    parser.add_argument("--pop-size", type=int, default=96)
    parser.add_argument("--generations", type=int, default=120)
    parser.add_argument("--neighbor-size", type=int, default=12)
    parser.add_argument("--mutation-prob", type=float, default=0.25)
    parser.add_argument("--mutation-sigma", type=float, default=0.12)

    parser.add_argument(
        "--accuracy-mode",
        type=str,
        choices=["rel_l2", "single_module_acc"],
        default="rel_l2",
        help="How to estimate global accuracy objective",
    )
    parser.add_argument(
        "--acc-l2-scale",
        type=float,
        default=20.0,
        help="Accuracy loss scale for rel_l2 proxy mode",
    )

    parser.add_argument(
        "--latency-file",
        type=str,
        default="",
        help="Optional per-module latency table json",
    )
    parser.add_argument(
        "--latency-size-scale",
        type=float,
        default=1.0,
        help="Fallback latency = model_size_proxy * latency_size_scale",
    )

    parser.add_argument("--max-solutions", type=int, default=40)
    return parser


def main(args):
    seed_all(args.seed)

    loaded = load_module_pareto_results(args.pareto_results)
    modules = loaded["modules"]
    fp32_acc = loaded["fp32_acc"]

    if len(modules) == 0:
        raise RuntimeError("No module candidate found in pareto results.")

    module_names, X = build_module_features(modules)
    labels = dbscan(X, eps=args.dbscan_eps, min_samples=args.dbscan_min_samples)
    clusters = build_clusters(module_names, labels)

    latency_table = load_latency_table(args.latency_file)

    solutions, summary = optimize_with_moead(
        modules=modules,
        clusters=clusters,
        args=args,
        fp32_acc=fp32_acc,
        latency_table=latency_table,
    )

    out = {
        "meta": {
            "pareto_results": args.pareto_results,
            "seed": args.seed,
            "num_modules": len(modules),
            "num_clusters": len(clusters),
            "dbscan": {
                "eps": args.dbscan_eps,
                "min_samples": args.dbscan_min_samples,
            },
            "moead": {
                "pop_size": args.pop_size,
                "generations": args.generations,
                "neighbor_size": args.neighbor_size,
                "mutation_prob": args.mutation_prob,
                "mutation_sigma": args.mutation_sigma,
            },
            "objective_definition": {
                "latency": "min",
                "model_size": "min",
                "accuracy": "max (optimized as acc_loss min)",
            },
            "accuracy_mode": args.accuracy_mode,
            "fp32_acc": fp32_acc,
        },
        "clusters": [
            {
                "cluster_id": i,
                "module_count": len(ms),
                "modules": ms,
            }
            for i, ms in enumerate(clusters)
        ],
        "summary": summary,
        "solutions": solutions,
    }

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Modules: {len(modules)}")
    print(f"Clusters: {len(clusters)}")
    print(f"Nondominated solutions: {len(solutions)}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    parser = get_args_parser()
    main(parser.parse_args())
