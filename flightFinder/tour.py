"""Multi-stop tour: visit several airports once each and come back to the start.

This is the Traveling Salesman Problem (TSP), Two steps:
1. Between every pair of chosen stops, find the best route with Dijkstra
   (the flight network is sparse, so two stops often have no direct flight)
2. Order the stops with Nearest Neighbor, then improve the order with 2-opt
"""
import itertools

from flightfinder.shortest_path import find_shortest_path


"""Best cost and best path between each ordered pair of stops"""
def stop_to_stop_costs(score, stops):
    costs, paths = {}, {}
    for a, b in itertools.permutations(stops, 2):
        path, total = find_shortest_path(score, a, b)
        costs[(a, b)] = total
        paths[(a, b)] = path
    return costs, paths


"""Always fly to the cheapest unvisited stop, then return to start"""
def nearest_neighbor(costs, stops, start):
    order = [start]
    unvisited = set(stops) - {start}
    while unvisited:
        nxt = min(unvisited, key=lambda s: costs[(order[-1], s)])
        order.append(nxt)
        unvisited.remove(nxt)
    return order + [start]


def tour_cost(costs, order):
    return sum(costs[(a, b)] for a, b in zip(order, order[1:]))


"""Reverse pieces of the tour while that makes it cheaper (start stays fixed)"""
def two_opt(costs, order):
    best = order
    improved = True
    while improved:
        improved = False
        for i in range(1, len(best) - 2):
            for j in range(i + 1, len(best) - 1):
                candidate = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                if tour_cost(costs, candidate) < tour_cost(costs, best) - 1e-9:
                    best = candidate
                    improved = True
    return best


"""
score: square score DataFrame. stops: airports to visit (start included or not).
Returns {"order": [...stops...], "flights": [full airport path], "score": total}
or None if some stops can't reach each other
"""
def optimize_tour(score, stops, start, improve=True):
    stops = list(dict.fromkeys([start] + list(stops)))   # unique, start first
    unknown = [s for s in stops if s not in score.index]
    if unknown:
        raise ValueError(f"Unknown airports: {unknown}")

    costs, paths = stop_to_stop_costs(score, stops)
    if any(c == float("inf") for c in costs.values()):
        return None

    order = nearest_neighbor(costs, stops, start)
    if improve:
        order = two_opt(costs, order)

    # Expand each leg into the real flights (including connections)
    flights = [start]
    for a, b in zip(order, order[1:]):
        flights.extend(paths[(a, b)][1:])
    return {"order": order, "flights": flights, "score": tour_cost(costs, order)}