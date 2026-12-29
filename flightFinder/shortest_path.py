import numpy as np

"""Cheapest route between two airports (Dijkstra on a cost matrix)"""

"""
cost: square DataFrame (rows = from, columns = to, inf = no flight).
Returns (path, total_cost). path is [] and total_cost is inf if unreachable.
"""
def find_shortest_path(cost, start, end):
    if start not in cost.index or end not in cost.index:
        return [], float("inf")

    names = list(cost.index)
    matrix = cost.to_numpy()
    n = len(names)
    s, e = names.index(start), names.index(end)

    dist = np.full(n, np.inf)
    dist[s] = 0
    previous = np.full(n, -1)
    visited = np.zeros(n, dtype=bool)

    for _ in range(n):
        # pick the closest unvisited airport
        candidates = np.where(visited, np.inf, dist)
        u = int(np.argmin(candidates))
        if candidates[u] == np.inf or u == e:
            break
        visited[u] = True
        # try to improve every neighbor going through u
        new_dist = dist[u] + matrix[u]
        better = new_dist < dist
        dist[better] = new_dist[better]
        previous[better] = u

    if dist[e] == np.inf:
        return [], float("inf")

    path = [e]
    while path[-1] != s:
        path.append(int(previous[path[-1]]))
    return [names[i] for i in reversed(path)], float(dist[e])