
3. Ant Colony Optimization


import math
import random


def euclidean_distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def calculate_distance(route, dist_matrix):
    total = 0.0
    for i in range(len(route) - 1):
        total += dist_matrix[route[i]][route[i + 1]]
    return total


def aco_tsp(cities, num_ants=15, alpha=1.0, beta=2.0, rho=0.5, init_pheromone=1.0, max_iterations=60):
    n = len(cities)
    dist_matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                dist_matrix[i][j] = euclidean_distance(cities[i], cities[j])

    pheromone = [[init_pheromone] * n for _ in range(n)]
    best_route = None
    best_distance = math.inf

    for _ in range(max_iterations):
        all_routes = []
        for _ in range(num_ants):
            start_city = random.randrange(n)
            route = [start_city]
            unvisited = set(range(n)) - {start_city}

            while unvisited:
                current = route[-1]
                weights = []
                candidates = list(unvisited)
                for city in candidates:
                    d = dist_matrix[current][city]
                    heuristic = 1.0 / d if d > 0 else 1e6
                    prob = (pheromone[current][city] ** alpha) * (heuristic ** beta)
                    weights.append(prob)

                total_prob = sum(weights)
                if total_prob == 0:
                    next_city = random.choice(candidates)
                else:
                    r = random.uniform(0, total_prob)
                    acc = 0.0
                    next_city = candidates[-1]
                    for city, w in zip(candidates, weights):
                        acc += w
                        if acc >= r:
                            next_city = city
                            break

                route.append(next_city)
                unvisited.remove(next_city)

            route.append(route[0])
            distance = calculate_distance(route, dist_matrix)
            all_routes.append((route, distance))

            if distance < best_distance:
                best_distance = distance
                best_route = route[:]

        for i in range(n):
            for j in range(n):
                pheromone[i][j] *= (1.0 - rho)

        for route, distance in all_routes:
            deposit = 1.0 / distance if distance > 0 else 1.0
            for i in range(len(route) - 1):
                u, v = route[i], route[i + 1]
                pheromone[u][v] += deposit
                pheromone[v][u] += deposit

    return best_route, best_distance


if __name__ == "__main__":
    random.seed(42)
    city_coords = [(0, 0), (2, 4), (5, 2), (6, 6), (8, 3), (3, 7)]
    route, dist = aco_tsp(city_coords)
    print("Best route:", route)
    print("Best distance:", round(dist, 4))
