
4. Cuckoo Search
\

import math
import random


def evaluate_fitness(x):
    return sum((val - 2.0) ** 2 for val in x)


def levy_flight(dim, scale=0.1):
    beta = 1.5
    sigma_u = (
        math.gamma(1 + beta)
        * math.sin(math.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2)))
    ) ** (1 / beta)
    step = []
    for _ in range(dim):
        u = random.gauss(0, sigma_u)
        v = random.gauss(0, 1.0)
        s = u / (abs(v) ** (1 / beta))
        step.append(scale * s)
    return step


def cuckoo_search(dim=2, num_nests=20, pa=0.25, max_iterations=80, bounds=(-10.0, 10.0)):
    low, high = bounds
    nests = [[random.uniform(low, high) for _ in range(dim)] for _ in range(num_nests)]
    fitness = [evaluate_fitness(n) for n in nests]

    best_idx = min(range(num_nests), key=lambda i: fitness[i])
    best_nest = nests[best_idx][:]
    best_fitness = fitness[best_idx]

    for _ in range(max_iterations):
        idx = random.randrange(num_nests)
        step = levy_flight(dim, scale=0.05)
        new_nest = [
            max(low, min(high, nests[idx][d] + step[d] * (nests[idx][d] - best_nest[d] + 1e-6)))
            for d in range(dim)
        ]
        new_fit = evaluate_fitness(new_nest)
        rand_idx = random.randrange(num_nests)
        if new_fit < fitness[rand_idx]:
            nests[rand_idx] = new_nest
            fitness[rand_idx] = new_fit

        abandon_count = max(1, int(pa * num_nests))
        worst_indices = sorted(range(num_nests), key=lambda i: fitness[i], reverse=True)[:abandon_count]
        for w_idx in worst_indices:
            nests[w_idx] = [random.uniform(low, high) for _ in range(dim)]
            fitness[w_idx] = evaluate_fitness(nests[w_idx])

        cur_best_idx = min(range(num_nests), key=lambda i: fitness[i])
        if fitness[cur_best_idx] < best_fitness:
            best_fitness = fitness[cur_best_idx]
            best_nest = nests[cur_best_idx][:]

    return best_nest, best_fitness


if __name__ == "__main__":
    random.seed(42)
    best_pos, best_val = cuckoo_search()
    print("Best position:", [round(v, 4) for v in best_pos])
    print("Best fitness:", round(best_val, 4))
