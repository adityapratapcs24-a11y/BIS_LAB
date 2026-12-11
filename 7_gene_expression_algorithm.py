
7. Gene Expression Algorithm


import random


def express_gene(gene: str, low: float = -10.0, high: float = 10.0) -> float:
    return low + (int(gene, 2) / ((2 ** len(gene)) - 1)) * (high - low)


def objective_function(x: float) -> float:
    return (x - 3.0) ** 2 + 2.0


def mutate(gene: str, mut_rate: float) -> str:
    bits = list(gene)
    for i in range(len(bits)):
        if random.random() < mut_rate:
            bits[i] = "1" if bits[i] == "0" else "0"
    return "".join(bits)


def crossover(parent1: str, parent2: str) -> str:
    point = random.randint(1, len(parent1) - 1)
    return parent1[:point] + parent2[point:]


def run_gea(
    pop_size: int = 20,
    gene_length: int = 8,
    generations: int = 30,
    mut_rate: float = 0.2,
    seed: int = 7,
):
    random.seed(seed)

    population = [
        "".join(random.choice("01") for _ in range(gene_length))
        for _ in range(pop_size)
    ]

    best_gene = population[0]
    best_x = express_gene(best_gene)
    best_val = objective_function(best_x)

    for _ in range(generations):
        scored = sorted(population, key=lambda g: objective_function(express_gene(g)))
        candidate_gene = scored[0]
        candidate_x = express_gene(candidate_gene)
        candidate_val = objective_function(candidate_x)

        if candidate_val < best_val:
            best_gene, best_x, best_val = candidate_gene, candidate_x, candidate_val

        parents = scored[: pop_size // 2]
        next_pop = parents.copy()
        while len(next_pop) < pop_size:
            p1, p2 = random.sample(parents, 2)
            child = mutate(crossover(p1, p2), mut_rate)
            next_pop.append(child)

        population = next_pop

    return best_x, best_val


if __name__ == "__main__":
    best_x, min_fx = run_gea()
    print(f"Best x: {best_x:.4f}, Min f(x): {min_fx:.4f}")
