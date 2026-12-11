
1. Genetic Algorithm


import random


def generate_population(pop_size, chrom_length):
    return [[random.randint(0, 1) for _ in range(chrom_length)] for _ in range(pop_size)]


def calculate_fitness(chromosome):
    return sum(chromosome)


def select_parent(population, fitnesses):
    total = sum(fitnesses)
    if total == 0:
        return random.choice(population)
    pick = random.uniform(0, total)
    current = 0
    for chrom, fit in zip(population, fitnesses):
        current += fit
        if current >= pick:
            return chrom
    return population[-1]


def crossover(parent1, parent2, crossover_rate):
    if random.random() < crossover_rate and len(parent1) > 1:
        point = random.randint(1, len(parent1) - 1)
        return parent1[:point] + parent2[point:], parent2[:point] + parent1[point:]
    return parent1[:], parent2[:]


def mutate(chromosome, mutation_rate):
    return [1 - bit if random.random() < mutation_rate else bit for bit in chromosome]


def genetic_algorithm(pop_size=20, chrom_length=16, generations=40, crossover_rate=0.8, mutation_rate=0.05):
    population = generate_population(pop_size, chrom_length)
    best_chrom = max(population, key=calculate_fitness)[:]
    best_fit = calculate_fitness(best_chrom)

    for _ in range(generations):
        fitnesses = [calculate_fitness(c) for c in population]
        for c, f in zip(population, fitnesses):
            if f > best_fit:
                best_fit = f
                best_chrom = c[:]

        new_population = []
        while len(new_population) < pop_size:
            p1 = select_parent(population, fitnesses)
            p2 = select_parent(population, fitnesses)
            c1, c2 = crossover(p1, p2, crossover_rate)
            new_population.append(mutate(c1, mutation_rate))
            if len(new_population) < pop_size:
                new_population.append(mutate(c2, mutation_rate))
        population = new_population

    return best_chrom, best_fit


if __name__ == "__main__":
    random.seed(42)
    best_sol, best_val = genetic_algorithm()
    print("Best solution:", "".join(map(str, best_sol)))
    print("Best fitness:", best_val)
