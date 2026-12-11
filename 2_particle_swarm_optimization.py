
2. Particle Swarm Optimization


import random
import math


def objective_function(features):
    active = sum(features)
    accuracy = 1.0 - (abs(active - 4) / (len(features) * 2.0))
    return 0.95 * accuracy + 0.05 * (1.0 - (active / len(features)))


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def pso_feature_selection(num_features=10, num_particles=20, max_iterations=50, w=0.7, c1=1.5, c2=1.5):
    particles = [[random.randint(0, 1) for _ in range(num_features)] for _ in range(num_particles)]
    velocities = [[random.uniform(-1.0, 1.0) for _ in range(num_features)] for _ in range(num_particles)]

    pbest = [p[:] for p in particles]
    pbest_fitness = [objective_function(p) for p in pbest]

    best_idx = max(range(num_particles), key=lambda idx: pbest_fitness[idx])
    gbest = pbest[best_idx][:]
    gbest_fitness = pbest_fitness[best_idx]

    for _ in range(max_iterations):
        for i in range(num_particles):
            fitness = objective_function(particles[i])
            if fitness > pbest_fitness[i]:
                pbest_fitness[i] = fitness
                pbest[i] = particles[i][:]
                if fitness > gbest_fitness:
                    gbest_fitness = fitness
                    gbest = particles[i][:]

        for i in range(num_particles):
            for j in range(num_features):
                r1 = random.random()
                r2 = random.random()
                velocities[i][j] = (
                    w * velocities[i][j]
                    + c1 * r1 * (pbest[i][j] - particles[i][j])
                    + c2 * r2 * (gbest[j] - particles[i][j])
                )
                prob = sigmoid(velocities[i][j])
                particles[i][j] = 1 if random.random() < prob else 0

    selected = [idx for idx, val in enumerate(gbest) if val == 1]
    return selected, gbest_fitness


if __name__ == "__main__":
    random.seed(42)
    selected_features, best_score = pso_feature_selection()
    print("Selected features:", selected_features)
    print("Best fitness:", round(best_score, 4))
