
5. Grey Wolf Optimizer


import random


def objective_function(pos):
    return sum(val ** 2 for val in pos)


def grey_wolf_optimizer(dim=2, num_wolves=20, max_iterations=60, bounds=(-10.0, 10.0)):
    low, high = bounds
    wolves = [[random.uniform(low, high) for _ in range(dim)] for _ in range(num_wolves)]
    fitness = [objective_function(w) for w in wolves]

    sorted_indices = sorted(range(num_wolves), key=lambda i: fitness[i])
    alpha_pos = wolves[sorted_indices[0]][:]
    alpha_score = fitness[sorted_indices[0]]
    beta_pos = wolves[sorted_indices[1]][:]
    beta_score = fitness[sorted_indices[1]]
    delta_pos = wolves[sorted_indices[2]][:]
    delta_score = fitness[sorted_indices[2]]

    for t in range(max_iterations):
        a = 2.0 - 2.0 * (t / max_iterations)

        for i in range(num_wolves):
            for d in range(dim):
                r1, r2 = random.random(), random.random()
                A1 = 2.0 * a * r1 - a
                C1 = 2.0 * r2
                D_alpha = abs(C1 * alpha_pos[d] - wolves[i][d])
                X1 = alpha_pos[d] - A1 * D_alpha

                r1, r2 = random.random(), random.random()
                A2 = 2.0 * a * r1 - a
                C2 = 2.0 * r2
                D_beta = abs(C2 * beta_pos[d] - wolves[i][d])
                X2 = beta_pos[d] - A2 * D_beta

                r1, r2 = random.random(), random.random()
                A3 = 2.0 * a * r1 - a
                C3 = 2.0 * r2
                D_delta = abs(C3 * delta_pos[d] - wolves[i][d])
                X3 = delta_pos[d] - A3 * D_delta

                new_coord = (X1 + X2 + X3) / 3.0
                wolves[i][d] = max(low, min(high, new_coord))

            fit = objective_function(wolves[i])
            fitness[i] = fit

            if fit < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos[:]
                beta_score, beta_pos = alpha_score, alpha_pos[:]
                alpha_score, alpha_pos = fit, wolves[i][:]
            elif fit < beta_score:
                delta_score, delta_pos = beta_score, beta_pos[:]
                beta_score, beta_pos = fit, wolves[i][:]
            elif fit < delta_score:
                delta_score, delta_pos = fit, wolves[i][:]

    return alpha_pos, alpha_score


if __name__ == "__main__":
    random.seed(42)
    best_pos, best_fit = grey_wolf_optimizer()
    print("Best position:", [round(v, 4) for v in best_pos])
    print("Best fitness:", round(best_fit, 4))
