
6. Parallel Cellular Algorithm


import random


def fitness_func(x, y):
    return x ** 2 + y ** 2


def parallel_cellular_algorithm(rows=6, cols=6, iterations=50, bounds=(-5.0, 5.0)):
    low, high = bounds
    grid = [
        [[random.uniform(low, high), random.uniform(low, high)] for _ in range(cols)]
        for _ in range(rows)
    ]

    best_pos = grid[0][0][:]
    best_val = fitness_func(best_pos[0], best_pos[1])

    for _ in range(iterations):
        next_grid = [[cell[:] for cell in row] for row in grid]
        for r in range(rows):
            for c in range(cols):
                neighbors = []
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = (r + dr) % rows, (c + dc) % cols
                    neighbors.append(grid[nr][nc])
                neighbors.append(grid[r][c])

                best_neighbor = min(neighbors, key=lambda p: fitness_func(p[0], p[1]))
                cur_x, cur_y = grid[r][c]
                step = 0.35
                nx = cur_x + step * (best_neighbor[0] - cur_x) + random.uniform(-0.05, 0.05)
                ny = cur_y + step * (best_neighbor[1] - cur_y) + random.uniform(-0.05, 0.05)
                nx = max(low, min(high, nx))
                ny = max(low, min(high, ny))
                next_grid[r][c] = [nx, ny]

                val = fitness_func(nx, ny)
                if val < best_val:
                    best_val = val
                    best_pos = [nx, ny]

        grid = next_grid

    return best_pos, best_val


if __name__ == "__main__":
    random.seed(42)
    best_x, best_y = parallel_cellular_algorithm()[0]
    min_val = fitness_func(best_x, best_y)
    print(f"Best solution: x={best_x:.4f}, y={best_y:.4f}")
    print(f"Fitness: {min_val:.4f}")
