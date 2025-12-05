# Nearest Neighbor TSP Solver
import numpy as np
from pathlib import Path
import time
import random

DEBUG_PRINTING=False
MUNEEB_STUDENT_ID='925592716'


def load_graph(filepath : Path) -> (np.ndarray, np.ndarray):
    """
    Load a TSP graph from a file and create connectivity and distance matrices.
    
    Args:
        filepath: Path to the TSP data file
        
    Returns:
        connectivity_matrix: Binary matrix (n x n) where 1 indicates an edge exists
        distance_matrix: Distance matrix (n x n) with edge weights
    """
    with open(filepath, 'r') as f:
        n_nodes = int(f.readline().strip())

        connectivity_matrix = np.zeros((n_nodes, n_nodes), dtype=int)
        distance_matrix = np.full((n_nodes, n_nodes), np.inf, dtype=float)
        
        # skip header line
        f.readline()
        
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                # Convert to 0-indexed
                source = int(parts[0]) - 1 
                dest = int(parts[1]) - 1
                weight = float(parts[2])
                
                # Assuming undirected graph
                connectivity_matrix[source, dest] = 1
                connectivity_matrix[dest, source] = 1
                
                distance_matrix[source, dest] = weight
                distance_matrix[dest, source] = weight
    
    connectivity_matrix[np.arange(n_nodes), np.arange(n_nodes)] = 1  # No self-loops
    distance_matrix[np.arange(n_nodes), np.arange(n_nodes)] = 0.0  # Distance to self is zero (it should be inf but connectivity matrix takes care of that)

    return connectivity_matrix, distance_matrix

def nearest_neighbor_tsp_solver(dist_mat : np.ndarray, start_vertex=0):
    num_vertices = dist_mat.shape[0]
    unvisited = set(range(num_vertices))
    unvisited.remove(start_vertex)
    tour = [start_vertex]
    current_vertex = start_vertex
    total_cost = 0

    while unvisited:
        unvisited_l = list(unvisited)
        next_vertex = unvisited_l[np.argmin(dist_mat[current_vertex, unvisited_l]).item()]
        tour.append(next_vertex)
        total_cost += dist_mat[current_vertex, next_vertex]
        unvisited.remove(next_vertex)
        current_vertex = next_vertex

    # Return to starting point
    total_cost += dist_mat[current_vertex, start_vertex]
    return tour, total_cost

def two_opt_swap(best_tour, i, j):
    # from i to j and from i+1 to (j+1)%n 
    new_tour = best_tour[:i+1] + list(reversed(best_tour[i+1:j+1])) + best_tour[j+1:]
    return new_tour

def calculate_tour_cost(new_tour, distance_matrix):
    cost = 0
    for k in range(len(new_tour) - 1):
        cost += distance_matrix[new_tour[k], new_tour[k + 1]]
    cost += distance_matrix[new_tour[-1], new_tour[0]]  # Return to start
    return cost

def process_graph(filepath : Path, time_limit_seconds : int = 60, start_vertex=0):
    start_time = time.time()
    
    if DEBUG_PRINTING:
        print(f"Loading graph from {filepath}...")
    connectivity_matrix, distance_matrix = None, None
    try:
        connectivity_matrix, distance_matrix = load_graph(filepath)
        if DEBUG_PRINTING:
            n = connectivity_matrix.shape[0]
            print(f"Loaded graph with {n} vertices")
            print(f"Connectivity: {100*np.sum(connectivity_matrix)/(n**2):.2f}")
    except Exception as e:
        print(f"Error loading graph from {filepath}: {e}")
        return

    random.seed(29)
    start_vertex = random.randint(0, distance_matrix.shape[0] - 1)
    best_tour, best_cost = nearest_neighbor_tsp_solver(distance_matrix, start_vertex=start_vertex)

    if DEBUG_PRINTING:
        assert len(set(best_tour)) == len(best_tour), f'Visited nodes are not unique, thus not a valid hamiltonian circuit\n{len(set(best_tour))} != {len(best_tour)}\nMissing: {set(range(1000)) - set(best_tour)}'
        print(f"NN based TSP tour found: {best_tour}")
        print(f"Cost of the NN based TSP tour: {best_cost}")
        print("Improving tour using 2-opt optimization...")
    
    iteration = 0
    num_swaps = 0
    # Store the best move found in this entire N^2 pass
    best_delta = 0 # Look for a negative delta
    best_i, best_j = -1, -1
    n = len(best_tour)

    while True: # Keep iterating until no improving move is found
        best_delta = 0
        
        for i in range(n - 1):
            elapsed_time = time.time() - start_time
            if elapsed_time >= (time_limit_seconds - 2):
                #Time's up
                break 
            
            a = best_tour[i]
            b = best_tour[i + 1]
            for j in range(i + 2, n):
                c = best_tour[j]
                d = best_tour[ (j+1) % n]
                delta_cost = \
                    distance_matrix[a,c] + distance_matrix[b,d] \
                    - distance_matrix[a,b] - distance_matrix[c,d] 

                if delta_cost < best_delta:
                    best_delta = delta_cost
                    best_i, best_j = i, j
                
                iteration += 1

        if best_delta < 0:
            # performing the single best swap per n^2 loop
            best_tour = two_opt_swap(best_tour, best_i, best_j)
            best_cost += best_delta
            num_swaps += 1
            if DEBUG_PRINTING:
                assert len(set(best_tour)) == len(best_tour), 'Visited nodes are not unique, thus not a valid hamiltonian circuit'
                assert np.allclose(best_cost, calculate_tour_cost(best_tour, distance_matrix)), f'{(best_cost, calculate_tour_cost(best_tour, distance_matrix))}'
                print(f"Applied best swap {best_i:4d}-{best_j:4d}. Best Cost = {best_cost:.2f}. Total Iterations: {iteration:10d}. Total Swaps: {num_swaps:6d} Remaining Time: {int(time_limit_seconds - (time.time()-start_time)):3d} seconds")
        else:
            # No improving move found in the entire n^2 pass
            # So this is a local optimum.
            if DEBUG_PRINTING:
                print("2-opt search reached a local optimum. Stopping...")
            break

    if DEBUG_PRINTING:
        assert np.allclose(best_cost, calculate_tour_cost(best_tour, distance_matrix)), f'{(best_cost, calculate_tour_cost(best_tour, distance_matrix))}'
        assert len(set(best_tour)) == len(best_tour), 'Visited nodes are not unique, thus not a valid hamiltonian circuit'

    print(f"Best TSP tour found for {filepath}: {best_tour}")
    print(f"Total cost of the best tour found for {filepath}: {best_cost}")
    print(f"Tried {iteration} tours and performed {num_swaps} changes.")
    return best_tour

def main():
    output_file = f'./solution_{MUNEEB_STUDENT_ID}.txt'
    # I choose a much lower time limit of 57 seconds
    tour_e = process_graph('./TSP_1000_euclidianDistance.txt', 57, 10)
    
    # Opening with 'w' also deletes the file if it exists
    with open(output_file, 'w') as file:
        line = ', '.join(map(lambda x: str(x+1),tour_e))    # Note lambda converts from 0 indexed to 1 indexed
        file.write(line+'\n')

    tour_r = process_graph('./TSP_1000_randomDistance.txt', 57, 10)
    # Opening in append mode 'a'
    with open(output_file, 'a') as file:
        line = ', '.join(map(lambda x: str(x+1),tour_r))    # Note lambda converts from 0 indexed to 1 indexed
        file.write(line+'\n')
        
if __name__ == "__main__":
    main()