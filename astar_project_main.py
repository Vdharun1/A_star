# astar_project_main.py - Unified A* Implementation

import time
import random
import heapq
import math

# --- 1. Node Class and Graph Structure (From FILE_1.py) ---

class Node:
    def __init__(self, x, y, weight=1):
        """Initializes a node with coordinates and travel cost."""
        self.x = x
        self.y = y
        self.cost_to_enter = weight  # Cost to move INTO this cell
        
        # A* Specific Scores
        self.g = float('inf')  
        self.h = 0             
        self.f = float('inf')  
        self.parent = None     
        
    def __lt__(self, other):
        # Comparison based on f-score, then g-score (for tie-breaking)
        if self.f != other.f:
            return self.f < other.f
        return self.g > other.g 

    def __eq__(self, other):
        return self.x == other.x and self.y == other.y

    def __hash__(self):
        return hash((self.x, self.y))

def get_neighbors(grid, node, allow_diagonals=True):
    """Generates valid, non-obstacle neighbors for a given node."""
    neighbors = []
    moves = [(0, 1), (0, -1), (1, 0), (-1, 0)]
    
    if allow_diagonals:
        moves += [(1, 1), (1, -1), (-1, 1), (-1, -1)]

    rows = len(grid)
    cols = len(grid[0])
    
    for dx, dy in moves:
        nx, ny = node.x + dx, node.y + dy
        
        if 0 <= nx < rows and 0 <= ny < cols:
            neighbor_node = grid[nx][ny]
            
            if neighbor_node.cost_to_enter > 0: # Check for obstacles
                neighbors.append(neighbor_node)
                
    return neighbors

# --- 2. Heuristic Functions (From FILE_2.py) ---

def dist(node1, node2):
    """Helper to calculate the absolute coordinate distances."""
    return abs(node1.x - node2.x), abs(node1.y - node2.y)

def heuristic_manhattan(current, goal):
    """Admissible heuristic for 4-way movement."""
    dx, dy = dist(current, goal)
    return dx + dy

def heuristic_euclidean(current, goal):
    """Admissible heuristic for free movement (straight-line distance)."""
    dx, dy = dist(current, goal)
    return math.sqrt(dx**2 + dy**2)

def heuristic_chebyshev(current, goal):
    """Admissible heuristic for 8-way movement."""
    dx, dy = dist(current, goal)
    return max(dx, dy)

# --- 3. A* Search Implementation (From FILE_3.py) ---

def reconstruct_path(current_node):
    path = []
    while current_node is not None:
        path.append((current_node.x, current_node.y))
        current_node = current_node.parent
    return path[::-1] 

def a_star_search(grid, start_node, goal_node, heuristic_function):
    """Performs the core A* search."""
    start_time = time.time()
    nodes_expanded = 0
    
    start_node.g = 0
    start_node.h = heuristic_function(start_node, goal_node)
    start_node.f = start_node.g + start_node.h
    
    open_set = [(start_node.f, start_node)]
    
    while open_set:
        f_score, current_node = heapq.heappop(open_set)
        
        if f_score > current_node.f:
            continue
            
        if current_node == goal_node:
            exec_time = time.time() - start_time
            return True, nodes_expanded, exec_time, reconstruct_path(current_node)

        nodes_expanded += 1
        
        for neighbor in get_neighbors(grid, current_node):
            
            cost_to_move = neighbor.cost_to_enter 
            tentative_g_score = current_node.g + cost_to_move
            
            if tentative_g_score < neighbor.g:
                neighbor.parent = current_node
                neighbor.g = tentative_g_score
                neighbor.h = heuristic_function(neighbor, goal_node)
                neighbor.f = neighbor.g + neighbor.h
                
                heapq.heappush(open_set, (neighbor.f, neighbor))

    exec_time = time.time() - start_time
    return False, nodes_expanded, exec_time, [] 

# --- 4. Test Map Generation and Benchmarking ---

def generate_map(size, obstacle_density, max_weight):
    """Creates a standardized test map with varying densities and weights."""
    grid = []
    for x in range(size):
        row = []
        for y in range(size):
            weight = 1 
            
            if random.random() < obstacle_density:
                weight = -1 # Unpassable obstacle
            elif random.random() < 0.2: 
                weight = random.randint(2, max_weight)
                
            row.append(Node(x, y, weight))
        grid.append(row)
        
    grid[0][0].cost_to_enter = 1
    grid[size-1][size-1].cost_to_enter = 1
    
    return grid, grid[0][0], grid[size-1][size-1]

if __name__ == "__main__":
    
    HEURISTICS = {
        "Manhattan": heuristic_manhattan,
        "Euclidean": heuristic_euclidean,
        "Chebyshev": heuristic_chebyshev
    }
    
    TEST_CONFIGS = {
        "Sparse_Light": (20, 0.1, 2),    # Size, Density (10%), Max Weight (2)
        "Dense_Heavy":  (20, 0.3, 5),    # Size, Density (30%), Max Weight (5)
    }

    results = []

    print("--- Starting A* Benchmarking ---")

    for config_name, (size, density, max_weight) in TEST_CONFIGS.items():
        print(f"\nTesting Config: {config_name}")
        
        for heuristic_name, h_func in HEURISTICS.items():
            
            # 1. Regenerate Map (or use a deepcopy) for each run to ensure freshness
            grid, start, goal = generate_map(size, density, max_weight)
            
            # 2. Run the search
            found, expanded, exec_time, path = a_star_search(grid, start, goal, h_func)
            
            # 3. Log results
            result = {
                "Config": config_name,
                "Heuristic": heuristic_name,
                "Path Found": found,
                "Nodes Expanded": expanded,
                "Execution Time (s)": exec_time,
                "Path Length": len(path) if found else 0
            }
            results.append(result)
            print(f"  {heuristic_name}: Found={found}, Expanded={expanded}, Time={exec_time:.4f}s")
    
    print("\n--- Benchmarking Complete ---")
    # You can now print the 'results' list for the final report analysis.
