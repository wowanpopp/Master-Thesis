
"""
Calculate simplified routing heuristics for baseline comparison.
"""

import numpy as np

from utils import calculate_cost


def calculate_s_shape_cost(env):
    """
    Implements the S-Shape policy.
    """
    if not env.x_coord_list:
        return 0
    total_cost = 0
    num_aisles = len(env.x_coord_list)
    last_aisle = max(env.x_coord_list)

    # Cost to fully traverse each non-empty aisle
    total_cost += num_aisles * (env.num_cells + 1) * env.cell_to_cell
    # Cost to reach final aisle and return to depot
    total_cost += 2 * env.aisle_to_aisle * last_aisle

    # Additional traversal if the number of aisles is odd
    if num_aisles % 2 == 1:
        total_cost += (env.num_cells + 1) * env.cell_to_cell

    return total_cost

def calculate_return_cost(env):
    """
    Implements the Return policy.
    """
    if not env.x_coord_list:
        return 0
    total_cost = 0
    last_aisle = max(env.x_coord_list)

    # Cost to reach most top item from the bottom
    for i, _ in enumerate(env.x_coord_list):
        total_cost += 2 * (env.num_cells - min(env.y_coords_list[i])) * env.cell_to_cell

    # Cost to reach final aisle and return to depot
    total_cost += 2 * env.aisle_to_aisle * last_aisle
    
    return total_cost

def calculate_largest_gap_cost(env):
    """
    Implements the Largest Gap policy.
    """
    if not env.x_coord_list:
        return 0
    total_cost = 0
    last_aisle = max(env.x_coord_list)

    for i, _ in enumerate(env.x_coord_list):
        
        # First and last aisles are traversed completely
        if i == 0 or i == len(env.x_coord_list) - 1:
            total_cost += (env.num_cells + 1) * env.cell_to_cell
        # For aisles in between, use either top, bot or gap
        else:
            x_i = env.x_coord_list[i]
            x_next = env.x_coord_list[i+1]
            # Check if gap can be applied
            if len(env.y_coords_list[i]) > 1:
                total_cost += calculate_cost("gap", "22", env.y_coords_list[i], x_next, x_i, env.num_cells, 0)
            else: # use top or bot
                total_cost += min(calculate_cost("top", "22", env.y_coords_list[i], x_next, x_i, env.num_cells, 0), \
                                  calculate_cost("bottom", "22", env.y_coords_list[i], x_next, x_i, env.num_cells, 0))

    total_cost += 2 * env.aisle_to_aisle * last_aisle

    return total_cost


def calculate_composite_cost(env):
    """
    Implements the Composite policy.
    """
    total_cost = 0
    aisle_indices = env.x_coord_list
    y_coords_per_aisle = env.y_coords_list
    if not aisle_indices:
        return 0
        
    last_aisle = max(aisle_indices)
    intra_aisle_cost = 0

    # For each aisle, decide between an S-Shape or Return traversal.
    for i, y_coords in enumerate(y_coords_per_aisle):
        if not y_coords:
            continue
            
        farthest_pick_curr = max(y_coords)
        cost_return_intra = 2 * farthest_pick_curr * env.cell_to_cell
        cost_s_shape_intra = (env.num_cells + 1) * env.cell_to_cell

        if i == len(aisle_indices) - 1:
            use_s_shape = False
        else:
            next_y_coords = y_coords_per_aisle[i+1]
            if not next_y_coords:
                use_s_shape = False
            else:
                farthest_pick_next = max(next_y_coords)
                dist_from_back = (env.num_cells - 1) - farthest_pick_next
                dist_from_front = farthest_pick_next
                use_s_shape = dist_from_back < dist_from_front

        if use_s_shape:
            intra_aisle_cost += cost_s_shape_intra
        else:
            intra_aisle_cost += cost_return_intra

    horizontal_cost = 2 * env.aisle_to_aisle * last_aisle
    
    total_cost = intra_aisle_cost + horizontal_cost
    return total_cost


def calculate_heuristic_costs(env):
    """
    Calculates the costs for all heuristics for a given environment.
    """
    costs = {
        "S-Shape": calculate_s_shape_cost(env),
        "Return": calculate_return_cost(env),
        "Largest Gap": calculate_largest_gap_cost(env),
        "Composite": calculate_composite_cost(env)
    }
    return costs
