"""
Utility functions

"""

import numpy as np

from warehouse_env import WarehouseEnvironment


def build_legal_mask(current_state: str, num_aisle_items: int, final_aisle: bool, second_to_last_aisle: bool) -> np.ndarray:
    """
    Constructs a boolean mask representing the set of valid actions for the current state.

    The mask filters out actions that are not permitted based on the picker’s current position and the characteristics of the aisle being processed.

    Args:

    current_state (str): The picker’s current state.
    num_aisle_items (int): The number of distinct items in the current aisle.
    final_aisle (bool): Indicates whether the current aisle is the last one in the route.
    second_to_last_aisle (bool): Indicates whether the current aisle is the second-to-last.

    Returns:

    np.ndarray: A boolean array of shape (1, 16), where True denotes a valid action.
    """
    mask = np.zeros(16, dtype=bool)

    # Determine allowed vertical actions from the current state
    allowed_v_actions = []
    for v_action, next_state in WarehouseEnvironment.v_transitions[current_state].items():
        # The 'gap' action is only allowed if there is more than one item
        if v_action == "gap" and num_aisle_items <= 1:
            continue
        # Apply constraints for the final aisle of the tour
        if final_aisle and next_state not in ["E01C", "0E1C", "EE1C"]:
            continue
        if next_state:
            allowed_v_actions.append(v_action)

    allowed_v_states = [WarehouseEnvironment.v_transitions[current_state][action] for action in allowed_v_actions]
    allowed_v_indices = [WarehouseEnvironment.v_actions.index(action) for action in allowed_v_actions]

    # For each valid vertical action, determine the allowed horizontal actions
    for i, v_idx in enumerate(allowed_v_indices):
        next_v_state = allowed_v_states[i]
        allowed_h_actions = []
        
        for h_action, next_h_state in WarehouseEnvironment.h_transitions[next_v_state].items():
            # Apply constraints for the second-to-last and final aisles
            if second_to_last_aisle and next_h_state == "EE2C":
                continue
            if final_aisle and next_h_state not in ["E01C", "0E1C", "EE1C"]:
                continue
            if next_h_state:
                allowed_h_actions.append(h_action)
        
        allowed_h_indices = [WarehouseEnvironment.h_actions.index(action) for action in allowed_h_actions]
        
        # Combine the vertical and horizontal indices to enable the corresponding action in the mask.
        for h_idx in allowed_h_indices:
            combined_action_index = v_idx * 4 + h_idx
            mask[combined_action_index] = True

    return mask[np.newaxis, :]


def largest_gap(y_coords: list[int], num_cells: int) -> int:
    """
    Determines the longest empty stretch within an aisle.

    Args:

    y_coords (list[list]): A list containing the cell coordinates for each aisle.
    num_cells (int): The total number of cells in the aisle.

    Returns:

    int: The length of the largest gap.
    """
    # Ensure unique coordinates since items have multi occupancy.
    y_coords = sorted(list(set(y_coords)))
    gaps = []
    gaps.append(y_coords[0])
    for i in range(len(y_coords) - 1):
        gaps.append(y_coords[i+1] - y_coords[i])
    gaps.append(num_cells - 1 - y_coords[-1])
    return max(gaps)


def calculate_cost(v_action: str, h_action: str, y_coords: list[int], x_next: int, x_i: int, num_cells: int, aisle_to_aisle: int) -> int:
    """
    Computes the cost associated with executing a given action within an aisle.

    Args:

    v_action (str): The vertical action performed.
    h_action (str): The horizontal action performed.
    y_coords (list[list]): A list containing the cell coordinates for each aisle.
    x_next (int): The identifier of the next aisle to visit.
    x_i (int): The identifier of the current aisle.
    num_cells (int): The total number of cells in an aisle.
    aisle_to_aisle (int): The distance between neighboring aisles.

    Returns:

    int: The computed cost for this action step.
    """
    # Calculate vertical travel cost
    v_cost = 0
    if not y_coords:
        return 0
    if y_coords:
        if v_action == "1pass":
            v_cost = num_cells + 1
        elif v_action == "top":
            v_cost = 2 * (max(y_coords) + 1)
        elif v_action == "bottom":
            v_cost = 2 * (num_cells - min(y_coords))
        elif v_action == "gap":
            v_cost = 2 * (num_cells - largest_gap(y_coords, num_cells))

    # Calculate horizontal travel cost
    h_cost = 0
    distance = aisle_to_aisle * abs(x_next - x_i)
    if h_action in ["20", "02", "11"]:
        h_cost = 2 * distance
    elif h_action == "22":
        h_cost = 4 * distance
    
    return v_cost + h_cost