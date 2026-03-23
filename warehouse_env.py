import numpy as np

class WarehouseEnvironment:
    v_actions = ["1pass", "top", "bottom", "gap"]
    h_actions = ["11", "20", "02", "22"]

    v_transitions = {
        "UU1C": {"1pass": "EE1C", "top": "UU1C", "bottom": "UU1C", "gap": "UU1C"},
        "E01C": {"1pass": "UU1C", "top": "E01C", "bottom": "EE2C", "gap": "EE2C"},
        "0E1C": {"1pass": "UU1C", "top": "EE2C", "bottom": "0E1C", "gap": "EE2C"},
        "EE1C": {"1pass": "UU1C", "top": "EE1C", "bottom": "EE1C", "gap": "EE1C"},
        "EE2C": {"1pass": "UU1C", "top": "EE2C", "bottom": "EE2C", "gap": "EE2C"},
        "000C": {"1pass": "UU1C", "top": "E01C", "bottom": "0E1C", "gap": "EE2C"},
    }

    h_transitions = {
        "UU1C": {"11": "UU1C", "20": "", "02": "", "22": ""},
        "E01C": {"11": "", "20": "E01C", "02": "", "22": "EE2C"},
        "0E1C": {"11": "", "20": "", "02": "0E1C", "22": "EE2C"},
        "EE1C": {"11": "", "20": "E01C", "02": "0E1C", "22": "EE1C"},
        "EE2C": {"11": "", "20": "", "02": "", "22": "EE2C"},
        "000C": {"11": "", "20": "", "02": "", "22": ""},
    }

    def __init__(self, parsed_data):
        self.data = parsed_data

        self.optimal_length = int(self.data["OPTIMAL_LENGTH"])
        self.num_aisles = int(self.data["NUM_AISLES"])
        self.num_cells = int(self.data["NUM_CELLS"])
        self.aisle_to_aisle = int(self.data["DISTANCE_AISLE_TO_AISLE"])
        self.cell_to_cell = int(self.data["DISTANCE_CELL_TO_CELL"])

        self.sku = self.data["SKU_SECTION"]          # list[dict]
        raw_order = self.data["ORDER_SECTION"]       # list[int] OR list[dict]

        # --- robust order id extraction ---
        if len(raw_order) > 0 and isinstance(raw_order[0], dict):
            self.order_ids = [int(o["ID"]) for o in raw_order]
        else:
            self.order_ids = [int(o) for o in raw_order]

        self.vocab_size = len(self.order_ids)

        # Map article IDs -> compact indices 0..vocab_size-1
        self.id_to_idx = {aid: i for i, aid in enumerate(self.order_ids)}
        order_set = set(self.order_ids)

        # only SKUs belonging to the order
        self.sku_order = [s for s in self.sku if int(s["ID"]) in order_set]

        # --- NEW: positions per article for scattered storage selection ---
        self.positions_by_article = {aid: [] for aid in self.order_ids}
        for s in self.sku_order:
            aid = int(s["ID"])
            self.positions_by_article[aid].append((int(s["AISLE"]), int(s["CELL"])))

        # keep legacy name if you still use it elsewhere
        if not self.order_ids:
            raise ValueError(f"WarehouseEnvironment: ORDER_SECTION is empty in instance.")
        self.order = self.order_ids

        # initial aisle/cell lists (based on order SKUs)
        self.x_coord_list = sorted(list(set(item["AISLE"] for item in self.sku_order)))
        self.y_coords_list = [
            [item["CELL"] for item in self.sku_order if item["AISLE"] == aisle]
            for aisle in self.x_coord_list
        ]

    def get_pick_sequence(self):
        """
        (num_items, num_aisles, num_cells) with 1 for feasible positions.
        """
        flags = np.zeros((self.vocab_size, self.num_aisles, self.num_cells), dtype=np.float32)

        for item in self.sku_order:
            idx = self.id_to_idx[item["ID"]]    # compact index
            flags[idx, item["AISLE"], item["CELL"]] = 1.0

        return flags


def update_env_state(env: WarehouseEnvironment, flags_np: np.ndarray):
    """
    Updates env.x_coord_list and env.y_coords_list in-place based on flags_np.

    Args:
        env: WarehouseEnvironment instance to update.
        flags_np: (num_aisles, num_cells) float array — 1.0 marks selected positions.

    Note:
        Modifies env in-place. Save and restore x_coord_list/y_coords_list
        if the original state is needed after this call.
    """
    if flags_np.size == 0:
        env.x_coord_list = []
        env.y_coords_list = []
        return

    env.x_coord_list = sorted(list(np.where(np.sum(flags_np, axis=1) > 0)[0]))
    env.y_coords_list = []
    for aisle_idx in env.x_coord_list:
        y_coords = np.where(flags_np[aisle_idx] == 1.0)[0].tolist()
        env.y_coords_list.append(y_coords)
