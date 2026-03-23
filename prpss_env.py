from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch

from parser_mainz import parse_benchmark_instance
from warehouse_env import WarehouseEnvironment


@dataclass
class ResetState:
    """Compatibility hook for model.pre_forward(reset_state)."""
    pass


@dataclass
class StepState:
    """
    State consumed by the model.

    flags:
      (B, K, num_cells) float tensor for the CURRENT aisle (0/1 flags over cells).
    legal_mask:
      (B, K, 16) bool tensor for legal actions in current state.
    """
    flags: torch.Tensor
    legal_mask: torch.Tensor


class PRPSSEnv:
    """
    POMO-style environment wrapper for PRP-SS.

    Core idea:
      - We do NOT let the model choose pick locations (scattered storage).
      - Instead, we sample ONE location per article, group by aisle, and then the model
        chooses aisle-internal actions (16 discrete actions) aisle-by-aisle.

    Two variants for scattered-storage sampling:
      - freeze_storage=True  (recommended POMO): one sampled storage assignment per instance b,
        copied to all K rollouts -> rollouts differ ONLY by actions.
      - freeze_storage=False: each rollout k samples its own storage assignment -> rollouts differ by
        (storage assignment + actions), often higher variance.

    Tour principle:
      Depot -> visit aisles in sorted order -> Depot (return to depot enforced on final aisle).
    """

    def __init__(
        self,
        data_paths: List[str],
        pomo_size: int,
        device: torch.device,
        build_legal_mask_fn: Callable,
        calculate_cost_fn: Callable,
        warehouse_cls=WarehouseEnvironment,
        seed: int = 1234,
        freeze_storage: bool = True,
        debug: bool = False,
    ):
        self.data_paths = list(data_paths)
        self.pomo_size = int(pomo_size)
        self.device = device

        self.build_legal_mask_fn = build_legal_mask_fn
        self.calculate_cost_fn = calculate_cost_fn
        self.warehouse_cls = warehouse_cls

        self.freeze_storage = bool(freeze_storage)
        self.debug = bool(debug)

        self.rng = random.Random(seed)

        # set by load_problems/reset
        self.batch_size: int = 0
        self.envs: List[WarehouseEnvironment] = []
        self.num_cells: int = 0

        # rollout buffers
        self._step_idx: Optional[torch.Tensor] = None          # (B,K)
        self._current_state: Optional[List[List[str]]] = None  # [B][K]
        self._cost_accum: Optional[torch.Tensor] = None        # (B,K)

        # rollout-specific selected aisles and y_coords
        # _aisles_bk[b][k] -> List[int]
        # _ycoords_bk[b][k] -> List[List[int]]  aligned with aisles list
        self._aisles_bk: Optional[List[List[List[int]]]] = None
        self._ycoords_bk: Optional[List[List[List[List[int]]]]] = None

    def load_problems(self, batch_size: int) -> None:
        """Sample batch_size instances (with replacement) and build WarehouseEnvironment objects."""
        if not self.data_paths:
            raise ValueError("PRPSSEnv: data_paths is empty.")

        self.batch_size = int(batch_size)
        chosen = [self.rng.choice(self.data_paths) for _ in range(self.batch_size)]

        self.envs = []
        for p in chosen:
            df = parse_benchmark_instance(p)
            row = df.iloc[0].to_dict()  # plain dict
            self.envs.append(self.warehouse_cls(row))

        self.num_cells = int(self.envs[0].num_cells)

    def reset(self) -> Tuple[ResetState, None, None]:
        """
        Initialize rollout buffers + (optionally frozen) scattered-storage selection.
        """
        
        B, K = self.batch_size, self.pomo_size

        self._step_idx = torch.zeros((B, K), dtype=torch.long, device=self.device)
        self._current_state = [["000C" for _ in range(K)] for _ in range(B)]
        self._cost_accum = torch.zeros((B, K), dtype=torch.float32, device=self.device)

        self._aisles_bk = [[[] for _ in range(K)] for _ in range(B)]
        self._ycoords_bk = [[[] for _ in range(K)] for _ in range(B)]

        for b in range(B):
            env = self.envs[b]

            if not hasattr(env, "order_ids") or not hasattr(env, "positions_by_article"):
                raise RuntimeError(
                    "WarehouseEnvironment must expose 'order_ids' and 'positions_by_article'."
                )

            if self.freeze_storage:
                # sample ONCE per instance b and copy to all K
                aisles, ylist = self._sample_and_group(env)
                for k in range(K):
                    self._aisles_bk[b][k] = aisles
                    self._ycoords_bk[b][k] = ylist
            else:
                # sample separately per rollout k
                for k in range(K):
                    aisles, ylist = self._sample_and_group(env)
                    self._aisles_bk[b][k] = aisles
                    self._ycoords_bk[b][k] = ylist

        return ResetState(), None, None

    def pre_step(self) -> Tuple[StepState, torch.Tensor, bool]:
        state = self._build_step_state()
        reward = torch.zeros((self.batch_size, self.pomo_size), device=self.device)
        done = self._is_done()
        return state, reward, done

    def step(self, selected: torch.Tensor) -> Tuple[StepState, torch.Tensor, bool]:
        if self._step_idx is None or self._current_state is None or self._cost_accum is None:
            raise RuntimeError("PRPSSEnv.step called before reset/pre_step.")
        if self._aisles_bk is None or self._ycoords_bk is None:
            raise RuntimeError("PRPSSEnv: internal picks not initialized.")

        B, K = self.batch_size, self.pomo_size
        selected = selected.to(self.device)

        for b in range(B):
            env = self.envs[b]
            depot_aisle = int(env.data.get("DEPOT_AISLE", 0))

            for k in range(K):
                aisles = self._aisles_bk[b][k]
                ylists = self._ycoords_bk[b][k]
                num_steps = len(aisles)
                if num_steps == 0:
                    continue

                t = int(self._step_idx[b, k].item())
                if t >= num_steps:
                    continue

                x_i = int(aisles[t])
                y_coords = ylists[t]
                final_aisle = (t == num_steps - 1)

                # decode action index -> (v_action, h_action)
                a = int(selected[b, k].item())
                v_action = env.v_actions[a // 4]
                h_action = env.h_actions[a % 4]

                # next aisle (final aisle must return to depot)
                x_next = depot_aisle if final_aisle else int(aisles[t + 1])

                cost = self.calculate_cost_fn(
                    v_action=v_action,
                    h_action=h_action,
                    y_coords=y_coords,
                    x_next=x_next,
                    x_i=x_i,
                    num_cells=env.num_cells,
                    aisle_to_aisle=env.aisle_to_aisle,
                )

                self._cost_accum[b, k] += float(cost)

                # update discrete state machine
                curr_state = self._current_state[b][k]
                next_v = env.v_transitions.get(curr_state, {}).get(v_action, "")
                next_s = env.h_transitions.get(next_v, {}).get(h_action, "")
                if next_s:
                    self._current_state[b][k] = next_s

                self._step_idx[b, k] += 1

        done = self._is_done()
        if done:
            reward = -self._cost_accum.clone()
            next_state = self._build_terminal_state()
        else:
            reward = torch.zeros((B, K), device=self.device)
            next_state = self._build_step_state()

        return next_state, reward, done

    # Sampling helper
    def _sample_and_group(self, env: WarehouseEnvironment) -> Tuple[List[int], List[List[int]]]:
        """
        Sample exactly one location per article, then group by aisle.

        Returns:
          aisles: sorted list of aisle indices
          ylist:  list of sorted unique cell indices per aisle (aligned with aisles)
        """
        chosen_locations: List[Tuple[int, int]] = []

        for aid in env.order_ids:
            locs = env.positions_by_article.get(aid, [])
            if not locs:
                return [], []
            a, c = self.rng.choice(locs)
            chosen_locations.append((int(a), int(c)))

        aisle_map: Dict[int, List[int]] = {}
        for a, c in chosen_locations:
            if 0 <= c < env.num_cells:
                aisle_map.setdefault(a, []).append(c)

        if not aisle_map:
            return [], []

        aisles = sorted(aisle_map.keys())
        ylist = [sorted(set(aisle_map[a])) for a in aisles]
        return aisles, ylist

    # State builders / done
    def _is_done(self) -> bool:
        if self._step_idx is None or self._aisles_bk is None:
            return True

        B, K = self.batch_size, self.pomo_size
        for b in range(B):
            for k in range(K):
                num_steps = len(self._aisles_bk[b][k])
                if num_steps == 0:
                    continue
                if int(self._step_idx[b, k].item()) < num_steps:
                    return False
        return True

    def _build_terminal_state(self) -> StepState:
        B, K = self.batch_size, self.pomo_size
        flags = torch.zeros((B, K, self.num_cells), dtype=torch.float32, device=self.device)
        legal = torch.zeros((B, K, 16), dtype=torch.bool, device=self.device)
        return StepState(flags=flags, legal_mask=legal)

    def _build_step_state(self) -> StepState:
        if self._step_idx is None or self._current_state is None:
            raise RuntimeError("_build_step_state called before reset.")
        if self._aisles_bk is None or self._ycoords_bk is None:
            raise RuntimeError("_build_step_state: picks not initialized.")

        B, K = self.batch_size, self.pomo_size
        flags = torch.zeros((B, K, self.num_cells), dtype=torch.float32, device=self.device)
        legal = torch.zeros((B, K, 16), dtype=torch.bool, device=self.device)

        for b in range(B):
            env = self.envs[b]

            for k in range(K):
                aisles = self._aisles_bk[b][k]
                ylists = self._ycoords_bk[b][k]
                num_steps = len(aisles)
                if num_steps == 0:
                    continue

                t = int(self._step_idx[b, k].item())
                if t >= num_steps:
                    continue

                y_coords = ylists[t]
                num_aisle_items = len(set(y_coords))
                final_aisle = (t == num_steps - 1)
                second_last = (t == num_steps - 2) if num_steps >= 2 else False

                # flags for this aisle
                aisle_flags = torch.zeros((self.num_cells), dtype=torch.float32, device=self.device)
                for c in y_coords:
                    if 0 <= int(c) < self.num_cells:
                        aisle_flags[int(c)] = 1.0
                flags[b, k] = aisle_flags

                curr_state = self._current_state[b][k]
                mask_np = self.build_legal_mask_fn(
                    current_state=curr_state,
                    num_aisle_items=num_aisle_items,
                    final_aisle=final_aisle,
                    second_to_last_aisle=second_last,
                )  # expected (1,16) numpy bool

                legal[b, k] = torch.tensor(mask_np[0], dtype=torch.bool, device=self.device)

                if self.debug and b == 0 and k == 0:
                    print(
                        "DEBUG legal_count:",
                        int(legal[b, k].sum().item()),
                        "state:",
                        curr_state,
                        "final:",
                        final_aisle,
                        "second_last:",
                        second_last,
                    )

        return StepState(flags=flags, legal_mask=legal)

    # Metrics helper
    def get_optimal_lengths(self) -> torch.Tensor:
        vals = []
        for env in self.envs:
            try:
                vals.append(float(env.optimal_length))
            except Exception:
                vals.append(float("nan"))
        return torch.tensor(vals, dtype=torch.float32, device=self.device)
