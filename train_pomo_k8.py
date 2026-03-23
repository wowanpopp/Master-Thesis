"""
    # With freeze_storage=True → all K rollouts use identical flags and the same legal_mask
    # → the model behaves deterministically → all K rewards are equal
    # → advantage = 0 → no learning occurs.
    # With freeze_storage=False → K different positions → different rewards
    # → POMO baseline (mean(K)) reduces positional variance → learning becomes possible.
"""

from __future__ import annotations

import os
import csv
from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR

from parser_mainz import split_benchmarks
from warehouse_env import WarehouseEnvironment
from utils import build_legal_mask, calculate_cost
from prpss_env import PRPSSEnv
from pomo_prpss_model import PRPSSModel


# CSV helpers

def write_csv_header(path: str, header: List[str]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(header)


def append_csv_row(path: str, row: List) -> None:
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


# Config

@dataclass
class EnvParams:
    data_dir: str = "data_one"
    train_ratio: float = 0.9
    pomo_size: int = 8       
    freeze_storage: bool = False    
    seed: int = 1234


@dataclass
class ModelParams:
    embedding_dim: int = 128
    head_num: int = 8
    encoder_layer_num: int = 3
    ff_hidden_dim: int = 512
    dropout: float = 0.1
    logit_clipping: float = 10.0
    eval_type: str = "softmax"


@dataclass
class OptimizerParams:
    lr: float = 1e-4
    milestones: Tuple[int,int] = (30, 40)
    gamma: float = 0.1
    weight_decay: float = 0.0


@dataclass
class TrainerParams:
    epochs: int = 50
    train_episodes_per_epoch: int = 3000
    batch_size: int = 64
    val_batches: int = 10

    entropy_beta: float = 0.01   
    max_grad_norm: float = 1.0

    use_cuda: bool = True
    cuda_device_num: int  = 0

    out_dir: str = "runs_prpss_k8"
    save_name: str = "best_model.pt"
    train_log_csv: str = "train_log.csv"
    val_log_csv: str = "val_log.csv"


# Trainer

class PRPSSTrainer_K8:

    def __init__(
        self,
        env_params: EnvParams,
        model_params: ModelParams,
        optimizer_params: OptimizerParams,
        trainer_params: TrainerParams,
    ):
        self.ep = env_params
        self.mp = model_params
        self.op = optimizer_params
        self.tp = trainer_params

        # Device
        if trainer_params.use_cuda and torch.cuda.is_available():
            torch.cuda.set_device(trainer_params.cuda_device_num)
            self.device = torch.device("cuda", trainer_params.cuda_device_num)
        else:
            self.device = torch.device("cpu")

        # Data
        train_paths, self.val_paths = split_benchmarks(
            env_params.data_dir, env_params.train_ratio)
        if not train_paths:
            raise RuntimeError(f"Keine Instanzen in '{env_params.data_dir}'")
        self.train_paths = train_paths

        # Train-Env: K=8, freeze_storage=False
        self.env = PRPSSEnv(
            data_paths = self.train_paths,
            pomo_size = env_params.pomo_size,
            device = self.device,
            build_legal_mask_fn = build_legal_mask,
            calculate_cost_fn = calculate_cost,
            warehouse_cls = WarehouseEnvironment,
            seed = env_params.seed,
            freeze_storage = env_params.freeze_storage,
        )
        self.val_env = PRPSSEnv(
            data_paths = self.val_paths,
            pomo_size = env_params.pomo_size,
            device = self.device,
            build_legal_mask_fn = build_legal_mask,
            calculate_cost_fn = calculate_cost,
            warehouse_cls = WarehouseEnvironment,
            seed = env_params.seed + 1,
            freeze_storage = env_params.freeze_storage,
        )

        # calculate num_cells 
        self.env.load_problems(1)
        self.env.reset()
        num_cells = int(self.env.num_cells)

        # Model
        self.model = PRPSSModel(
            num_cells = num_cells,
            embedding_dim = model_params.embedding_dim,
            head_num = model_params.head_num,
            encoder_layer_num = model_params.encoder_layer_num,
            ff_hidden_dim = model_params.ff_hidden_dim,
            dropout = model_params.dropout,
            logit_clipping = model_params.logit_clipping,
            eval_type = model_params.eval_type,
        ).to(self.device)

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"Device:        {self.device}")
        print(f"Train:         {len(self.train_paths)}")
        print(f"Val:           {len(self.val_paths)}")
        print(f"Model params:  {n_params:,}")
        print(f"K=8, Baseline: POMO mean(reward_0..7)")
        print(f"freeze_storage={env_params.freeze_storage}")

        # Optimizer + Scheduler
        self.optimizer = Adam(
            self.model.parameters(),
            lr = optimizer_params.lr,
            weight_decay = optimizer_params.weight_decay,
        )
        self.scheduler = MultiStepLR(
            self.optimizer,
            milestones = list(optimizer_params.milestones),
            gamma = optimizer_params.gamma,
        )

        self.best_val = float("inf")

        # Logging
        os.makedirs(trainer_params.out_dir, exist_ok=True)
        self.model_path = os.path.join(trainer_params.out_dir, trainer_params.save_name)
        self.train_log_path = os.path.join(trainer_params.out_dir, trainer_params.train_log_csv)
        self.val_log_path = os.path.join(trainer_params.out_dir, trainer_params.val_log_csv)

        write_csv_header(self.train_log_path,
                         ["epoch", "train_gap", "train_loss", "entropy"])
        write_csv_header(self.val_log_path, ["epoch", "val_gap"])

        self._print_heuristic_baselines()

    # ──────────────────────────────────────────────────────────────────
    def run(self):
        epochs = self.tp.epochs
        print(f"\nTraining K=8 POMO ({epochs} Epochen)\n")

        for epoch in range(1, epochs + 1):
            train_gap, train_loss, entropy = self._train_one_epoch()
            self.scheduler.step()

            append_csv_row(self.train_log_path,
                           [epoch, f"{train_gap:.6f}",
                            f"{train_loss:.6f}", f"{entropy:.4f}"])

            val_gap = self._validate()
            append_csv_row(self.val_log_path, [epoch, f"{val_gap:.6f}"])

            lr = self.optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch:3d}/{epochs} | lr={lr:.1e} | "
                  f"train_gap={train_gap*100:.1f}% | val_gap={val_gap*100:.1f}% | "
                  f"entropy={entropy:.3f}")

            if val_gap < self.best_val:
                self.best_val = val_gap
                torch.save({
                    "epoch":                epoch,
                    "model_state_dict":     self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_gap":              val_gap,
                }, self.model_path)

        print(f"\nFertig. Bestes val_gap: {self.best_val*100:.2f}%")

    # ──────────────────────────────────────────────────────────────────
    def _train_one_epoch(self) -> Tuple[float, float, float]:
        steps = max(1, self.tp.train_episodes_per_epoch // self.tp.batch_size)
        gap_sum = loss_sum = ent_sum = 0.0

        for _ in range(steps):
            g, l, e  = self._train_one_batch()
            gap_sum += g
            loss_sum += l
            ent_sum += e

        return gap_sum / steps, loss_sum / steps, ent_sum / steps

    # ──────────────────────────────────────────────────────────────────
    def _train_one_batch(self) -> Tuple[float, float, float]:
        self.model.train()
        self.model.params.eval_type = "softmax"

        self.env.data_paths = self.train_paths
        self.env.load_problems(self.tp.batch_size)

        reset_state, _, _ = self.env.reset()
        self.model.pre_forward(reset_state)

        prob_list: List[torch.Tensor] = []
        ent_list: List[torch.Tensor] = []

        state, _, done = self.env.pre_step()
        while not done:
            selected, prob, entropy = self.model(state)    # (B,K), (B,K), (B,K)
            state, reward, done     = self.env.step(selected)
            prob_list.append(prob)
            ent_list.append(entropy)

        # log p(τ): (B, K)
        log_prob = torch.stack(prob_list, dim=2).clamp_min(1e-12).log().sum(dim=2)

        # ── POMO Baseline ────────────────────────────────────────────
        baseline  = reward.mean(dim=1, keepdim=True)    # (B, 1)
        advantage = (reward - baseline).detach()         # (B, K)

        reinforce_loss = -(advantage * log_prob).mean()

        # Entropy regularization (optional, entropy_beta=0.0 = disabled)
        entropy_mean = torch.stack(ent_list, dim=2).mean()
        loss = reinforce_loss - self.tp.entropy_beta * entropy_mean

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.tp.max_grad_norm)
        self.optimizer.step()

        # ── train_gap: min(K) = best-of-K, consistent with val_gap ────
        # mean(K) would be ~100% constant: mean over 8 random positions
        # ≈ random baseline, independent of learning progress.
        # min(K) reflects actual learning improvement (same metric as val_gap).
        cost  = (-reward).min(dim=1).values        # (B,)
        opt   = self.env.get_optimal_lengths()     # (B,)
        valid = torch.isfinite(opt) & (opt > 0)
        gap   = ((cost[valid] - opt[valid]) / opt[valid]).mean().item() \
                if valid.any() else float("nan")

        return float(gap), float(loss.item()), float(entropy_mean.item())

    # ──────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _validate(self) -> float:
        """
        K=8 greedy Rollouts, best-of-K.
        freeze_storage=False → K verschiedene Positionen → best-of-K sinnvoll.
        """
        if not self.val_paths:
            return float("nan")

        self.model.eval()
        self.model.params.eval_type = "greedy"

        gaps = []
        for _ in range(self.tp.val_batches):
            self.val_env.data_paths = self.val_paths
            self.val_env.load_problems(self.tp.batch_size)
            self.val_env.reset()

            state, _, done = self.val_env.pre_step()
            while not done:
                selected, _, _ = self.model(state)
                state, reward, done = self.val_env.step(selected)

            # best-of-K: Selects the optimal position assignment based on K rollouts
            best_cost = (-reward).min(dim=1).values    # (B,)
            opt   = self.val_env.get_optimal_lengths()
            valid = torch.isfinite(opt) & (opt > 0)
            if valid.any():
                gaps.append(
                    ((best_cost[valid] - opt[valid]) / opt[valid]).mean().item())

        self.model.train()
        self.model.params.eval_type = "softmax"
        return float(sum(gaps) / max(1, len(gaps)))

    # ──────────────────────────────────────────────────────────────────
    def _print_heuristic_baselines(self):
        """Identisch zu K=1: fairer Vergleich auf gleicher Positionszuweisung."""
        import random
        import numpy as np
        from parser_mainz import parse_benchmark_instance
        from warehouse_env import update_env_state
        from heuristics import (calculate_s_shape_cost, calculate_return_cost,
                                calculate_largest_gap_cost, calculate_composite_cost)

        rng = random.Random(1234)
        heuristics = {
            "S-Shape": calculate_s_shape_cost,
            "Return": calculate_return_cost,
            "Largest Gap": calculate_largest_gap_cost,
            "Composite": calculate_composite_cost,
        }
        print("\nHeuristik-Baselines (Val-Set, zufällige Positionszuweisung):")
        gaps = {name: [] for name in heuristics}

        for path in self.val_paths:
            row = parse_benchmark_instance(path).iloc[0].to_dict()
            env = WarehouseEnvironment(row)
            opt = env.optimal_length
            import numpy as np2
            flags = np2.zeros((env.num_aisles, env.num_cells), dtype=np2.float32)
            for aid in env.order_ids:
                locs = env.positions_by_article.get(aid, [])
                if locs:
                    aisle, cell = rng.choice(locs)
                    flags[int(aisle), int(cell)] = 1.0
            update_env_state(env, flags)
            if not env.x_coord_list:
                continue
            for name, fn in heuristics.items():
                cost = fn(env)
                gaps[name].append((cost - opt) / opt)

        print(f"  {'Methode':<16s}  Gap%")
        print(f"  {'-'*28}")
        for name, g in gaps.items():
            if g:
                print(f"  {name:<16s}: {np.mean(g)*100:.1f}%")
        best = min(float(np.mean(g)) for g in gaps.values() if g)
        print(f"  {'-'*28}")
        print(f"  Beste Heuristik:  {best*100:.1f}%  <- Ziel des Modells")
        print()


# main

def main():
    env_params = EnvParams(
        data_dir = "data_one",
        train_ratio = 0.9,
        pomo_size = 8,
        freeze_storage = False,
        seed = 1234,
    )
    model_params = ModelParams(
        embedding_dim = 128,
        head_num = 8,
        encoder_layer_num = 3,
        ff_hidden_dim = 512,
        dropout = 0.1,
        logit_clipping = 10.0,
        eval_type = "softmax",
    )
    optimizer_params = OptimizerParams(
        lr = 1e-4,
        milestones = (30, 40),
        gamma = 0.1,
        weight_decay = 0.0,
    )
    trainer_params = TrainerParams(
        epochs = 50,
        train_episodes_per_epoch = 3000,
        batch_size = 64,
        val_batches = 10,
        entropy_beta = 0.01,
        max_grad_norm = 1.0,
        use_cuda = True,
        cuda_device_num = 0,
        out_dir = "runs_prpss_k8",
        save_name = "best_model.pt",
    )

    trainer = PRPSSTrainer_K8(env_params, model_params, optimizer_params, trainer_params)
    trainer.run()


if __name__ == "__main__":
    main()
