import copy
import torch
import torch.nn as nn
from typing import List, Callable, Dict, Any, Tuple
from neuronpack import NeuronPack

from .evaluator import Evaluator
from .search import Mutator

class RSIController:
    """
    NEURON-RSI Execution Loop.
    Orchestrates the meta-learning cycle: proposing architectures, evaluating J(A),
    and executing Safe Replacement.
    """
    def __init__(self, 
                 primary_pack: NeuronPack, 
                 base_model: nn.Module,
                 evaluator: Evaluator,
                 mutator: Mutator):
        self.pack = primary_pack
        self.base_model = base_model
        self.evaluator = evaluator
        self.mutator = mutator
        
        # Keep track of best achieved meta-objective score
        self.best_j_a = float('-inf')
        
    def _evaluate_state(self) -> float:
        """
        Calculates J(A) for the current active container state.
        Assumes `self.base_model` is structurally linked to `self.pack.router`.
        """
        # Ensure we have a baseline score
        return self.evaluator.evaluate(self.base_model, self.pack)

    def run_generation(self) -> Dict[str, Any]:
        """
        Executes one full cycle of True RSI.
        
        1. Evaluates Current State (J(A))
        2. Proposes Modifications (ASE)
        3. Evaluates Candidates (J(A'))
        4. Statistically Significant Selection
        5. Safe Replacement Execution
        
        Returns an operations report dict.
        """
        report = {"generation": len(self.pack.router.registry), "mutations_attempted": 0, "accepted": False}
        
        # Phase 1: Status Quo
        current_j_a = self._evaluate_state()
        if self.best_j_a == float('-inf'):
            self.best_j_a = current_j_a
            
        report["current_j_a"] = current_j_a
            
        # Phase 2: Propose (Sandbox Expansion)
        # We simulate the sandbox by tentatively adding pieces to the pack.
        # If they fail to improve J(A), we instantly prune them (rollback).
        candidate_ids = []
        
        # Mutation Strategy: Mutate the embedding of the most heavily loaded expert
        loaded_experts = []
        for pid in self.pack.router.registry.values():
            meta = self.pack.get_piece_meta(pid)
            loaded_experts.append((meta.get("load_count", 0), pid))
            
        if loaded_experts:
            loaded_experts.sort(reverse=True)
            top_expert_id = loaded_experts[0][1]
            
            # Spawn a mutant with a nudged semantic routing embedding
            mutant_id_1 = self.mutator.mutate_embedding(top_expert_id, self.pack, noise_scale=0.15)
            # Spawn a mutant with identical routing but noisy structural weights
            mutant_id_2 = self.mutator.spawn_clone_with_weight_noise(top_expert_id, self.pack, noise_std=0.01)
            
            candidate_ids.extend([mutant_id_1, mutant_id_2])
            report["mutations_attempted"] = 2
            
            # Commit the sandbox layout so the Router engine can see them
            self.pack.update_registry()
        
        if not candidate_ids:
             # Seed generation if empty
             seed_id = self.mutator.spawn_random_expert(self.pack)
             self.pack.update_registry()
             report["accepted"] = True
             report["reason"] = "seeded_initial_expert"
             return report

        # Phase 3 & 4: Simulate and Evaluate
        # In a real environment, `self.evaluator.evaluate` might trigger minor training loops
        # over held-out benchmarks to settle the mutant weights before scoring.
        candidate_j_a = self._evaluate_state()
        report["candidate_j_a"] = candidate_j_a
        
        # Phase 5: Safe Replacement (Statistical Significance Check)
        # To prevent Goodhart's Law noise, we require a strict > 1% improvement.
        improvement_margin = candidate_j_a - current_j_a
        is_significant = improvement_margin > (abs(current_j_a) * 0.01)
        
        if is_significant:
            # Commit structural changes
            self.best_j_a = candidate_j_a
            report["accepted"] = True
            report["reason"] = "significant_improvement"
            
            # Meta-Objective dictates we must actively prune bloat as well to lower C(A).
            # We skip pruning here to allow the external training loop to manage newborn experts.
            report["pruned_weak_experts"] = 0
            
        else:
            # Rollback Sandbox
            for cid in candidate_ids:
                weight_path = self.pack.pieces_dir / f"{cid}.weights"
                meta_path = self.pack.pieces_dir / f"{cid}.meta"
                weight_path.unlink(missing_ok=True)
                meta_path.unlink(missing_ok=True)
                
            self.pack.update_registry() # Erase candidates from routing table
            report["accepted"] = False
            report["reason"] = "failed_to_beat_status_quo"
            
        return report
