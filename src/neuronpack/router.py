import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
import hnswlib

log = logging.getLogger("neuronpack")

class Router:
    """
    Handles fast approximate similarity search over expert embeddings 
    using Hierarchical Navigable Small World (HNSW) graphs.
    """
    def __init__(self, router_dir: Path, embedded_dim: int = 8, max_elements: int = 100000):
        self.router_dir = Path(router_dir)
        self.registry_path = self.router_dir / "registry.json"
        self.index_path = self.router_dir / "index.bin"
        
        self.embedded_dim = embedded_dim
        self.max_elements = max_elements
        
        # In-memory HNSW index
        self.index = hnswlib.Index(space='cosine', dim=self.embedded_dim)
        
        # Maps integer HNSW labels back to piece_ids
        self.registry: Dict[str, str] = {} 
        
        self.load()
        
    def load(self):
        """Loads the HNSW binary index and the JSON registry map."""
        if self.registry_path.exists():
            with open(self.registry_path, "r") as f:
                self.registry = json.load(f)
                
            if self.index_path.exists():
                # Re-initialize index state with proper max bounds
                current_elements = len(self.registry)
                alloc_size = max(self.max_elements, current_elements * 2)
                self.index.load_index(str(self.index_path), max_elements=alloc_size)
        else:
            self.registry = {}
            self.index.init_index(max_elements=self.max_elements, ef_construction=200, M=16)
            
    def save(self, embeddings: np.ndarray, registry: Dict[str, str]):
        """
        Reconstructs the index from fresh embeddings and saves it to disk. 
        `embeddings` must be an (N, D) numpy array, and `registry` should map str(idx) -> piece_id.
        """
        self.router_dir.mkdir(parents=True, exist_ok=True)
        
        N, D = embeddings.shape
        if D != self.embedded_dim:
            log.warning(f"Router dimensionality shifting from {self.embedded_dim} to {D}.")
            self.embedded_dim = D
            
        alloc_size = max(self.max_elements, N * 2)
        
        # Wipe and re-init the HNSW graph to maintain structural cleanliness since 
        # NeuronPack deletions (prunes) change the absolute integer positions.
        self.index = hnswlib.Index(space='cosine', dim=self.embedded_dim)
        self.index.init_index(max_elements=alloc_size, ef_construction=200, M=16)
        
        # Add all items simultaneously with sequential integer labels
        labels = np.arange(N)
        self.index.add_items(embeddings, labels)
        
        # Save binaries
        self.index.save_index(str(self.index_path))
        with open(self.registry_path, "w") as f:
            json.dump(registry, f, indent=2)
            
        self.registry = registry

    def search(self, query_embedding: np.ndarray | list, top_k: int = 2) -> Tuple[List[str], List[float]]:
        """
        Finds the top_k matching experts using HNSW $O(\log N)$ knn_query.
        """
        if not self.registry:
            log.error("Router search failed. No experts loaded in registry.")
            raise ValueError("Router has no loaded experts. Call update_registry() on the pack first.")
            
        query = np.array(query_embedding, dtype=np.float32)
        if query.ndim != 1:
            log.error(f"Router query dimension mismatch: expected 1D, got {query.shape}")
            raise ValueError(f"query_embedding must be a 1D vector, got shape {query.shape}")
            
        # Ensure query is normalized to prevent HNSW cosine math explosions
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm
            
        query = query.reshape(1, -1)
        k = min(top_k, len(self.registry))
        
        # The core search: Near-instantaneous execution
        labels, distances = self.index.knn_query(query, k=k, num_threads=1)
        
        # HNSWlib returns cosine *distance*, where 0 is identical and 2 is opposite.
        # We convert it back to similarity spanning [-1, 1] to match the old API.
        similarities = 1.0 - distances[0]
        
        expert_ids = [self.registry[str(int(lbl))] for lbl in labels[0]]
        
        return expert_ids, similarities.tolist()
