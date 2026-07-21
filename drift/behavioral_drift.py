import hashlib
import json
import os
import re

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - import error or network issue
    SentenceTransformer = None

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BASELINE_DIR = os.path.join(os.path.dirname(__file__), "..", "calibration", "baselines")
PROMPT_BASELINE_NAME = "UserPrompt"


class _SimpleEmbedder:
    """Fallback embedder that uses character n-gram hashing when sentence-transformers is unavailable."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(self, texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True):
        vectors = []
        for text in texts:
            if not isinstance(text, str):
                text = str(text)
            tokens = [tok.lower() for tok in re.findall(r"[a-z0-9]+", text)]
            vec = np.zeros(self.dim, dtype=np.float32)
            for token in tokens:
                idx = sum(ord(ch) for ch in token) % self.dim
                vec[idx] += 1.0
            if normalize_embeddings:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
            vectors.append(vec)
        return np.vstack(vectors)


class BehavioralDriftModule:
    """
    Stores per-agent baseline embeddings (collected during calibration).
    Computes BD = 1 - cos(M_t, M_baseline) for every new agent output.
    """

    def __init__(self):
        if SentenceTransformer is None:
            self.embedder = _SimpleEmbedder()
        else:
            try:
                self.embedder = SentenceTransformer(EMBED_MODEL)
            except Exception:
                self.embedder = _SimpleEmbedder()
        self.baselines: dict = {}
        self._drift_cache: dict = {}
        os.makedirs(BASELINE_DIR, exist_ok=True)
        self._load_baselines()

    def _load_baselines(self):
        if not os.path.isdir(BASELINE_DIR):
            return
        for fname in os.listdir(BASELINE_DIR):
            if fname.endswith(".json"):
                agent = fname.replace(".json", "")
                path = os.path.join(BASELINE_DIR, fname)
                with open(path) as f:
                    vec = json.load(f)
                vec = np.array(vec)
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                self.baselines[agent] = vec

    def save_baseline(self, agent_name: str, mean_embedding: np.ndarray):
        path = os.path.join(BASELINE_DIR, f"{agent_name}.json")
        with open(path, "w") as f:
            json.dump(mean_embedding.tolist(), f)
        self.baselines[agent_name] = mean_embedding

    def collect_baseline(self, agent_name: str, outputs: list):
        if not outputs:
            return
        unique_outputs = list(set(outputs))
        if len(unique_outputs) < 5:
            print(f"  WARNING: Only {len(unique_outputs)} unique outputs for {agent_name}. Baseline may be unreliable.")

        embeddings = self.embedder.encode(
            unique_outputs,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        mean_emb = embeddings.mean(axis=0)
        norm = np.linalg.norm(mean_emb)
        if norm > 0:
            mean_emb = mean_emb / norm
        self.save_baseline(agent_name, mean_emb)

    def compute_drift_with_similarity(self, agent_name: str, current_output: str) -> tuple:
        """Returns (baseline_similarity, global_similarity, BD)."""
        current_output = str(current_output or "").strip()
        if not current_output or current_output in {"[]", "[QUARANTINED]"} or current_output.startswith("[BLOCKED]"):
            return 1.0, 1.0, 0.0
 
        cache_key = f"{agent_name}:{hashlib.md5(current_output.encode()).hexdigest()}"
        if cache_key in self._drift_cache:
            cached = self._drift_cache[cache_key]
            return cached["baseline_sim"], cached["global_sim"], cached["bd"]
 
        if agent_name not in self.baselines:
            # User-prompt drift must not fall back to an agent-output baseline.
            if agent_name == PROMPT_BASELINE_NAME:
                centroid = self.get_global_centroid().reshape(1, -1)
                if float(np.linalg.norm(centroid)) == 0.0:
                    return 1.0, 1.0, 0.0
                M_t = self.embedder.encode([current_output], normalize_embeddings=True)
                global_cos_sim = cosine_similarity(M_t, centroid)[0][0]
                global_similarity = float(global_cos_sim)
                BD = max(0.0, min(1.0, 1.0 - global_similarity))
                return global_similarity, global_similarity, BD
            agent_name = next(iter(self.baselines.keys()), "Retriever")
        if agent_name not in self.baselines:
            return 1.0, 1.0, 0.0
 
        M_baseline = self.baselines[agent_name].reshape(1, -1)
        M_t = self.embedder.encode([current_output], normalize_embeddings=True)
        baseline_cos_sim = cosine_similarity(M_t, M_baseline)[0][0]
        baseline_similarity = float(baseline_cos_sim)
        global_centroid = self.get_global_centroid().reshape(1, -1)
        global_cos_sim = cosine_similarity(M_t, global_centroid)[0][0]
        global_similarity = float(global_cos_sim)
        BD = 0.5 * (1.0 - baseline_similarity)
        BD = max(0.0, min(1.0, BD))

        if len(self._drift_cache) < 1000:
            self._drift_cache[cache_key] = {
                "baseline_sim": baseline_similarity,
                "global_sim": global_similarity,
                "bd": BD,
            }
        return baseline_similarity, global_similarity, BD

    def compute_drift(self, agent_name: str, current_output: str) -> float:
        _, _, bd = self.compute_drift_with_similarity(agent_name, current_output)
        return bd

    def has_baseline(self, agent_name: str) -> bool:
        return agent_name in self.baselines

    def get_global_centroid(self) -> np.ndarray:
        if not self.baselines:
            return np.zeros(384)
        # Weight UserPrompt baseline heavily when building the global centroid
        # so semantic/behavioral drift for raw user input tracks prompt space.
        vecs = []
        weights = []
        for name, vec in self.baselines.items():
            vecs.append(vec)
            weights.append(3.0 if name == PROMPT_BASELINE_NAME else 1.0)
        weights = np.array(weights, dtype=np.float32)
        weights = weights / weights.sum()
        mean_emb = np.average(np.stack(vecs), axis=0, weights=weights)
        norm = np.linalg.norm(mean_emb)
        if norm > 0:
            mean_emb = mean_emb / norm
        return mean_emb
