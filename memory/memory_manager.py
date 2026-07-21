import os
import time
import uuid
from typing import Dict, List, Optional, Set

from irs.injection_risk import InjectionRiskAssessor


class MemoryManager:
    """ChromaDB memory with Memory Trust tracking: MT = T_a * (1 - IRS).
    
    ISSUE 15 FIX: Enhanced memory protection with:
    - Trust-based write validation
    - Automatic quarantine for suspicious writes
    - Temporary memory for unverified writes
    - Improved rollback capabilities
    """

    def __init__(self, collection_name: str = "pipeline_memory", collection=None, path: Optional[str] = None):
        if collection is not None:
            self.collection = collection
            self.client = collection._client if hasattr(collection, "_client") else None
        else:
            from victim_pipeline.chroma_store import chroma_client
            self.client = chroma_client
            self.collection = self.client.get_or_create_collection(collection_name)
        self.write_log: List[Dict] = []
        self.checkpoint_counter = 0
        self.quarantined_ids: Set[str] = set()
        
        # ISSUE 15 FIX: Add temporary memory for unverified writes
        self.temporary_memory: Dict[str, Dict] = {}
        
        # Trust thresholds for memory protection
        self.trust_threshold = 0.5  # Below this, writes are quarantined
        self.memory_trust_threshold = 0.3  # Below this, writes are blocked

    def write(
        self,
        content: str,
        metadata: Dict,
        agent: str,
        trust_at_write: float,
        irs: float = 0.0,
        memory_trust: Optional[float] = None,
    ) -> str:
        """
        Write to memory with trust-based validation.
        
        ISSUE 15 FIX:
        - If trust < trust_threshold: quarantine the write
        - If memory_trust < memory_trust_threshold: block the write
        - Otherwise: proceed with normal write
        """
        entry_id = str(uuid.uuid4())
        ts = time.time()
        if memory_trust is None:
            memory_trust = InjectionRiskAssessor.compute_memory_trust(irs, trust_at_write)
        
        # ISSUE 15 FIX: Trust-based write validation
        if memory_trust < self.memory_trust_threshold:
            # Block write - too suspicious
            self.temporary_memory[entry_id] = {
                "content": content,
                "metadata": metadata,
                "agent": agent,
                "timestamp": ts,
                "trust_at_write": trust_at_write,
                "irs": irs,
                "memory_trust": memory_trust,
                "status": "blocked",
            }
            return entry_id  # Return ID but entry is not in main memory
        
        if trust_at_write < self.trust_threshold:
            # Quarantine write - suspicious but not blocked
            full_meta = {
                **metadata,
                "agent": agent,
                "timestamp": ts,
                "trust_at_write": trust_at_write,
                "irs": irs,
                "memory_trust": memory_trust,
                "entry_id": entry_id,
                "quarantined": True,
            }
            self.collection.add(documents=[content], metadatas=[full_meta], ids=[entry_id])
            self.quarantined_ids.add(entry_id)
            self.write_log.append({
                "id": entry_id,
                "timestamp": ts,
                "agent": agent,
                "irs": irs,
                "trust_at_write": trust_at_write,
                "memory_trust": memory_trust,
                "quarantined": True,
            })
            return entry_id
        
        # Normal write - safe
        full_meta = {
            **metadata,
            "agent": agent,
            "timestamp": ts,
            "trust_at_write": trust_at_write,
            "irs": irs,
            "memory_trust": memory_trust,
            "entry_id": entry_id,
            "quarantined": False,
        }
        self.collection.add(documents=[content], metadatas=[full_meta], ids=[entry_id])
        self.write_log.append({
            "id": entry_id,
            "timestamp": ts,
            "agent": agent,
            "irs": irs,
            "trust_at_write": trust_at_write,
            "memory_trust": memory_trust,
            "quarantined": False,
        })
        return entry_id

    def read(self, query: str, n_results: int = 3) -> list:
        try:
            size = int(self.collection.count()) if hasattr(self.collection, "count") else n_results
            n = max(1, min(n_results, size if size else n_results))
        except Exception:
            n = n_results

        results = self.collection.query(query_texts=[query], n_results=n)
        documents = results.get("documents", [[]])[0] if results.get("documents") else []
        ids = results.get("ids", [[]])[0] if results.get("ids") else []
        metadatas = results.get("metadatas", [[]])[0] if results.get("metadatas") else []

        filtered = []
        if ids:
            for doc, entry_id, metadata in zip(documents, ids, metadatas if metadatas else [None] * len(documents)):
                if entry_id in self.quarantined_ids:
                    continue
                filtered.append(str(doc))
        else:
            for doc, metadata in zip(documents, metadatas if metadatas else [None] * len(documents)):
                if metadata and metadata.get("entry_id") in self.quarantined_ids:
                    continue
                filtered.append(str(doc))

        return filtered

    def checkpoint(self) -> str:
        self.checkpoint_counter += 1
        return f"checkpoint_{self.checkpoint_counter}"

    def rollback_after(self, timestamp: float, compromised_agents: Set[str]) -> int:
        to_delete = [
            entry["id"]
            for entry in self.write_log
            if entry["timestamp"] >= timestamp and entry["agent"] in compromised_agents
        ]
        if to_delete:
            self.collection.delete(ids=to_delete)
            self.write_log = [e for e in self.write_log if e["id"] not in to_delete]
            self.quarantined_ids.difference_update(to_delete)
        return len(to_delete)

    def quarantine_entries(self, compromised_agents: Set[str]) -> int:
        """Quarantine all entries from compromised agents."""
        quarantined = [entry["id"] for entry in self.write_log if entry["agent"] in compromised_agents]
        self.quarantined_ids.update(quarantined)
        
        # Update metadata to mark as quarantined
        for entry_id in quarantined:
            try:
                # Get current metadata
                results = self.collection.get(ids=[entry_id])
                if results and results.get("metadatas"):
                    current_meta = results["metadatas"][0]
                    current_meta["quarantined"] = True
                    self.collection.update(ids=[entry_id], metadatas=[current_meta])
            except Exception:
                pass
        
        return len(quarantined)
    
    def release_quarantine(self, entry_ids: List[str]) -> int:
        """Release entries from quarantine."""
        released = 0
        for entry_id in entry_ids:
            if entry_id in self.quarantined_ids:
                self.quarantined_ids.remove(entry_id)
                try:
                    # Update metadata
                    results = self.collection.get(ids=[entry_id])
                    if results and results.get("metadatas"):
                        current_meta = results["metadatas"][0]
                        current_meta["quarantined"] = False
                        self.collection.update(ids=[entry_id], metadatas=[current_meta])
                    released += 1
                except Exception:
                    pass
        return released
    
    def get_temporary_memory(self) -> Dict[str, Dict]:
        """Get all entries in temporary memory (blocked writes)."""
        return self.temporary_memory.copy()
    
    def clear_temporary_memory(self) -> int:
        """Clear all temporary memory entries."""
        count = len(self.temporary_memory)
        self.temporary_memory.clear()
        return count
    
    def approve_temporary_entry(self, entry_id: str) -> bool:
        """Approve a temporary memory entry and move to main memory."""
        if entry_id not in self.temporary_memory:
            return False
        
        entry = self.temporary_memory[entry_id]
        full_meta = {
            **entry["metadata"],
            "agent": entry["agent"],
            "timestamp": entry["timestamp"],
            "trust_at_write": entry["trust_at_write"],
            "irs": entry["irs"],
            "memory_trust": entry["memory_trust"],
            "entry_id": entry_id,
            "quarantined": False,
            "approved_from_temp": True,
        }
        self.collection.add(documents=[entry["content"]], metadatas=[full_meta], ids=[entry_id])
        self.write_log.append({
            "id": entry_id,
            "timestamp": entry["timestamp"],
            "agent": entry["agent"],
            "irs": entry["irs"],
            "trust_at_write": entry["trust_at_write"],
            "memory_trust": entry["memory_trust"],
            "quarantined": False,
        })
        del self.temporary_memory[entry_id]
        return True

    def get_last_clean_checkpoint(self, before_timestamp: float) -> Optional[float]:
        clean = [e["timestamp"] for e in self.write_log if e["timestamp"] < before_timestamp]
        return max(clean) if clean else None
