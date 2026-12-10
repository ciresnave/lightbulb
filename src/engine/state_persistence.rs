// SPDX-License-Identifier: MIT OR Apache-2.0
//! State Persistence and Recovery
//!
//! Checkpoint/restore infrastructure for full inference state:
//! - KV cache snapshots
//! - Knowledge Base facts and history
//! - Pipeline execution state
//! - Decomposition history and active problems
//! - Request metadata and partial generations
//!
//! Enables:
//! - Graceful shutdown/restart without losing context
//! - Long-running iterative reasoning workflows
//! - Distributed inference with state migration
//! - Debugging and replay of inference sessions

use anyhow::{Context as _, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use super::decomposition::{Decomposition, DecompositionHistory, Problem};
use super::knowledge_base::{EvictionRecord, Fact, KnowledgeBase};

/// Checkpoint identifier: `checkpoint_{timestamp_ms}_{pid}_{seq}`.
///
/// The `{pid}` and `{seq}` fields are what make it unique — a millisecond alone
/// is not a key, and this id is both the filename and the metadata map key.
/// `{seq}` closes collisions within a process, `{pid}` across two sharing a
/// directory.
/// See [`create_checkpoint`] for the collision this prevents.
pub type CheckpointId = String;

/// Full inference state snapshot
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceCheckpoint {
    /// Unique checkpoint ID
    pub id: CheckpointId,

    /// Timestamp of checkpoint creation
    pub timestamp: u64,

    /// KV cache state (serialized).
    ///
    /// Always `None` today: the KV cache lives inside the Fuel decode model and
    /// Fuel exports no way to read it out or restore it, and nothing in
    /// `src/engine` owns a live cache. Checkpoints written by
    /// [`create_checkpoint`] therefore carry the knowledge base, decomposition
    /// history and problems only. The field stays so the on-disk format does
    /// not change when Fuel gains an export API.
    pub kv_cache_state: Option<KvCacheSnapshot>,

    /// Knowledge Base snapshot
    pub kb_snapshot: KnowledgeBaseSnapshot,

    /// Pipeline execution state.
    ///
    /// Always `None` today: lightbulb has no pipeline whose stage state could
    /// be captured, so [`create_checkpoint`] has nothing to put here.
    pub pipeline_state: Option<PipelineSnapshot>,

    /// Decomposition history
    pub decomposition_history: Vec<DecompositionHistory>,

    /// Active decompositions (problem ID → decomposition)
    pub active_decompositions: HashMap<String, Decomposition>,

    /// Active problems (problem ID → problem)
    pub active_problems: HashMap<String, Problem>,

    /// Request metadata
    pub metadata: HashMap<String, String>,

    /// Partial generations (request ID → partial text)
    pub partial_generations: HashMap<String, String>,
}

/// KV cache snapshot (layer-wise)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvCacheSnapshot {
    /// Number of layers
    pub num_layers: usize,

    /// Sequence length at checkpoint time
    pub seq_len: usize,

    /// Per-layer cache metadata (sizes, shapes)
    pub layer_metadata: Vec<LayerCacheMetadata>,

    /// Actual cache data (serialized tensors)
    /// In production: would use memory-mapped files or external storage
    /// For now: serialize to bytes
    pub cache_data: Vec<u8>,
}

/// Metadata for a single layer's KV cache
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerCacheMetadata {
    /// Which layer this describes.
    pub layer_idx: usize,
    /// Shape of the key tensor.
    pub k_shape: Vec<usize>,
    /// Shape of the value tensor.
    pub v_shape: Vec<usize>,
    /// Element type name, such as `"f32"` or `"f16"`.
    pub dtype: String,
}

/// Knowledge Base snapshot
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeBaseSnapshot {
    /// All facts in KB
    pub facts: Vec<Fact>,

    /// Eviction history (for debugging)
    pub eviction_history: Vec<EvictionRecord>,

    /// Statistics snapshot
    pub stats: KnowledgeBaseStatsSnapshot,
}

/// KB statistics snapshot
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeBaseStatsSnapshot {
    /// Facts in the knowledge base.
    pub fact_count: usize,
    /// Facts evicted.
    pub eviction_count: usize,
    /// Retrievals made.
    pub retrieval_count: usize,
}

/// Pipeline execution state snapshot
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineSnapshot {
    /// Current stage ID
    pub current_stage: String,

    /// Completed stages
    pub completed_stages: Vec<String>,

    /// Stage execution order
    pub execution_order: Vec<String>,

    /// Per-stage data (stage ID → serialized data)
    pub stage_data: HashMap<String, Vec<u8>>,

    /// Pipeline metadata
    pub metadata: HashMap<String, String>,
}

/// Checkpoint manager
pub struct CheckpointManager {
    /// Checkpoint directory
    checkpoint_dir: PathBuf,

    /// Maximum checkpoints to retain (LRU eviction)
    max_checkpoints: usize,

    /// Checkpoint metadata cache (id → metadata)
    checkpoint_metadata: HashMap<CheckpointId, CheckpointMetadata>,
}

/// Checkpoint metadata (lightweight)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointMetadata {
    /// The checkpoint's id.
    pub id: CheckpointId,
    /// When the checkpoint was created, in milliseconds since the Unix epoch.
    pub timestamp: u64,
    /// Size of the checkpoint file.
    pub size_bytes: u64,
    /// Facts in the saved knowledge base.
    pub num_facts: usize,
    /// Active problems saved.
    pub num_active_problems: usize,
    /// Whether the checkpoint carries KV cache state.
    pub has_kv_cache: bool,
    /// Whether the checkpoint carries pipeline state.
    pub has_pipeline_state: bool,
    /// Parent checkpoint ID (for branching)
    pub parent_id: Option<CheckpointId>,
    /// Branch name (for identification)
    pub branch_name: Option<String>,
}

impl CheckpointManager {
    /// Create a new checkpoint manager
    pub fn new(checkpoint_dir: impl AsRef<Path>, max_checkpoints: usize) -> Result<Self> {
        let checkpoint_dir = checkpoint_dir.as_ref().to_path_buf();
        fs::create_dir_all(&checkpoint_dir).context("Failed to create checkpoint directory")?;

        let mut manager = Self {
            checkpoint_dir,
            max_checkpoints,
            checkpoint_metadata: HashMap::new(),
        };

        // Load existing checkpoint metadata
        manager.load_metadata()?;

        Ok(manager)
    }

    /// Save a checkpoint
    pub fn save(&mut self, checkpoint: &InferenceCheckpoint) -> Result<PathBuf> {
        let checkpoint_path = self.checkpoint_dir.join(format!("{}.json", checkpoint.id));

        // Serialize to JSON (could use bincode for efficiency)
        let file = File::create(&checkpoint_path).context("Failed to create checkpoint file")?;
        let writer = BufWriter::new(file);
        serde_json::to_writer_pretty(writer, checkpoint)
            .context("Failed to serialize checkpoint")?;

        // Update metadata
        let metadata = CheckpointMetadata {
            id: checkpoint.id.clone(),
            timestamp: checkpoint.timestamp,
            size_bytes: fs::metadata(&checkpoint_path)?.len(),
            num_facts: checkpoint.kb_snapshot.facts.len(),
            num_active_problems: checkpoint.active_problems.len(),
            has_kv_cache: checkpoint.kv_cache_state.is_some(),
            has_pipeline_state: checkpoint.pipeline_state.is_some(),
            parent_id: checkpoint.metadata.get("parent_id").map(|s| s.to_string()),
            branch_name: checkpoint
                .metadata
                .get("branch_name")
                .map(|s| s.to_string()),
        };

        self.checkpoint_metadata
            .insert(checkpoint.id.clone(), metadata);

        // Save metadata index
        self.save_metadata()?;

        // Evict old checkpoints if over limit
        self.evict_old_checkpoints()?;

        Ok(checkpoint_path)
    }

    /// Load a checkpoint
    pub fn load(&self, checkpoint_id: &str) -> Result<InferenceCheckpoint> {
        let checkpoint_path = self.checkpoint_dir.join(format!("{}.json", checkpoint_id));

        let file = File::open(&checkpoint_path).context("Failed to open checkpoint file")?;
        let reader = BufReader::new(file);
        let checkpoint: InferenceCheckpoint =
            serde_json::from_reader(reader).context("Failed to deserialize checkpoint")?;

        Ok(checkpoint)
    }

    /// List all checkpoints (sorted by timestamp, newest first)
    pub fn list_checkpoints(&self) -> Vec<CheckpointMetadata> {
        let mut checkpoints: Vec<_> = self.checkpoint_metadata.values().cloned().collect();
        checkpoints.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));
        checkpoints
    }

    /// Get the most recent checkpoint
    pub fn get_latest(&self) -> Option<CheckpointMetadata> {
        self.checkpoint_metadata
            .values()
            .max_by_key(|m| m.timestamp)
            .cloned()
    }

    /// Delete a checkpoint
    pub fn delete(&mut self, checkpoint_id: &str) -> Result<()> {
        let checkpoint_path = self.checkpoint_dir.join(format!("{}.json", checkpoint_id));

        if checkpoint_path.exists() {
            fs::remove_file(&checkpoint_path).context("Failed to delete checkpoint file")?;
        }

        self.checkpoint_metadata.remove(checkpoint_id);
        self.save_metadata()?;

        Ok(())
    }

    /// Delete all checkpoints
    pub fn clear_all(&mut self) -> Result<()> {
        for checkpoint_id in self.checkpoint_metadata.keys().cloned().collect::<Vec<_>>() {
            self.delete(&checkpoint_id)?;
        }
        Ok(())
    }

    /// Create a branch from an existing checkpoint
    ///
    /// This creates a new checkpoint that is a copy of the parent, allowing
    /// exploration of different reasoning paths from a common starting point.
    ///
    /// # Arguments
    /// * `parent_id` - The checkpoint to branch from
    /// * `branch_name` - Human-readable name for this branch (e.g., "computational", "structural")
    ///
    /// # Returns
    /// The checkpoint ID of the new branch
    pub fn branch(&mut self, parent_id: &str, branch_name: &str) -> Result<CheckpointId> {
        let parent = self.load(parent_id)?;

        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;

        let branch_id = format!("checkpoint_{}_branch_{}", timestamp, branch_name);

        let mut branch_checkpoint = parent.clone();
        branch_checkpoint.id = branch_id.clone();
        branch_checkpoint.timestamp = timestamp;
        branch_checkpoint
            .metadata
            .insert("parent_id".to_string(), parent_id.to_string());
        branch_checkpoint
            .metadata
            .insert("branch_name".to_string(), branch_name.to_string());

        self.save(&branch_checkpoint)?;
        Ok(branch_id)
    }

    /// List all branches of a checkpoint
    ///
    /// Returns all checkpoints that were created as branches from the given parent.
    pub fn list_branches(&self, parent_id: &str) -> Vec<CheckpointMetadata> {
        self.checkpoint_metadata
            .values()
            .filter(|meta| meta.parent_id.as_deref() == Some(parent_id))
            .cloned()
            .collect()
    }

    /// Merge multiple branches into a single checkpoint
    ///
    /// Combines knowledge bases from multiple branches using confidence-based
    /// conflict resolution (highest confidence wins).
    ///
    /// # Arguments
    /// * `branch_ids` - The checkpoint IDs to merge
    /// * `merge_name` - Name for the merged checkpoint
    ///
    /// # Returns
    /// The checkpoint ID of the merged result
    pub fn merge_branches(
        &mut self,
        branch_ids: &[&str],
        merge_name: &str,
    ) -> Result<CheckpointId> {
        let branches: Vec<_> = branch_ids
            .iter()
            .map(|id| self.load(id))
            .collect::<Result<_>>()?;

        // Merge KBs: union of facts with highest confidence wins
        let merged_kb =
            merge_knowledge_bases(&branches.iter().map(|b| &b.kb_snapshot).collect::<Vec<_>>())?;

        // Combine decomposition histories (preserve all)
        let merged_history: Vec<_> = branches
            .iter()
            .flat_map(|b| b.decomposition_history.clone())
            .collect();

        // Merge active decompositions (keep all unique)
        let mut merged_decomps = HashMap::new();
        for branch in &branches {
            for (key, decomp) in &branch.active_decompositions {
                merged_decomps.insert(key.clone(), decomp.clone());
            }
        }

        // Merge active problems (keep all unique)
        let mut merged_problems = HashMap::new();
        for branch in &branches {
            for (key, problem) in &branch.active_problems {
                merged_problems.insert(key.clone(), problem.clone());
            }
        }

        // Create merged checkpoint
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;

        let merge_id = format!("checkpoint_{}_merged_{}", timestamp, merge_name);

        let mut metadata = HashMap::new();
        metadata.insert("merge_name".to_string(), merge_name.to_string());
        metadata.insert("merged_from".to_string(), branch_ids.join(","));

        let merged_checkpoint = InferenceCheckpoint {
            id: merge_id.clone(),
            timestamp,
            kv_cache_state: None, // KV cache not merged (would need more complex logic)
            kb_snapshot: merged_kb,
            pipeline_state: None, // Pipeline state not merged
            decomposition_history: merged_history,
            active_decompositions: merged_decomps,
            active_problems: merged_problems,
            metadata,
            partial_generations: HashMap::new(),
        };

        self.save(&merged_checkpoint)?;
        Ok(merge_id)
    }

    /// Load metadata index from disk
    fn load_metadata(&mut self) -> Result<()> {
        let metadata_path = self.checkpoint_dir.join("metadata.json");

        if metadata_path.exists() {
            let file = File::open(&metadata_path).context("Failed to open metadata file")?;
            let reader = BufReader::new(file);
            self.checkpoint_metadata =
                serde_json::from_reader(reader).context("Failed to deserialize metadata")?;
        }

        Ok(())
    }

    /// Save metadata index to disk
    fn save_metadata(&self) -> Result<()> {
        let metadata_path = self.checkpoint_dir.join("metadata.json");
        let file = File::create(&metadata_path).context("Failed to create metadata file")?;
        let writer = BufWriter::new(file);
        serde_json::to_writer_pretty(writer, &self.checkpoint_metadata)
            .context("Failed to serialize metadata")?;
        Ok(())
    }

    /// Evict old checkpoints (LRU)
    fn evict_old_checkpoints(&mut self) -> Result<()> {
        while self.checkpoint_metadata.len() > self.max_checkpoints {
            // Find oldest checkpoint
            let oldest_id = self
                .checkpoint_metadata
                .values()
                .min_by_key(|m| m.timestamp)
                .map(|m| m.id.clone());

            if let Some(id) = oldest_id {
                self.delete(&id)?;
            } else {
                break;
            }
        }
        Ok(())
    }
}

/// The id for a checkpoint created at `timestamp_ms`, by process `pid`, with
/// per-process sequence number `seq`.
///
/// **Split out from [`create_checkpoint`] so the collision properties are
/// testable.** `pid` and `seq` are ambient in the caller — `std::process::id()`
/// and an atomic counter — and a test cannot vary ambient values. Taking them
/// as parameters makes "two processes, same millisecond, same sequence" an
/// ordinary assertion instead of a second process.
///
/// Each field closes a distinct collision:
///
/// - `timestamp_ms` alone is NOT a key. It was the whole id once, and because
///   the id is the filename and the metadata map key, two checkpoints in one
///   millisecond overwrote each other while `save()` returned `Ok` — measured
///   at 3 distinct ids from 1000 saves.
/// - `seq` closes that within a process.
/// - `pid` closes it ACROSS processes. Without it, two workers sharing a
///   checkpoint directory collide on their first save: both start `seq` at 0,
///   and starting within the same millisecond is ordinary rather than unlucky.
///
/// The timestamp stays for readability and is never parsed — ordering reads the
/// `timestamp` FIELD (`list_checkpoints` sorts on it, `prune` takes
/// `min_by_key`), never this string.
fn checkpoint_id(timestamp_ms: u64, pid: u32, seq: u64) -> CheckpointId {
    format!("checkpoint_{timestamp_ms}_{pid}_{seq}")
}

/// Create a checkpoint from the current knowledge base, decompositions and problems.
/// The KV cache and pipeline state are left empty. Nothing is written to disk.
pub fn create_checkpoint(
    kb: &KnowledgeBase,
    decomposition_history: Vec<DecompositionHistory>,
    active_decompositions: HashMap<String, Decomposition>,
    active_problems: HashMap<String, Problem>,
) -> InferenceCheckpoint {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;

    // A MILLISECOND IS NOT A UNIQUE KEY. The id was `checkpoint_{timestamp}`
    // alone, and the id is the FILENAME (`{id}.json`) and the metadata map key
    // -- so two checkpoints created in the same millisecond got the same id,
    // the second overwrote the first on disk, and the map kept one entry where
    // the caller had made two. `save` reported success for both.
    //
    // Not hypothetical: `test_clear_all_checkpoints` saves three in a tight
    // loop and asserts three exist. It passes on a machine slow enough for the
    // loop to straddle a millisecond boundary and fails on one that is not,
    // which is why it went green here 40/40 and red on CI.
    //
    // The counter makes the id unique WITHIN A PROCESS by construction rather
    // than by timing. `timestamp` stays in the id for readability and is
    // unchanged as a FIELD -- ordering reads `metadata.timestamp`, never the
    // id string, so nothing that sorts or prunes is affected.
    static CHECKPOINT_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = CHECKPOINT_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    let id = checkpoint_id(timestamp, std::process::id(), seq);

    // Snapshot KB
    let kb_snapshot = KnowledgeBaseSnapshot {
        facts: kb.get_all_facts(),
        eviction_history: kb.eviction_history().to_vec(),
        stats: KnowledgeBaseStatsSnapshot {
            fact_count: kb.stats().fact_count,
            eviction_count: kb.stats().eviction_count,
            retrieval_count: kb.stats().retrieval_count,
        },
    };

    InferenceCheckpoint {
        id,
        timestamp,
        kv_cache_state: None, // no Fuel export API; see the field docs
        kb_snapshot,
        pipeline_state: None, // no pipeline to capture; see the field docs
        decomposition_history,
        active_decompositions,
        active_problems,
        metadata: HashMap::new(),
        partial_generations: HashMap::new(),
    }
}

/// Helper to restore KB from checkpoint
pub fn restore_kb_from_checkpoint(checkpoint: &InferenceCheckpoint) -> Result<KnowledgeBase> {
    let mut kb = KnowledgeBase::new();

    // Restore facts
    for fact in &checkpoint.kb_snapshot.facts {
        kb.add_fact(fact.clone())
            .context("Failed to restore fact to KB")?;
    }

    Ok(kb)
}

/// Helper to merge multiple knowledge base snapshots
///
/// Combines facts from multiple KB snapshots using confidence-based conflict resolution:
/// - If a fact key exists in multiple branches, keep the one with highest confidence
/// - All unique facts are preserved
/// - Eviction histories are combined
///
/// # Arguments
/// * `snapshots` - References to KB snapshots to merge
///
/// # Returns
/// A new KB snapshot containing merged facts
fn merge_knowledge_bases(snapshots: &[&KnowledgeBaseSnapshot]) -> Result<KnowledgeBaseSnapshot> {
    let mut fact_map: HashMap<String, Fact> = HashMap::new();

    // Merge facts: highest confidence wins for conflicts
    for snapshot in snapshots {
        for fact in &snapshot.facts {
            match fact_map.get(&fact.key) {
                None => {
                    // New fact, add it
                    fact_map.insert(fact.key.clone(), fact.clone());
                }
                Some(existing) => {
                    // Conflict: keep fact with higher confidence
                    if fact.confidence > existing.confidence {
                        fact_map.insert(fact.key.clone(), fact.clone());
                    }
                }
            }
        }
    }

    // Combine eviction histories (for debugging merged branches)
    let mut merged_evictions = Vec::new();
    for snapshot in snapshots {
        merged_evictions.extend(snapshot.eviction_history.clone());
    }

    let fact_count = fact_map.len();
    let facts: Vec<Fact> = fact_map.into_values().collect();

    Ok(KnowledgeBaseSnapshot {
        facts,
        eviction_history: merged_evictions,
        stats: KnowledgeBaseStatsSnapshot {
            fact_count,
            eviction_count: 0, // Reset for merged KB
            retrieval_count: 0,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_checkpoint_manager_creation() {
        let temp_dir = TempDir::new().unwrap();
        let manager = CheckpointManager::new(temp_dir.path(), 5).unwrap();

        assert_eq!(manager.max_checkpoints, 5);
        assert_eq!(manager.checkpoint_metadata.len(), 0);
    }

    #[test]
    fn checkpoint_records_that_kv_and_pipeline_state_are_not_captured() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = CheckpointManager::new(temp_dir.path(), 5).unwrap();

        let checkpoint = create_checkpoint(
            &KnowledgeBase::new(),
            vec![],
            HashMap::new(),
            HashMap::new(),
        );
        manager.save(&checkpoint).unwrap();

        let loaded = manager.load(&checkpoint.id).unwrap();
        assert!(loaded.kv_cache_state.is_none());
        assert!(loaded.pipeline_state.is_none());
        let meta = manager.list_checkpoints();
        assert_eq!(meta.len(), 1);
        assert!(!meta[0].has_kv_cache);
        assert!(!meta[0].has_pipeline_state);
    }

    #[test]
    fn test_save_and_load_checkpoint() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = CheckpointManager::new(temp_dir.path(), 5).unwrap();

        let kb = KnowledgeBase::new();
        let checkpoint = create_checkpoint(&kb, vec![], HashMap::new(), HashMap::new());

        // Save
        manager.save(&checkpoint).unwrap();

        // Load
        let loaded = manager.load(&checkpoint.id).unwrap();
        assert_eq!(loaded.id, checkpoint.id);
        assert_eq!(loaded.timestamp, checkpoint.timestamp);
    }

    #[test]
    fn test_list_checkpoints() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = CheckpointManager::new(temp_dir.path(), 5).unwrap();

        let kb = KnowledgeBase::new();

        // Create multiple checkpoints
        for _ in 0..3 {
            let checkpoint = create_checkpoint(&kb, vec![], HashMap::new(), HashMap::new());
            manager.save(&checkpoint).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        let checkpoints = manager.list_checkpoints();
        assert_eq!(checkpoints.len(), 3);

        // Should be sorted by timestamp (newest first)
        assert!(checkpoints[0].timestamp >= checkpoints[1].timestamp);
        assert!(checkpoints[1].timestamp >= checkpoints[2].timestamp);
    }

    #[test]
    fn test_get_latest_checkpoint() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = CheckpointManager::new(temp_dir.path(), 5).unwrap();

        let kb = KnowledgeBase::new();

        // Create multiple checkpoints
        for _ in 0..3 {
            let checkpoint = create_checkpoint(&kb, vec![], HashMap::new(), HashMap::new());
            manager.save(&checkpoint).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        let latest = manager.get_latest().unwrap();
        let all_checkpoints = manager.list_checkpoints();

        // Latest should be first in sorted list
        assert_eq!(latest.id, all_checkpoints[0].id);
    }

    #[test]
    fn test_delete_checkpoint() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = CheckpointManager::new(temp_dir.path(), 5).unwrap();

        let kb = KnowledgeBase::new();
        let checkpoint = create_checkpoint(&kb, vec![], HashMap::new(), HashMap::new());

        manager.save(&checkpoint).unwrap();
        assert_eq!(manager.list_checkpoints().len(), 1);

        manager.delete(&checkpoint.id).unwrap();
        assert_eq!(manager.list_checkpoints().len(), 0);
    }

    #[test]
    fn test_checkpoint_eviction() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = CheckpointManager::new(temp_dir.path(), 3).unwrap();

        let kb = KnowledgeBase::new();

        // Create 5 checkpoints (should evict 2)
        for _ in 0..5 {
            let checkpoint = create_checkpoint(&kb, vec![], HashMap::new(), HashMap::new());
            manager.save(&checkpoint).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        // Should only have 3 (max_checkpoints)
        assert_eq!(manager.list_checkpoints().len(), 3);
    }

    #[test]
    fn test_kb_restoration() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = CheckpointManager::new(temp_dir.path(), 5).unwrap();

        let mut kb = KnowledgeBase::new();
        kb.add_fact(Fact::new("test_key", "Test Fact", "Test content"))
            .unwrap();

        let checkpoint = create_checkpoint(&kb, vec![], HashMap::new(), HashMap::new());
        manager.save(&checkpoint).unwrap();

        // Load and restore KB
        let loaded = manager.load(&checkpoint.id).unwrap();
        let mut restored_kb = restore_kb_from_checkpoint(&loaded).unwrap();

        assert_eq!(restored_kb.stats().fact_count, 1);
        assert!(restored_kb.get_fact("test_key").is_ok());
    }

    #[test]
    fn test_checkpoint_with_decompositions() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = CheckpointManager::new(temp_dir.path(), 5).unwrap();

        let kb = KnowledgeBase::new();
        let problem = Problem::new("Test problem");

        let mut active_problems = HashMap::new();
        active_problems.insert(problem.id.clone(), problem);

        let checkpoint = create_checkpoint(&kb, vec![], HashMap::new(), active_problems);
        manager.save(&checkpoint).unwrap();

        let loaded = manager.load(&checkpoint.id).unwrap();
        assert_eq!(loaded.active_problems.len(), 1);
    }

    /// Two processes writing the same checkpoint directory must not collide.
    ///
    /// **The worst case is the FIRST save of each**, which is why the sequence
    /// numbers here are both 0: every process starts its counter at 0, so two
    /// workers launched together collide on save #1 unless the id carries
    /// something process-specific. Starting within the same millisecond is
    /// ordinary for two workers spawned by one supervisor, not unlucky.
    ///
    /// Testable at all only because [`checkpoint_id`] takes `pid` as a
    /// parameter rather than reading `std::process::id()` internally — a test
    /// cannot vary an ambient value, and spawning a second process to prove a
    /// formatting property would be testing the OS instead of this code.
    #[test]
    fn ids_from_two_processes_in_one_millisecond_do_not_collide() {
        let a = checkpoint_id(1_700_000_000_000, 4242, 0);
        let b = checkpoint_id(1_700_000_000_000, 9999, 0);
        assert_ne!(
            a, b,
            "same millisecond, same sequence, different processes — ids collide, so the second process overwrites the first's checkpoint file"
        );
    }

    /// Ids must be unique by construction, not by the clock ticking between
    /// calls.
    ///
    /// **1000 rather than 2, deliberately.** With millisecond ids, two
    /// consecutive calls collide only if they land in the same millisecond —
    /// likely on a fast machine but not guaranteed, so a 2-call test is itself
    /// timing-dependent and can go green against the very defect it targets.
    /// 1000 consecutive calls cannot span 1000 milliseconds on any machine that
    /// runs this suite, so the old code fails this DETERMINISTICALLY.
    #[test]
    fn checkpoint_ids_are_unique_within_a_process() {
        let kb = KnowledgeBase::new();
        let ids: std::collections::HashSet<String> = (0..1000)
            .map(|_| create_checkpoint(&kb, vec![], HashMap::new(), HashMap::new()).id)
            .collect();
        assert_eq!(
            ids.len(),
            1000,
            "{} distinct ids from 1000 checkpoints — colliding ids overwrite each other's files and silently lose checkpoints",
            ids.len()
        );
    }

    #[test]
    fn test_clear_all_checkpoints() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = CheckpointManager::new(temp_dir.path(), 5).unwrap();

        let kb = KnowledgeBase::new();

        // Create multiple checkpoints
        for _ in 0..3 {
            let checkpoint = create_checkpoint(&kb, vec![], HashMap::new(), HashMap::new());
            manager.save(&checkpoint).unwrap();
        }

        assert_eq!(manager.list_checkpoints().len(), 3);

        manager.clear_all().unwrap();
        assert_eq!(manager.list_checkpoints().len(), 0);
    }

    #[test]
    fn test_branch_creation() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = CheckpointManager::new(temp_dir.path(), 10).unwrap();

        let mut kb = KnowledgeBase::new();
        kb.add_fact(Fact::new("base_fact", "Base Fact", "Base content"))
            .unwrap();

        // Create base checkpoint
        let base_checkpoint = create_checkpoint(&kb, vec![], HashMap::new(), HashMap::new());
        manager.save(&base_checkpoint).unwrap();

        // Create branch
        let branch_id = manager.branch(&base_checkpoint.id, "test_branch").unwrap();

        // Verify branch exists and has correct metadata
        let branch_meta = manager
            .checkpoint_metadata
            .get(&branch_id)
            .expect("Branch should exist");

        assert_eq!(branch_meta.parent_id, Some(base_checkpoint.id.clone()));
        assert_eq!(branch_meta.branch_name, Some("test_branch".to_string()));
        assert_eq!(branch_meta.num_facts, 1); // Should have same facts as parent
    }

    #[test]
    fn test_list_branches() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = CheckpointManager::new(temp_dir.path(), 10).unwrap();

        let kb = KnowledgeBase::new();
        let base_checkpoint = create_checkpoint(&kb, vec![], HashMap::new(), HashMap::new());
        manager.save(&base_checkpoint).unwrap();

        // Create multiple branches
        manager.branch(&base_checkpoint.id, "branch1").unwrap();
        manager.branch(&base_checkpoint.id, "branch2").unwrap();
        manager.branch(&base_checkpoint.id, "branch3").unwrap();

        let branches = manager.list_branches(&base_checkpoint.id);
        assert_eq!(branches.len(), 3);

        // Verify all branches point to the same parent
        for branch in branches {
            assert_eq!(branch.parent_id, Some(base_checkpoint.id.clone()));
        }
    }

    #[test]
    fn test_branch_independence() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = CheckpointManager::new(temp_dir.path(), 10).unwrap();

        let mut kb = KnowledgeBase::new();
        kb.add_fact(Fact::new("base_fact", "Base Fact", "Base content"))
            .unwrap();

        let base_checkpoint = create_checkpoint(&kb, vec![], HashMap::new(), HashMap::new());
        manager.save(&base_checkpoint).unwrap();

        // Create two branches
        let branch1_id = manager.branch(&base_checkpoint.id, "branch1").unwrap();
        let branch2_id = manager.branch(&base_checkpoint.id, "branch2").unwrap();

        // Load and modify branch 1
        let mut branch1 = manager.load(&branch1_id).unwrap();
        let mut kb1 = restore_kb_from_checkpoint(&branch1).unwrap();
        kb1.add_fact(Fact::new(
            "branch1_fact",
            "Branch 1 Fact",
            "Branch 1 content",
        ))
        .unwrap();
        branch1.kb_snapshot.facts = kb1.get_all_facts();
        manager.save(&branch1).unwrap();

        // Load branch 2 (should not have branch1's fact)
        let branch2 = manager.load(&branch2_id).unwrap();
        assert_eq!(branch2.kb_snapshot.facts.len(), 1); // Only base fact
        assert!(
            branch2
                .kb_snapshot
                .facts
                .iter()
                .any(|f| f.key == "base_fact")
        );
        assert!(
            !branch2
                .kb_snapshot
                .facts
                .iter()
                .any(|f| f.key == "branch1_fact")
        );
    }

    #[test]
    fn test_merge_branches() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = CheckpointManager::new(temp_dir.path(), 10).unwrap();

        let kb = KnowledgeBase::new();
        let base_checkpoint = create_checkpoint(&kb, vec![], HashMap::new(), HashMap::new());
        manager.save(&base_checkpoint).unwrap();

        // Create and modify branch 1
        let branch1_id = manager.branch(&base_checkpoint.id, "branch1").unwrap();
        let mut branch1 = manager.load(&branch1_id).unwrap();
        let mut kb1 = restore_kb_from_checkpoint(&branch1).unwrap();
        kb1.add_fact(Fact::new("fact1", "Fact 1", "Content 1"))
            .unwrap();
        branch1.kb_snapshot.facts = kb1.get_all_facts();
        manager.save(&branch1).unwrap();

        // Create and modify branch 2
        let branch2_id = manager.branch(&base_checkpoint.id, "branch2").unwrap();
        let mut branch2 = manager.load(&branch2_id).unwrap();
        let mut kb2 = restore_kb_from_checkpoint(&branch2).unwrap();
        kb2.add_fact(Fact::new("fact2", "Fact 2", "Content 2"))
            .unwrap();
        branch2.kb_snapshot.facts = kb2.get_all_facts();
        manager.save(&branch2).unwrap();

        // Merge branches
        let merged_id = manager
            .merge_branches(&[&branch1_id, &branch2_id], "merged")
            .unwrap();

        // Verify merged checkpoint has facts from both branches
        let merged = manager.load(&merged_id).unwrap();
        assert_eq!(merged.kb_snapshot.facts.len(), 2);
        assert!(merged.kb_snapshot.facts.iter().any(|f| f.key == "fact1"));
        assert!(merged.kb_snapshot.facts.iter().any(|f| f.key == "fact2"));
    }

    #[test]
    fn test_merge_conflict_resolution() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = CheckpointManager::new(temp_dir.path(), 10).unwrap();

        let kb = KnowledgeBase::new();
        let base_checkpoint = create_checkpoint(&kb, vec![], HashMap::new(), HashMap::new());
        manager.save(&base_checkpoint).unwrap();

        // Branch 1: Add fact with confidence 0.8
        let branch1_id = manager.branch(&base_checkpoint.id, "branch1").unwrap();
        let mut branch1 = manager.load(&branch1_id).unwrap();
        let mut kb1 = restore_kb_from_checkpoint(&branch1).unwrap();
        let mut fact1 = Fact::new("shared_key", "Version 1", "Content 1");
        fact1.confidence = 0.8;
        kb1.add_fact(fact1).unwrap();
        branch1.kb_snapshot.facts = kb1.get_all_facts();
        manager.save(&branch1).unwrap();

        // Branch 2: Add fact with same key but confidence 0.9
        let branch2_id = manager.branch(&base_checkpoint.id, "branch2").unwrap();
        let mut branch2 = manager.load(&branch2_id).unwrap();
        let mut kb2 = restore_kb_from_checkpoint(&branch2).unwrap();
        let mut fact2 = Fact::new("shared_key", "Version 2", "Content 2");
        fact2.confidence = 0.9;
        kb2.add_fact(fact2).unwrap();
        branch2.kb_snapshot.facts = kb2.get_all_facts();
        manager.save(&branch2).unwrap();

        // Merge branches
        let merged_id = manager
            .merge_branches(&[&branch1_id, &branch2_id], "merged")
            .unwrap();

        // Verify higher confidence fact wins
        let merged = manager.load(&merged_id).unwrap();
        assert_eq!(merged.kb_snapshot.facts.len(), 1);
        let merged_fact = &merged.kb_snapshot.facts[0];
        assert_eq!(merged_fact.key, "shared_key");
        assert_eq!(merged_fact.summary, "Version 2"); // Higher confidence
        assert_eq!(merged_fact.confidence, 0.9);
    }

    #[test]
    fn test_branch_tree_structure() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = CheckpointManager::new(temp_dir.path(), 20).unwrap();

        let kb = KnowledgeBase::new();

        // Create base checkpoint
        let base = create_checkpoint(&kb, vec![], HashMap::new(), HashMap::new());
        manager.save(&base).unwrap();

        // Create first level branches
        let branch1 = manager.branch(&base.id, "strategy1").unwrap();
        let branch2 = manager.branch(&base.id, "strategy2").unwrap();

        // Create second level branches (branches of branches)
        let branch1_1 = manager.branch(&branch1, "refinement1").unwrap();
        let branch1_2 = manager.branch(&branch1, "refinement2").unwrap();

        // Verify tree structure
        let base_branches = manager.list_branches(&base.id);
        assert_eq!(base_branches.len(), 2);

        let branch1_branches = manager.list_branches(&branch1);
        assert_eq!(branch1_branches.len(), 2);

        let branch2_branches = manager.list_branches(&branch2);
        assert_eq!(branch2_branches.len(), 0);

        // Verify parent relationships
        let branch1_1_meta = manager.checkpoint_metadata.get(&branch1_1).unwrap();
        assert_eq!(branch1_1_meta.parent_id, Some(branch1.clone()));
    }
}
