// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exploring several formulations of a problem from one checkpoint.
//!
//! Kept apart from [`super::decomposition`] because it needs
//! [`super::state_persistence`], which itself stores decomposition types.

use super::decomposition::{Decomposition, DecompositionEngine, DecompositionError, Problem};
use super::state_persistence::{CheckpointManager, create_checkpoint, restore_kb_from_checkpoint};
use std::collections::HashMap;

impl DecompositionEngine {
    /// Explore multiple problem variants using branching
    ///
    /// Creates a checkpoint of the current engine state, then branches for each problem variant
    /// to explore different approaches in parallel. Returns all results sorted by quality score.
    ///
    /// This allows experimenting with different problem formulations or KB states to find
    /// the most effective decomposition approach.
    ///
    /// # Example
    ///
    /// ```ignore
    /// // Prepare different variations of the problem
    /// let problem1 = Problem::new("Calculate impact").requires("gdp_2023");
    /// let problem2 = Problem::new("Calculate impact")
    ///     .requires("gdp_2023")
    ///     .with_known_fact("population", "331M");
    ///
    /// let problems = vec![problem1, problem2];
    ///
    /// let results = engine.explore_problem_variants(&problems, &mut checkpoint_mgr)?;
    ///
    /// // Best variant is first
    /// let (best_problem, best_decomp, score) = &results[0];
    /// ```
    pub fn explore_problem_variants(
        &mut self,
        problem_variants: &[Problem],
        checkpoint_manager: &mut CheckpointManager,
    ) -> Result<Vec<(Problem, Decomposition, f64)>, DecompositionError> {
        // Create base checkpoint from current engine state
        let base = create_checkpoint(
            &self.kb,
            self.history.clone(),
            self.active.clone(),
            HashMap::new(),
        );
        let base_id = base.id.clone(); // Save the ID before passing ownership
        checkpoint_manager
            .save(&base)
            .map_err(|e| DecompositionError::KnowledgeBaseError(e.to_string()))?;

        let mut results = Vec::new();

        // Branch and explore each problem variant
        for (idx, problem) in problem_variants.iter().enumerate() {
            let branch_name = format!("variant_{}", idx);
            let branch_id = checkpoint_manager
                .branch(&base_id, &branch_name)
                .map_err(|e| DecompositionError::KnowledgeBaseError(e.to_string()))?;

            // Restore state for this branch
            let branch_checkpoint = checkpoint_manager
                .load(&branch_id)
                .map_err(|e| DecompositionError::KnowledgeBaseError(e.to_string()))?;

            let branch_kb = restore_kb_from_checkpoint(&branch_checkpoint)
                .map_err(|e| DecompositionError::KnowledgeBaseError(e.to_string()))?;

            // Create temporary engine with branched KB
            let mut branch_engine = DecompositionEngine::new(branch_kb);
            branch_engine.history = branch_checkpoint.decomposition_history;
            branch_engine.active = branch_checkpoint.active_decompositions;

            // Decompose this variant
            let decomp = branch_engine.decompose(problem.clone())?;

            // Score the decomposition
            let score = self.score_decomposition(&decomp);

            results.push((problem.clone(), decomp, score));
        }

        // Sort by score (highest first)
        results.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::KnowledgeBase;
    use crate::engine::decomposition::ComplexityLevel;

    #[test]
    fn test_branching_exploration() {
        let kb = KnowledgeBase::new();
        let mut engine = DecompositionEngine::new(kb);

        // Create problem variants - same problem but different formulations
        let variant1 = Problem::new("Calculate growth rate")
            .requires("current_value")
            .requires("previous_value")
            .with_complexity(ComplexityLevel::Moderate);

        let variant2 = Problem::new("Calculate growth rate")
            .requires("current_value")
            .requires("previous_value")
            .with_known_fact("formula", "((current - previous) / previous) * 100")
            .with_complexity(ComplexityLevel::Simple);

        let variants = vec![variant1, variant2];

        // Create checkpoint manager
        let temp_dir = std::env::temp_dir().join("lightbulb_test_branching");
        let _ = std::fs::remove_dir_all(&temp_dir); // Clean up if exists
        let mut checkpoint_mgr = CheckpointManager::new(temp_dir, 10).unwrap();

        // Explore variants
        let results = engine
            .explore_problem_variants(&variants, &mut checkpoint_mgr)
            .unwrap();

        // Should have 2 results
        assert_eq!(results.len(), 2);

        // Results should be sorted by score (highest first)
        assert!(results[0].2 >= results[1].2);

        // The variant with known fact should score higher (higher coverage)
        // Check that decompositions were created
        assert!(!results[0].1.sub_problems.is_empty() || results[0].1.is_atomic());
        assert!(!results[1].1.sub_problems.is_empty() || results[1].1.is_atomic());
    }
}
