//! Incremental coarse-pyramid folding from completed full-resolution tiles.
//!
//! The pipeline's coordinator owns a [`FoldSchedule`] and submits a [`FoldJob`]
//! whenever a 2x2 sibling group completes. The actual downsampling runs on a
//! worker thread; its resulting parent tile is fed back into the coordinator
//! as a normal built tile and may complete the next coarser group.

use std::collections::HashMap;
use std::sync::Arc;

use crate::pyramid::{Pyramid, TileKey, downsample_children, parent_children};

type PendingMap = HashMap<(u32, u32), Arc<Vec<u8>>>;

/// A completed 2x2 sibling group ready to be downsampled into one parent tile.
pub struct FoldJob {
    pub parent: TileKey,
    pub children: [Option<(TileKey, Arc<Vec<u8>>)>; 4],
}

/// Holds completed child tiles until their sibling group is complete.
pub struct FoldSchedule {
    pending: Vec<PendingMap>,
}

impl FoldSchedule {
    pub fn new(pyramid: &Pyramid) -> Self {
        Self {
            pending: vec![HashMap::new(); pyramid.levels.len()],
        }
    }

    /// Inserts a freshly completed tile and returns the parent fold job if
    /// this completes its child group. Each insert produces at most one job;
    /// the worker's parent result must be inserted again to fold further up.
    pub fn insert(
        &mut self,
        pyramid: &Pyramid,
        key: TileKey,
        pixels: Arc<Vec<u8>>,
    ) -> Option<FoldJob> {
        self.pending[key.level as usize].insert((key.tx, key.ty), pixels);
        if key.level >= pyramid.max_level() {
            return None;
        }
        let parent = key.parent();
        let children = parent_children(pyramid, parent);
        let all_present = children
            .iter()
            .all(|child| self.pending[child.level as usize].contains_key(&(child.tx, child.ty)));
        if !all_present {
            return None;
        }
        let mut slots: [Option<(TileKey, Arc<Vec<u8>>)>; 4] = [None, None, None, None];
        for child in children {
            let slot = child.child_slot();
            let pixels = self.pending[child.level as usize].remove(&(child.tx, child.ty));
            slots[slot] = pixels.map(|pixels| (child, pixels));
        }
        Some(FoldJob {
            parent,
            children: slots,
        })
    }
}

/// Holds completed child tiles until their sibling group is complete, then
/// folds them into the next coarser level immediately on the calling thread.
/// Used by sparse on-demand jobs to build coarse fallbacks from the tiles they
/// already decoded, without another source pass.
pub struct PyramidFolder {
    pending: Vec<PendingMap>,
}

impl PyramidFolder {
    pub fn new(pyramid: &Pyramid) -> Self {
        Self {
            pending: vec![HashMap::new(); pyramid.levels.len()],
        }
    }

    /// Inserts a freshly completed tile, folds every parent that becomes
    /// complete, and appends newly built coarser tiles (finest first) to
    /// `built`. `key` itself is not added to `built`.
    pub fn insert_and_fold(
        &mut self,
        pyramid: &Pyramid,
        key: TileKey,
        pixels: Arc<Vec<u8>>,
        built: &mut Vec<(TileKey, Arc<Vec<u8>>)>,
    ) {
        built.clear();
        self.pending[key.level as usize].insert((key.tx, key.ty), pixels);
        let mut child_key = key;
        while child_key.level < pyramid.max_level() {
            let parent_key = child_key.parent();
            let children = parent_children(pyramid, parent_key);
            let all_present = children.iter().all(|child| {
                self.pending[child.level as usize].contains_key(&(child.tx, child.ty))
            });
            if !all_present {
                break;
            }
            let mut removed = [None, None, None, None];
            for child in &children {
                let slot = child.child_slot();
                removed[slot] = self.pending[child.level as usize].remove(&(child.tx, child.ty));
            }
            let mut views: [Option<(u32, u32, &[u8])>; 4] = [None, None, None, None];
            for child in &children {
                let slot = child.child_slot();
                if let Some(pixels) = removed[slot].as_deref() {
                    let (w, h) = pyramid.tile_dims(*child);
                    views[slot] = Some((w, h, pixels.as_slice()));
                }
            }
            let (pw, ph) = pyramid.tile_dims(parent_key);
            let parent_pixels = Arc::new(downsample_children(&views, pw, ph));
            drop(removed);
            self.pending[parent_key.level as usize]
                .insert((parent_key.tx, parent_key.ty), parent_pixels.clone());
            built.push((parent_key, parent_pixels));
            child_key = parent_key;
        }
    }
}

/// Runs one fold job and returns the completed parent tile.
pub fn complete_fold(pyramid: &Pyramid, job: FoldJob) -> (TileKey, Arc<Vec<u8>>) {
    let mut views: [Option<(u32, u32, &[u8])>; 4] = [None, None, None, None];
    for (slot, child) in job.children.iter().enumerate() {
        if let Some((key, pixels)) = child {
            let (w, h) = pyramid.tile_dims(*key);
            views[slot] = Some((w, h, pixels.as_slice()));
        }
    }
    let (pw, ph) = pyramid.tile_dims(job.parent);
    let parent_pixels = Arc::new(downsample_children(&views, pw, ph));
    (job.parent, parent_pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_insert(
        schedule: &mut FoldSchedule,
        pyramid: &Pyramid,
        key: TileKey,
        pixels: Arc<Vec<u8>>,
        built: &mut Vec<TileKey>,
    ) {
        built.clear();
        let mut next = Some((key, pixels));
        while let Some((key, pixels)) = next.take() {
            if let Some(job) = schedule.insert(pyramid, key, pixels) {
                let (parent_key, parent_pixels) = complete_fold(pyramid, job);
                built.push(parent_key);
                next = Some((parent_key, parent_pixels));
            }
        }
    }

    #[test]
    fn folds_complete_groups_up_to_the_root() {
        // 512x512 image: level 0 has 2x2 tiles, level 1 has one 256x256 tile.
        let pyramid = Pyramid::new(512, 512, 93).unwrap();
        let mut schedule = FoldSchedule::new(&pyramid);
        let mut built = Vec::new();
        let mut built_keys = Vec::new();
        for ty in 0..2 {
            for tx in 0..2 {
                let key = TileKey::new(0, tx, ty);
                let pixels = Arc::new(vec![(tx * 2 + ty * 40) as u8; 256 * 256 * 3]);
                let before = built_keys.len();
                run_insert(&mut schedule, &pyramid, key, pixels, &mut built);
                if ty == 0 || (ty == 1 && tx == 0) {
                    assert_eq!(built_keys.len(), before);
                }
                built_keys.extend(built.iter().copied());
            }
        }
        // After the fourth tile the 2x2 group folds into level 1, and the
        // single-tile levels keep folding down to the 1x1 root.
        let expected: Vec<TileKey> = (1..=pyramid.max_level())
            .map(|level| TileKey::new(level, 0, 0))
            .collect();
        assert_eq!(built_keys, expected);
    }

    #[test]
    fn leaves_incomplete_group_pending() {
        let pyramid = Pyramid::new(700, 300, 93).unwrap();
        let mut schedule = FoldSchedule::new(&pyramid);
        let mut built = Vec::new();
        let mut built_count = 0;
        // Level 0 for 700x300 is 3x2 tiles. Build only the top row.
        for (tx, ty) in [(0, 0), (1, 0), (2, 0)] {
            let key = TileKey::new(0, tx, ty);
            let (w, h) = pyramid.tile_dims(key);
            run_insert(
                &mut schedule,
                &pyramid,
                key,
                Arc::new(vec![50; w as usize * h as usize * 3]),
                &mut built,
            );
            built_count += built.len();
        }
        assert_eq!(built_count, 0);
        // Three corners of parent (0,0) are not enough; adding (0,1) still
        // leaves corner (1,1) missing.
        let corner = TileKey::new(0, 0, 1);
        let (w, h) = pyramid.tile_dims(corner);
        run_insert(
            &mut schedule,
            &pyramid,
            corner,
            Arc::new(vec![50; w as usize * h as usize * 3]),
            &mut built,
        );
        assert!(built.is_empty());
        // Adding the missing corner (1,1) completes the 2x2 group.
        let key = TileKey::new(0, 1, 1);
        let (w, h) = pyramid.tile_dims(key);
        run_insert(
            &mut schedule,
            &pyramid,
            key,
            Arc::new(vec![50; w as usize * h as usize * 3]),
            &mut built,
        );
        assert_eq!(built.len(), 1);
        assert_eq!(built[0], TileKey::new(1, 0, 0));
    }
}
