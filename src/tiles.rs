//! Asynchronous tile reader pool.
//!
//! Jobs are split into high priority (currently visible tiles and coarse
//! fallbacks) and low priority (settled-view guard-band prefetch tiles). High
//! priority jobs always run: a load that was already requested is cheap and
//! its pixels become a usable texture even if the view moved on, so completed
//! work is never thrown away and a quick pan back is instant. Low priority
//! jobs carry the view generation; when the view changes, stale queued
//! prefetches are skipped in O(1) without touching the cache.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use anyhow::Result;

use crate::cache::ImageCache;
use crate::pyramid::TileKey;

#[derive(Clone, Debug)]
pub enum LoadResult {
    Ready {
        key: TileKey,
        rgb: Arc<Vec<u8>>,
        generation: u64,
        revision: u64,
        provisional: bool,
    },
    NotReady {
        key: TileKey,
        generation: u64,
    },
    Canceled {
        key: TileKey,
        generation: u64,
    },
    Failed {
        key: TileKey,
        error: String,
        generation: u64,
    },
}

#[derive(Clone, Copy)]
struct Job {
    key: TileKey,
    generation: u64,
}

#[derive(Default)]
struct Queue {
    high: VecDeque<Job>,
    low: VecDeque<Job>,
    shutdown: bool,
}

pub struct TileLoader {
    queue: Arc<(Mutex<Queue>, Condvar)>,
    results_rx: crossbeam_channel::Receiver<LoadResult>,
    generation: Arc<AtomicU64>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl Drop for TileLoader {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.queue;
            let mut q = lock.lock().unwrap();
            q.shutdown = true;
            q.high.clear();
            q.low.clear();
            cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

impl TileLoader {
    pub fn new(
        cache: Arc<ImageCache>,
        notify: Box<dyn Fn() + Send + Sync>,
        workers: usize,
    ) -> Result<Self> {
        let workers = workers.max(1);
        let queue = Arc::new((Mutex::new(Queue::default()), Condvar::new()));
        let (results_tx, results_rx) = crossbeam_channel::unbounded::<LoadResult>();
        let generation = Arc::new(AtomicU64::new(1));
        let notify: Arc<dyn Fn() + Send + Sync> = Arc::from(notify);
        let mut handles: Vec<std::thread::JoinHandle<()>> = Vec::with_capacity(workers);
        for i in 0..workers {
            let worker_queue = queue.clone();
            let cache = cache.clone();
            let tx = results_tx.clone();
            let notify = notify.clone();
            let generation = generation.clone();
            let handle = match thread::Builder::new()
                .name(format!("gv-tile-{i}"))
                .spawn(move || worker_loop(worker_queue, cache, tx, notify, generation))
            {
                Ok(handle) => handle,
                Err(e) => {
                    // Stop and join already-started workers so none are leaked.
                    let (lock, cv) = &*queue;
                    lock.lock().unwrap().shutdown = true;
                    cv.notify_all();
                    for handle in handles {
                        let _ = handle.join();
                    }
                    return Err(anyhow::anyhow!("could not start tile loader worker: {e}"));
                }
            };
            handles.push(handle);
        }
        drop(results_tx);
        Ok(Self {
            queue,
            results_rx,
            generation,
            workers: handles,
        })
    }

    /// Advances the cancellation generation and synchronously drops queued
    /// low-priority prefetches. Returns their keys so the caller can clear
    /// in-flight tracking immediately and re-request them at high priority if
    /// they became visible.
    pub fn set_generation(&self, generation: u64) -> Vec<TileKey> {
        self.generation.store(generation, Ordering::Release);
        let (lock, _) = &*self.queue;
        let mut q = lock.lock().unwrap();
        purge_low(&mut q)
    }

    pub fn enqueue_high(&self, key: TileKey, generation: u64) {
        let (lock, cv) = &*self.queue;
        let mut q = lock.lock().unwrap();
        if q.shutdown {
            return;
        }
        q.high.push_back(Job { key, generation });
        cv.notify_one();
    }

    pub fn enqueue_low(&self, key: TileKey, generation: u64) {
        let (lock, cv) = &*self.queue;
        let mut q = lock.lock().unwrap();
        if q.shutdown {
            return;
        }
        q.low.push_back(Job { key, generation });
        cv.notify_one();
    }

    pub fn try_recv(&self) -> Option<LoadResult> {
        self.results_rx.try_recv().ok()
    }

    /// True while worker results are still queued for the UI thread.
    pub fn has_pending_results(&self) -> bool {
        !self.results_rx.is_empty()
    }
}

fn worker_loop(
    queue: Arc<(Mutex<Queue>, Condvar)>,
    cache: Arc<ImageCache>,
    tx: crossbeam_channel::Sender<LoadResult>,
    notify: Arc<dyn Fn() + Send + Sync>,
    generation: Arc<AtomicU64>,
) {
    loop {
        let Some((job, low_priority)) = next_job(&queue) else {
            return;
        };
        if low_priority && job.generation != generation.load(Ordering::Acquire) {
            let _ = tx.send(LoadResult::Canceled {
                key: job.key,
                generation: job.generation,
            });
            notify();
            continue;
        }
        let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cache.load_tile_arc_versioned(job.key)
        }));
        let result = match loaded {
            Ok(Ok(Some(tile))) => LoadResult::Ready {
                key: job.key,
                rgb: tile.rgb,
                generation: job.generation,
                revision: tile.revision,
                provisional: tile.provisional,
            },
            Ok(Ok(None)) => LoadResult::NotReady {
                key: job.key,
                generation: job.generation,
            },
            Ok(Err(e)) => LoadResult::Failed {
                key: job.key,
                error: format!("{e:#}"),
                generation: job.generation,
            },
            Err(_) => LoadResult::Failed {
                key: job.key,
                error: "tile loader worker panicked".into(),
                generation: job.generation,
            },
        };
        let _ = tx.send(result);
        notify();
    }
}

fn purge_low(q: &mut Queue) -> Vec<TileKey> {
    q.low.drain(..).map(|job| job.key).collect()
}

fn next_job(queue: &Arc<(Mutex<Queue>, Condvar)>) -> Option<(Job, bool)> {
    let (lock, cv) = &**queue;
    let mut q = lock.lock().unwrap();
    loop {
        if q.shutdown {
            return None;
        }
        if let Some(job) = q.high.pop_front() {
            return Some((job, false));
        }
        if let Some(job) = q.low.pop_front() {
            return Some((job, true));
        }
        q = cv.wait(q).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::ImageCache;
    use crate::pyramid::{Pyramid, TileCodec};
    use std::time::{Duration, Instant};

    fn publish_raw(cache: &ImageCache, key: TileKey) {
        let (w, h) = cache.pyramid.tile_dims(key);
        let payload = vec![77u8; w as usize * h as usize * 3];
        cache
            .append_and_publish(key, &payload, TileCodec::Raw)
            .unwrap();
    }

    #[test]
    fn high_priority_loads_survive_view_changes_and_stale_low_jobs_are_skipped() {
        let pyramid = Pyramid::new(600, 300, 93).unwrap();
        let cache = ImageCache::new_memory(&pyramid);
        let high_key = TileKey::new(0, 0, 0);
        let low_key = TileKey::new(0, 1, 0);
        publish_raw(&cache, high_key);
        publish_raw(&cache, low_key);
        let loader = TileLoader::new(cache, Box::new(|| {}), 1).unwrap();
        assert!(loader.set_generation(1).is_empty());
        loader.enqueue_low(low_key, 1);
        loader.enqueue_high(high_key, 1);
        // The view changes: any queued low job is purged synchronously while
        // the high-priority job still completes. (If the worker already
        // popped the low job it may finish or cancel; either is harmless.)
        let _ = loader.set_generation(2);
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut ready = None;
        while ready.is_none() && Instant::now() < deadline {
            match loader.try_recv() {
                Some(LoadResult::Ready {
                    key, generation, ..
                }) if key == high_key => {
                    ready = Some((key, generation));
                }
                Some(_) => {}
                None => std::thread::sleep(Duration::from_millis(2)),
            }
        }
        assert_eq!(ready, Some((high_key, 1)));

        // Queue-level purge is deterministic: all queued low jobs are dropped
        // and returned so the UI can clear their in-flight markers immediately.
        let mut q = Queue::default();
        q.low.push_back(Job {
            key: low_key,
            generation: 3,
        });
        q.high.push_back(Job {
            key: high_key,
            generation: 3,
        });
        assert_eq!(purge_low(&mut q), vec![low_key]);
        assert!(q.low.is_empty());
        assert_eq!(q.high.len(), 1);
    }
}
