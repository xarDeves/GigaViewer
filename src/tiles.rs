//! Asynchronous tile reader pool.
//!
//! Jobs are split into high priority (currently visible tiles and coarse
//! fallbacks) and low priority (settled-view guard-band tiles). Every job
//! carries the view generation; when the view changes, workers skip stale
//! queued jobs in O(1) without touching the cache, so prefetching is
//! effectively canceled and restarted.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use anyhow::Result;

use crate::cache::ImageCache;
use crate::pyramid::TileKey;

#[derive(Clone, Debug)]
pub enum LoadResult {
    Ready { key: TileKey, rgb: Vec<u8> },
    NotReady { key: TileKey },
    Canceled { key: TileKey },
    Failed { key: TileKey, error: String },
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

    /// Advances the cancellation generation. Queued jobs from earlier
    /// generations are skipped by workers.
    pub fn set_generation(&self, generation: u64) {
        self.generation.store(generation, Ordering::Release);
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
}

fn worker_loop(
    queue: Arc<(Mutex<Queue>, Condvar)>,
    cache: Arc<ImageCache>,
    tx: crossbeam_channel::Sender<LoadResult>,
    notify: Arc<dyn Fn() + Send + Sync>,
    generation: Arc<AtomicU64>,
) {
    loop {
        let Some(job) = next_job(&queue) else {
            return;
        };
        if job.generation < generation.load(Ordering::Acquire) {
            let _ = tx.send(LoadResult::Canceled { key: job.key });
            notify();
            continue;
        }
        let result = match cache.load_tile(job.key) {
            Ok(Some(rgb)) => LoadResult::Ready { key: job.key, rgb },
            Ok(None) => LoadResult::NotReady { key: job.key },
            Err(e) => LoadResult::Failed {
                key: job.key,
                error: format!("{e:#}"),
            },
        };
        let _ = tx.send(result);
        notify();
    }
}

fn next_job(queue: &Arc<(Mutex<Queue>, Condvar)>) -> Option<Job> {
    let (lock, cv) = &**queue;
    let mut q = lock.lock().unwrap();
    loop {
        if q.shutdown {
            return None;
        }
        if let Some(job) = q.high.pop_front().or_else(|| q.low.pop_front()) {
            return Some(job);
        }
        q = cv.wait(q).unwrap();
    }
}
