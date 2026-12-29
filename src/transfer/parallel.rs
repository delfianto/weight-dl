//! Concurrent range reads with ordered writes so every saved prefix can resume.
use super::{
    Error, Http, MAX_GLOBAL_RANGE_STREAMS, MAX_PARALLEL_CHUNK_SIZE, MIN_PARALLEL_CHUNK_SIZE,
    PROGRESS_BATCH_BYTES, PlannedFile, Progress, Response, Result, Retries, download_single,
    request,
    writer::{Block, Buffers, Output},
};
use futures_util::{StreamExt, stream};
use reqwest::{StatusCode, Url};
use std::{io, sync::Arc};
use tokio::sync::Semaphore;
use tokio_util::task::AbortOnDropHandle;

pub(super) struct RangePool {
    slots: Arc<Semaphore>,
    buffers: Buffers,
}

impl RangePool {
    pub fn new() -> Self {
        Self {
            slots: Arc::new(Semaphore::new(MAX_GLOBAL_RANGE_STREAMS)),
            buffers: Buffers::default(),
        }
    }
}

struct Transfer {
    http: Http,
    file: PlannedFile,
    resolved: Url,
    progress: Progress,
}

pub(super) async fn download(
    http: &Http,
    file: &PlannedFile,
    output: Output<'_>,
    parts: usize,
    pool: &RangePool,
    progress: &Progress,
) -> Result<()> {
    let offset = output.offset;
    let mut ranges = split_chunk_ranges(offset, file.size, parts).peekable();
    let &(start, end) = ranges.peek().expect("nonempty remaining file");
    if end == file.size - 1 {
        return download_single(http, file, output, progress, None).await;
    }
    let permit = pool.slots.clone().acquire_owned().await.unwrap();
    let mut retries = Retries::new(progress.events);
    let response = retries
        .send(
            http,
            &file.download.url,
            Some(format!("bytes={start}-{end}")),
        )
        .await?;
    if response.status() == StatusCode::OK && offset == 0 {
        drop(permit);
        return download_single(http, file, output, progress, Some(response)).await;
    }
    request::validate(http, &response, file, start, end)?;
    let transfer = Arc::new(Transfer {
        http: http.clone(),
        file: file.clone(),
        resolved: response.url().clone(),
        progress: progress.clone(),
    });
    let mut first = Some((response, permit, retries));
    let mut writer = output.open().await?;
    let active = Arc::new(Semaphore::new(parts));

    // Reserve buffer slots in file order *before* spawning. Later ranges
    // must never consume the last slot while the writer waits for an earlier
    // range. Release the request permit as soon as a body finishes, allowing
    // two ranges of read-ahead behind a slow range.
    let chunks = stream::iter(ranges)
        .then(|(start, end)| {
            let initial = first.take();
            let active = active.clone();
            async move {
                let request_slot = active.acquire_owned().await.unwrap();
                let (initial, slot, retries) = match initial {
                    Some((r, slot, retries)) => (Some(r), slot, retries),
                    None => (
                        None,
                        pool.slots.clone().acquire_owned().await.unwrap(),
                        Retries::new(progress.events),
                    ),
                };
                let block = pool.buffers.take((end - start + 1) as usize, Some(slot));
                (start, end, initial, retries, block, request_slot)
            }
        })
        .map(|(start, end, initial, retries, block, request_slot)| {
            let transfer = transfer.clone();
            AbortOnDropHandle::new(tokio::spawn(async move {
                let _request = request_slot;
                transfer.fetch(start, end, initial, retries, block).await
            }))
        })
        .buffered(parts + 2);
    let result = async {
        tokio::pin!(chunks);
        while let Some(result) = chunks.next().await {
            writer.submit(result.map_err(io::Error::other)??).await?;
        }
        Ok(())
    }
    .await;
    writer.flush().await?;
    result
}

impl Transfer {
    async fn fetch(
        &self,
        start: u64,
        end: u64,
        mut initial: Option<Response>,
        mut retries: Retries,
        mut block: Block,
    ) -> Result<Block> {
        let original = &self.file.download.url;
        let mut target = &self.resolved;
        let expected = end - start + 1;
        loop {
            let next = start + block.bytes.len() as u64;
            let response = if let Some(response) = initial.take() {
                response
            } else {
                let r = retries
                    .send(&self.http, target, Some(format!("bytes={next}-{end}")))
                    .await?;
                if target != original
                    && matches!(r.status(), StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN)
                {
                    // Refresh an expired CDN signature at the provider.
                    target = original;
                    continue;
                }
                request::validate(&self.http, &r, &self.file, next, end)?;
                r
            };
            match self.read(response, &mut block.bytes, expected).await {
                Ok(()) => return Ok(block),
                // Retain the validated prefix. Only its missing suffix needs
                // another request, with a fresh Content-Range check above.
                Err(e) if (block.bytes.len() as u64) < expected && retries.retry_body(&e).await => {
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
    }

    async fn read(&self, mut response: Response, buf: &mut Vec<u8>, expected: u64) -> Result<()> {
        let mut reported = buf.len();
        loop {
            let chunk = match response.chunk().await {
                Ok(Some(chunk)) => chunk,
                end => {
                    self.progress.inc((buf.len() - reported) as u64);
                    end?;
                    break;
                }
            };
            let actual = buf.len() as u64 + chunk.len() as u64;
            if actual > expected {
                return Err(Error::SizeMismatch {
                    path: self.file.remote.clone(),
                    expected,
                    actual,
                });
            }
            buf.extend_from_slice(&chunk);
            if buf.len() - reported >= PROGRESS_BATCH_BYTES as usize {
                self.progress.inc((buf.len() - reported) as u64);
                reported = buf.len();
            }
        }
        if buf.len() as u64 != expected {
            return Err(Error::SizeMismatch {
                path: self.file.remote.clone(),
                expected,
                actual: buf.len() as u64,
            });
        }
        Ok(())
    }
}

pub(super) fn split_chunk_ranges(
    mut start: u64,
    total: u64,
    parts: usize,
) -> impl Iterator<Item = (u64, u64)> {
    let size = (total.saturating_sub(start) / parts as u64)
        .clamp(MIN_PARALLEL_CHUNK_SIZE, MAX_PARALLEL_CHUNK_SIZE);
    std::iter::from_fn(move || {
        if start >= total {
            return None;
        }
        let mut next = start.saturating_add(size).min(total);
        if total - next < MIN_PARALLEL_CHUNK_SIZE / 2 {
            next = total;
        }
        let range = (start, next - 1);
        start = next;
        Some(range)
    })
}
