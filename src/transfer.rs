//! File scheduling, resumable local writes and atomic completion.
mod parallel;
mod request;
#[cfg(test)]
mod tests;
mod verify;
mod writer;

use crate::events::{self, Events};
use crate::{
    error::{Error, Result},
    http::Http,
    plan::{PlannedFile, part_path},
};
use futures_util::{StreamExt, stream};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use request::Retries;
use reqwest::Response;
use serde_json::json;
use std::{
    io,
    path::{Path, PathBuf},
    time::Instant,
};
use tokio::fs;
use verify::hash_matches;
use writer::{Buffers, Output, Writer};

const WRITE_BUFFER_SIZE: usize = 1024 * 1024;
const MIN_PARALLEL_CHUNK_SIZE: u64 = 2 * 1024 * 1024;
const MAX_PARALLEL_CHUNK_SIZE: u64 = 16 * 1024 * 1024;
const PROGRESS_BATCH_BYTES: u64 = 128 * 1024;
const MAX_GLOBAL_RANGE_STREAMS: usize = 32;

#[derive(Default)]
pub struct Summary {
    pub downloaded: usize,
    pub skipped: usize,
    pub failed: usize,
}

enum Outcome {
    Downloaded,
    Skipped,
}

#[derive(Clone)]
struct Progress {
    bar: Option<ProgressBar>,
    events: Events,
}

impl Progress {
    fn inc(&self, bytes: u64) {
        if let Some(bar) = &self.bar
            && bytes != 0
        {
            bar.inc(bytes);
        }
    }
}

pub async fn download_all(
    http: Http,
    plan: Vec<PlannedFile>,
    jobs: usize,
    parts: usize,
    quiet: bool,
    events: Events,
    summary: &mut Summary,
) -> Result<()> {
    let bars = MultiProgress::new();
    let parts = parts.min(MAX_GLOBAL_RANGE_STREAMS);
    let pool = parallel::RangePool::new();
    let mut results = stream::iter(plan.into_iter().enumerate())
        .map(|(id, file)| {
            let events = Events { id, ..events };
            let task = download_one(&http, file, &bars, parts, &pool, quiet, events);
            async move { (events, task.await) }
        })
        .buffer_unordered(jobs);
    let mut result = Ok(());
    while let Some((events, outcome)) = results.next().await {
        match outcome {
            Ok((kind, bytes)) => {
                let event = match kind {
                    Outcome::Downloaded => {
                        summary.downloaded += 1;
                        "file_completed"
                    }
                    Outcome::Skipped => {
                        summary.skipped += 1;
                        "file_skipped"
                    }
                };
                if events.interval.is_some() {
                    events.file(event, json!({"bytes":bytes}));
                }
            }
            Err(e) => {
                summary.failed += 1;
                events.file("file_failed", json!({"code":events::code(&e)}));
                if result.is_ok() {
                    result = Err(e);
                }
            }
        }
    }
    result
}

async fn download_one(
    http: &Http,
    mut file: PlannedFile,
    bars: &MultiProgress,
    parts: usize,
    pool: &parallel::RangePool,
    quiet: bool,
    events: Events,
) -> Result<(Outcome, u64)> {
    let mut first = None;
    if file.download.probe_size {
        (file.size, first) = request::probe_size(http, &file, events).await?;
    }
    if local_size(&file.destination).await? == Some(file.size)
        && hash_matches(&file.destination, &file, events, None).await?
    {
        return Ok((Outcome::Skipped, file.size));
    }
    if let Some(parent) = file.destination.parent() {
        fs::create_dir_all(parent).await?;
    }
    let part = part_path(&file.destination);
    let mut offset = local_size(&part).await?.unwrap_or(0);
    if offset > file.size {
        fs::remove_file(&part).await?;
        offset = 0;
    }
    if offset == file.size && file.size > 0 {
        if hash_matches(&part, &file, events, None).await? {
            return complete(part, file).await;
        }
        fs::remove_file(&part).await?;
        offset = 0;
    }

    if offset != 0 {
        first = None;
    }
    let progress = Progress {
        bar: (!quiet || events.interval.is_some()).then(|| progress_bar(bars, &file, quiet)),
        events,
    };
    if let Some(bar) = &progress.bar {
        bar.set_position(offset);
    }
    if events.interval.is_some() {
        events.file(
            "file_started",
            json!({"name":file.remote,"total_bytes":file.size,"resumed_bytes":offset}),
        );
    }
    let (written, updates) = verify::track(&file);
    let output = Output {
        path: &part,
        offset,
        written,
    };
    let transfer = async {
        if first.is_none() && parts > 1 && file.size - offset > MIN_PARALLEL_CHUNK_SIZE {
            parallel::download(http, &file, output, parts, pool, &progress).await
        } else {
            download_single(http, &file, output, &progress, first).await
        }
    };
    let (result, verified) = tokio::join!(
        with_progress(transfer, &progress, offset, file.size),
        hash_matches(&part, &file, events, updates)
    );
    result?;
    if !verified? {
        fs::remove_file(&part).await?;
        return Err(Error::HashMismatch(file.remote));
    }
    complete(part, file).await
}

// Recheck the name we are about to publish, even if an open file handle
// already passed verification. Keep the check and rename in one blocking job.
async fn complete(part: PathBuf, file: PlannedFile) -> Result<(Outcome, u64)> {
    tokio::task::spawn_blocking(move || {
        let meta = std::fs::symlink_metadata(&part)?;
        if !meta.is_file() || meta.len() != file.size {
            return Err(Error::OutputConflict(part.display().to_string()));
        }
        std::fs::rename(part, file.destination)?;
        Ok((Outcome::Downloaded, file.size))
    })
    .await
    .map_err(io::Error::other)?
}

async fn with_progress(
    transfer: impl Future<Output = Result<()>>,
    progress: &Progress,
    offset: u64,
    size: u64,
) -> Result<()> {
    let events = progress.events;
    if let (Some(interval), Some(bar)) = (events.interval, &progress.bar) {
        let start = Instant::now();
        tokio::pin!(transfer);
        loop {
            tokio::select! {
                result = &mut transfer => {
                    result?;
                    break;
                }
                _ = tokio::time::sleep(interval) => {
                    events.progress(start, offset, bar.position(), size);
                }
            }
        }
        events.progress(start, offset, size, size);
    } else {
        transfer.await?;
    }
    if let Some(bar) = &progress.bar {
        bar.finish_and_clear();
    }
    Ok(())
}

// Only missing files are equivalent to an empty prefix. Never resume through
// a symlink or promote a non-regular file as a completed download.
async fn local_size(path: &Path) -> Result<Option<u64>> {
    match fs::symlink_metadata(path).await {
        Ok(meta) if meta.is_file() => Ok(Some(meta.len())),
        Ok(_) => Err(Error::OutputConflict(path.display().to_string())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

async fn download_single(
    http: &Http,
    file: &PlannedFile,
    output: Output<'_>,
    progress: &Progress,
    first: Option<Response>,
) -> Result<()> {
    let mut offset = output.offset;
    let mut retries = Retries::new(progress.events);
    let mut response = match first {
        Some(response) => response,
        None => retries.send_single(http, file, offset).await?,
    };
    request::validate(http, &response, file, offset, file.size.saturating_sub(1))?;
    let mut writer = output.open().await?;
    let buffers = Buffers::default();
    loop {
        let result =
            stream_to_writer(response, &mut writer, &buffers, progress, &mut offset, file).await;
        writer.flush().await?;
        match result {
            Err(e) if offset < file.size && retries.retry_body(&e).await => {
                response = retries.send_single(http, file, offset).await?;
                request::validate(http, &response, file, offset, file.size - 1)?;
            }
            other => return other,
        }
    }
}

async fn stream_to_writer(
    mut response: Response,
    writer: &mut Writer,
    buffers: &Buffers,
    progress: &Progress,
    offset: &mut u64,
    file: &PlannedFile,
) -> Result<()> {
    let buffer =
        |remaining: u64| buffers.take(remaining.min(WRITE_BUFFER_SIZE as u64) as usize, None);
    let mut block = buffer(file.size - *offset);
    let mut reported = *offset;
    let result = loop {
        let chunk = match response.chunk().await {
            Ok(Some(bytes)) => bytes,
            Ok(None) if *offset == file.size => break Ok(()),
            Ok(None) => {
                break Err(Error::SizeMismatch {
                    path: file.remote.clone(),
                    expected: file.size,
                    actual: *offset,
                });
            }
            Err(err) => break Err(err.into()),
        };
        if chunk.len() as u64 > file.size - *offset {
            break Err(Error::SizeMismatch {
                path: file.remote.clone(),
                expected: file.size,
                actual: offset.saturating_add(chunk.len() as u64),
            });
        }
        let mut rest = &chunk[..];
        while !rest.is_empty() {
            let n = rest.len().min(WRITE_BUFFER_SIZE - block.bytes.len());
            block.bytes.extend_from_slice(&rest[..n]);
            rest = &rest[n..];
            *offset += n as u64;
            if block.bytes.len() == WRITE_BUFFER_SIZE && *offset < file.size {
                writer.submit(block).await?;
                block = buffer(file.size - *offset);
            }
        }
        if *offset - reported >= PROGRESS_BATCH_BYTES {
            progress.inc(*offset - reported);
            reported = *offset;
        }
    };
    progress.inc(*offset - reported);
    // Hold back the final block until clean EOF. Otherwise an oversized
    // chunked body could leave a full-size .part that looks complete on retry.
    if result.is_ok() || (!block.bytes.is_empty() && *offset < file.size) {
        writer.submit(block).await?;
    }
    result
}

fn progress_bar(bars: &MultiProgress, file: &PlannedFile, quiet: bool) -> ProgressBar {
    if quiet {
        ProgressBar::hidden()
    } else {
        let bar = bars.add(ProgressBar::new(file.size));
        bar_style(&bar);
        bar.set_message(file.remote.clone());

        bar
    }
}

fn bar_style(bar: &ProgressBar) {
    bar.set_style(
        ProgressStyle::with_template(
            "{msg:.green} [{bar:30.cyan/blue}] {bytes}/{total_bytes} {bytes_per_sec}",
        )
        .unwrap()
        .progress_chars("=> "),
    );
}
