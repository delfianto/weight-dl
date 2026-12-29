//! Line-delimited stdout protocol. Never serialize provider URLs or raw errors.
use crate::{error::Error, plan::PlannedFile};
use serde_json::{Value, json};
use std::{
    io::{self, Write},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Default)]
pub struct Events {
    pub interval: Option<Duration>,
    pub id: usize,
}

impl Events {
    pub fn emit(self, event: Value) {
        let mut out = io::stdout().lock();
        if writeln!(out, "{event}").and_then(|_| out.flush()).is_err() {
            // A disconnected consumer cannot receive further events.
            std::process::exit(1);
        }
    }

    pub fn file(self, event: &str, mut fields: Value) {
        if self.interval.is_some() {
            fields["event"] = json!(event);
            fields["id"] = json!(self.id);
            self.emit(fields);
        }
    }

    pub fn plan(self, files: &[PlannedFile]) -> io::Result<()> {
        let total = files.iter().try_fold(0u64, |sum, f| {
            if f.download.probe_size {
                None
            } else {
                sum.checked_add(f.size)
            }
        });
        let items: Vec<_> = files
            .iter()
            .enumerate()
            .map(|(id, f)| {
                let destination = f.destination.to_str().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "non-UTF-8 destination")
                })?;
                Ok(json!({
                    "id": id,
                    "remote": f.remote,
                    "destination": destination,
                    "size": (!f.download.probe_size).then_some(f.size)
                }))
            })
            .collect::<io::Result<_>>()?;
        self.emit(json!({"event":"plan","files":items,"total_bytes":total}));
        Ok(())
    }

    pub fn progress(self, started: Instant, offset: u64, bytes: u64, total: u64) {
        let rate = (bytes.saturating_sub(offset) as f64 / started.elapsed().as_secs_f64()) as u64;
        let eta = (rate > 0).then(|| total.saturating_sub(bytes).div_ceil(rate));
        self.file(
            "progress",
            json!({"downloaded_bytes":bytes,"total_bytes":total,
            "bytes_per_sec":rate,"eta_seconds":eta}),
        );
    }
}

pub fn code(error: &Error) -> &'static str {
    match error {
        Error::Unauthorized(_) => "unauthorized",
        Error::NotFound(_) => "not_found",
        Error::RateLimited => "rate_limited",
        Error::HashMismatch(_) => "hash_mismatch",
        Error::InvalidRange(_) => "invalid_range",
        Error::SizeMismatch { .. } => "size_mismatch",
        Error::HttpClient(_) | Error::Http { .. } => "http_error",
        Error::Io(_) => "io_error",
        Error::Collision { .. } => "collision",
        Error::OutputConflict(_) => "output_conflict",
        Error::UnsafePath(_) => "unsafe_path",
        Error::ConfigIo { .. } | Error::ConfigToml { .. } | Error::InvalidConfig(_) => {
            "invalid_config"
        }
        Error::Civitai(_) | Error::Json(_) | Error::InvalidPagination | Error::InvalidHubCommit => {
            "provider_error"
        }
        _ => "invalid_input",
    }
}
