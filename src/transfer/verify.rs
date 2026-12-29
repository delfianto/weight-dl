//! Verify the actual bytes on disk. For an active transfer, follow the
//! contiguous prefix reported by successful writes, including any resumed data.
use super::{Events, PlannedFile, Result};
use serde_json::json;
use sha1::Sha1;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, Read},
    path::{Path, PathBuf},
};
use tokio::sync::watch;

enum Input {
    Path(PathBuf),
    Open(File),
}

enum Hash {
    Sha1(Sha1),
    Sha256(Sha256),
}

impl Hash {
    fn finish(self) -> String {
        match self {
            Self::Sha1(h) => format!("{:x}", h.finalize()),
            Self::Sha256(h) => format!("{:x}", h.finalize()),
        }
    }
}

pub(super) fn track(
    file: &PlannedFile,
) -> (Option<watch::Sender<u64>>, Option<watch::Receiver<u64>>) {
    if file.download.sha256.is_some() || file.download.git_blob_oid.is_some() {
        let (tx, rx) = watch::channel(0);
        (Some(tx), Some(rx))
    } else {
        (None, None)
    }
}

pub(super) async fn hash_matches(
    path: &Path,
    file: &PlannedFile,
    events: Events,
    mut written: Option<watch::Receiver<u64>>,
) -> Result<bool> {
    let size = file.size;
    let (expected, algorithm, mut hash) = match (&file.download.sha256, &file.download.git_blob_oid)
    {
        (Some(sha256), _) => (sha256, "sha256", Hash::Sha256(Sha256::new())),
        (None, Some(oid)) if oid.len() == 40 => {
            let mut hash = Sha1::new();
            hash.update(format!("blob {size}\0"));
            (oid, "git_blob_sha1", Hash::Sha1(hash))
        }
        (None, Some(oid)) => {
            let mut hash = Sha256::new();
            hash.update(format!("blob {size}\0"));
            (oid, "git_blob_sha256", Hash::Sha256(hash))
        }
        (None, None) => return Ok(true),
    };
    let mut input = Input::Path(path.to_owned());
    let mut checked = 0;
    loop {
        // A watch channel coalesces updates if the disk outruns the digest.
        // No blocking worker sits idle waiting for a network request.
        let end = match &mut written {
            Some(rx) => {
                if rx.changed().await.is_err() {
                    return Err(io::Error::other("transfer ended before verification").into());
                }
                *rx.borrow_and_update()
            }
            None => size,
        };
        if end == size {
            events.file("verifying", json!({"algorithm":algorithm}));
        }
        (hash, input) = tokio::task::spawn_blocking(move || -> io::Result<_> {
            let mut file = match input {
                Input::Open(file) => file,
                Input::Path(path) => File::open(path)?,
            };
            let remaining = end - checked;
            let mut prefix = io::BufReader::with_capacity(
                remaining.min(128 * 1024) as usize,
                (&mut file).take(remaining),
            );
            let count = match &mut hash {
                Hash::Sha1(h) => io::copy(&mut prefix, h)?,
                Hash::Sha256(h) => io::copy(&mut prefix, h)?,
            };
            if count != remaining || (end == size && file.metadata()?.len() != size) {
                return Err(io::Error::other(
                    "file size changed while verifying download",
                ));
            }
            Ok((hash, Input::Open(file)))
        })
        .await
        .map_err(io::Error::other)??;
        checked = end;
        if end == size {
            return Ok(hash.finish().eq_ignore_ascii_case(expected));
        }
    }
}
