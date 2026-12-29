//! Move complete buffers to the blocking pool. Only one write per file may be
//! outstanding, so even a failed or interrupted write leaves a contiguous prefix.
use super::{Error, Result};
use std::{
    fs::{File, OpenOptions},
    io::{self, Seek, SeekFrom, Write},
    path::Path,
    sync::{Arc, Mutex},
};
use tokio::{
    sync::{OwnedSemaphorePermit, watch},
    task::JoinHandle,
};

#[derive(Clone, Default)]
pub(super) struct Buffers {
    free: Arc<Mutex<Vec<Vec<u8>>>>,
}

impl Buffers {
    pub fn take(&self, size: usize, permit: Option<OwnedSemaphorePermit>) -> Block {
        let mut bytes = self.free.lock().unwrap().pop().unwrap_or_default();
        bytes.reserve_exact(size);
        Block {
            bytes,
            pool: self.clone(),
            _permit: permit,
        }
    }
}

pub(super) struct Block {
    pub bytes: Vec<u8>,
    pool: Buffers,
    // Keep the slot through reordering and the disk write. Otherwise a slow
    // prefix could cause completed ranges to accumulate across many jobs.
    _permit: Option<OwnedSemaphorePermit>,
}

impl Drop for Block {
    fn drop(&mut self) {
        let mut bytes = std::mem::take(&mut self.bytes);
        bytes.clear();
        self.pool.free.lock().unwrap().push(bytes);
    }
}

pub(super) struct Output<'a> {
    pub path: &'a Path,
    pub offset: u64,
    pub written: Option<watch::Sender<u64>>,
}

pub(super) struct Writer {
    offset: u64,
    written: Option<watch::Sender<u64>>,
    file: Arc<File>,
    pending: Option<JoinHandle<io::Result<()>>>,
}

impl Output<'_> {
    pub async fn open(self) -> Result<Writer> {
        let path = self.path.to_owned();
        let offset = self.offset;
        let file = tokio::task::spawn_blocking(move || -> Result<File> {
            // The HTTP request may have taken a while. Never truncate a
            // file that appeared or changed size while waiting for headers.
            let mut options = OpenOptions::new();
            options.write(true);
            match std::fs::symlink_metadata(&path) {
                Ok(meta) if meta.is_file() && meta.len() == offset => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound && offset == 0 => {
                    options.create_new(true);
                }
                Err(e) => return Err(e.into()),
                _ => return Err(Error::OutputConflict(path.display().to_string())),
            }
            let mut file = options.open(&path)?;
            if offset > 0 {
                file.seek(SeekFrom::Start(offset))?;
            }
            Ok(file)
        })
        .await
        .map_err(io::Error::other)??;
        if offset > 0
            && let Some(written) = &self.written
        {
            written.send_replace(offset);
        }
        Ok(Writer {
            offset,
            written: self.written,
            file: Arc::new(file),
            pending: None,
        })
    }
}

impl Writer {
    pub async fn submit(&mut self, block: Block) -> Result<()> {
        self.flush().await?;
        let file = self.file.clone();
        self.offset += block.bytes.len() as u64;
        self.pending = Some(tokio::task::spawn_blocking(move || {
            (&*file).write_all(&block.bytes)
        }));
        Ok(())
    }

    pub async fn flush(&mut self) -> Result<()> {
        if let Some(write) = self.pending.take() {
            write.await.map_err(io::Error::other)??;
            // Announce committed bytes in the transfer task. On the last
            // flush it can emit final progress before the verifier runs.
            if let Some(written) = &self.written {
                written.send_replace(self.offset);
            }
        }
        Ok(())
    }
}
