use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;

/// Thread-safe, 100% safe-Rust (`#![forbid(unsafe_code)]`) positional file handle.
/// Uses OS `pread`/`pwrite` (`FileExt::seek_read` / `read_exact_at`) without mutable cursors or `mmap`.
#[derive(Debug)]
pub struct PositionalFile {
    file: File,
}

impl PositionalFile {
    pub fn open_read(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).open(path)?;
        Ok(Self { file })
    }

    pub fn create_read_write(path: &Path, len: u64) -> io::Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(path)?;
        file.set_len(len)?;
        Ok(Self { file })
    }

    #[cfg(windows)]
    pub fn read_exact_at(&self, offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
        use std::os::windows::fs::FileExt;
        let mut cur = offset;
        while !buf.is_empty() {
            let n = self.file.seek_read(buf, cur)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF during positional read",
                ));
            }
            cur += n as u64;
            buf = &mut buf[n..];
        }
        Ok(())
    }

    #[cfg(unix)]
    pub fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        self.file.read_exact_at(buf, offset)
    }

    #[cfg(windows)]
    pub fn write_all_at(&self, offset: u64, mut buf: &[u8]) -> io::Result<()> {
        use std::os::windows::fs::FileExt;
        let mut cur = offset;
        while !buf.is_empty() {
            let n = self.file.seek_write(buf, cur)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "write zero during positional write",
                ));
            }
            cur += n as u64;
            buf = &buf[n..];
        }
        Ok(())
    }

    #[cfg(unix)]
    pub fn write_all_at(&self, offset: u64, buf: &[u8]) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        self.file.write_all_at(buf, offset)
    }

    pub fn sync_all(&self) -> io::Result<()> {
        self.file.sync_all()
    }
}
