use super::*;

#[test]
fn map_runtime_err_preserves_chain_and_classifies_io_errors() {
    let enomem = anyhow::Error::new(std::io::Error::from_raw_os_error(libc::ENOMEM))
        .context("outer ioctl context");
    let mapped = map_runtime_err(enomem);
    assert_eq!(mapped.status, LilyAneStatus::ErrOutOfMemory);
    assert!(mapped.message.contains("outer ioctl context"));
    assert!(mapped.message.contains("Cannot allocate memory"));

    let oom_kind =
        anyhow::Error::new(std::io::Error::new(std::io::ErrorKind::OutOfMemory, "oom"))
            .context("surface alloc");
    let mapped_kind = map_runtime_err(oom_kind);
    assert_eq!(mapped_kind.status, LilyAneStatus::ErrOutOfMemory);
    assert!(mapped_kind.message.contains("surface alloc"));
    assert!(mapped_kind.message.contains("oom"));

    let ebadf = anyhow::Error::new(std::io::Error::from_raw_os_error(libc::EBADF))
        .context("sync wait");
    let mapped_io = map_runtime_err(ebadf);
    assert_eq!(mapped_io.status, LilyAneStatus::ErrIo);
    assert!(mapped_io.message.contains("sync wait"));
    assert!(mapped_io.message.contains("Bad file descriptor"));

    let unsupported =
        anyhow::anyhow!("device does not advertise capability").context("load program");
    let mapped_unsup = map_runtime_err(unsupported);
    assert_eq!(mapped_unsup.status, LilyAneStatus::ErrUnsupported);
    assert!(mapped_unsup.message.contains("load program"));
    assert!(mapped_unsup.message.contains("does not advertise"));

    let other = anyhow::anyhow!("inner failure").context("outer failure");
    let mapped_other = map_runtime_err(other);
    assert_eq!(mapped_other.status, LilyAneStatus::ErrRuntime);
    assert!(mapped_other.message.contains("outer failure"));
    assert!(mapped_other.message.contains("inner failure"));
}
