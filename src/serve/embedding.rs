//! Common embedding runtime. A single worker owns the device. The bounded
//! inbox and connection slots are independent so slow clients cannot reserve
//! the entire inference queue. Each frontend retains its own request policy.

use anyhow::{Context, Result};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, atomic::AtomicUsize, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

pub(crate) fn worker<J: Send + 'static, T: Send + 'static>(
    capacity: usize,
    run: impl FnOnce(mpsc::Receiver<J>) -> T + Send + 'static,
) -> Result<(mpsc::SyncSender<J>, JoinHandle<T>)> {
    let (tx, rx) = mpsc::sync_channel(capacity);
    let thread = std::thread::Builder::new()
        .name("lily-embed-engine".into())
        .spawn(move || run(rx))
        .context("spawning the embedding engine thread")?;
    Ok((tx, thread))
}

/// Stop accepting on the shutdown wake-up connection. A guard moves into
/// each thread, returning its slot on completion, panic or spawn failure.
pub(crate) fn listen<F: Send + Sync + 'static>(
    listener: TcpListener,
    queue: usize,
    front: Arc<F>,
    stop: impl Fn() -> bool,
    mut busy: impl FnMut(TcpStream),
    handle: fn(&F, TcpStream),
) -> Arc<AtomicUsize> {
    let connections = Arc::new(AtomicUsize::new(0));
    let limit = super::max_connections(queue);
    for stream in listener.incoming() {
        if stop() {
            break;
        }
        let stream = match stream {
            Ok(s) => s,
            Err(error) => {
                eprintln!("accept error: {error}");
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
        };
        let Some(slot) = super::take_connection_slot(&connections, limit) else {
            busy(stream);
            continue;
        };
        let front = front.clone();
        if let Err(error) = std::thread::Builder::new()
            .name("lily-embed-http".into())
            .spawn(move || {
                let _slot = slot;
                handle(&front, stream);
            })
        {
            eprintln!("failed to spawn connection thread: {error}");
        }
    }
    connections
}
