// SPDX-License-Identifier: GPL-3.0-only
//! Kokoro-82M text-to-speech backend for Super Voice.
//!
//! A subprocess backend: the daemon spawns this binary inside a hardened
//! `systemd-run --user` transient unit and drives the `/v1` contract over a
//! Unix socket. Two environment variables are the whole interface —
//! `SUPER_VOICE_BACKEND_SOCKET` names the socket to bind, `SUPER_VOICE_BACKEND_DIR`
//! the directory holding `backend.toml` and the downloaded weights.
//!
//! The sandbox shapes the design more than anything else: there is no network
//! (`PrivateNetwork=yes`) and the backend directory is mounted read-only, so
//! this process never downloads or writes a model file. The daemon fetches
//! everything named in `[[models.files]]` before the first `POST /v1/load`.
//!
//! On Windows the daemon runs it in an `AppContainer` instead, with no
//! network, and `SUPER_VOICE_BACKEND_SOCKET` names a pipe the daemon creates
//! and hands down (see `serve`). The container may read the backend directory
//! and write only its cache and scratch folders, and the folder Windows gives
//! every container, `%LOCALAPPDATA%\Packages\<container>\AC`. Inside a
//! container `std::env::temp_dir` is that folder's `Temp`, whatever `%TEMP%`
//! says, so that is where the espeak-ng data and the Japanese dictionary
//! unpack. It lasts as long as the container's profile, so each unpacks once.

mod en;
mod en_numbers;
mod en_tagger;
mod en_tokenizer;
mod espeak;
mod frames;
mod ja;
mod ja_numbers;
mod model;
mod phonemes;
mod server;
mod voices;
mod zh;
mod zh_numbers;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use hyper_util::rt::TokioIo;
use hyper_util::service::TowerToHyperService;
#[cfg(unix)]
use tokio::net::UnixListener;

/// Names the Unix socket to bind, or on Windows the pipe to serve.
const ENV_SOCKET: &str = "SUPER_VOICE_BACKEND_SOCKET";
/// Names the backend's own directory.
const ENV_DIR: &str = "SUPER_VOICE_BACKEND_DIR";
/// Windows only: the handle of the pipe instance the daemon hands down.
#[cfg(windows)]
const ENV_PIPE_HANDLE: &str = "SUPER_VOICE_BACKEND_PIPE_HANDLE";

#[tokio::main]
async fn main() -> Result<()> {
    // Asked by `just stage`, for the `build.json` it writes beside the binary.
    if std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == "--built-for")
    {
        println!("{}", server::BUILT_FOR);
        return Ok(());
    }

    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let socket_path = PathBuf::from(
        std::env::var(ENV_SOCKET).with_context(|| format!("{ENV_SOCKET} is not set"))?,
    );
    let backend_dir =
        PathBuf::from(std::env::var(ENV_DIR).with_context(|| format!("{ENV_DIR} is not set"))?);

    let state = Arc::new(server::AppState::new(backend_dir.clone()));
    let app = server::router(state);
    serve(&socket_path, &backend_dir, app).await
}

/// Serve `app` on the pathname Unix socket `socket_path`, one task per
/// connection.
#[cfg(unix)]
async fn serve(socket_path: &Path, backend_dir: &Path, app: axum::Router) -> Result<()> {
    // The socket directory is the one path the sandbox leaves writable, and a
    // stale socket from a killed unit would make `bind` fail with EADDRINUSE.
    if let Some(parent) = socket_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let _ = std::fs::remove_file(socket_path);

    let listener = UnixListener::bind(socket_path)
        .with_context(|| format!("binding {}", socket_path.display()))?;
    log::info!(
        "kokoro backend listening on {} (dir {})",
        socket_path.display(),
        backend_dir.display()
    );

    loop {
        let (stream, _) = match listener.accept().await {
            Ok(pair) => pair,
            Err(e) => {
                log::error!("accept failed: {e}");
                continue;
            }
        };
        spawn_connection(stream, app.clone());
    }
}

/// Serve `app` on the named pipe `pipe`, one task per connection.
///
/// The backend runs in an `AppContainer`, where it can make no pipe of its
/// own. The daemon creates the pipe, with an ACL for the user, `SYSTEM` and
/// the container, and hands its first instance down: the instance's handle is
/// in `SUPER_VOICE_BACKEND_PIPE_HANDLE`. This serves that instance, and makes
/// the next one each time a client connects, so one instance always waits for
/// the next client, as a listener's backlog would. The next instances join
/// the daemon's pipe and keep its ACL. A backend that asked to be the first
/// instance would be refused.
#[cfg(windows)]
async fn serve(pipe: &Path, backend_dir: &Path, app: axum::Router) -> Result<()> {
    use std::os::windows::io::RawHandle;
    use tokio::net::windows::named_pipe::NamedPipeServer;

    let handle = std::env::var(ENV_PIPE_HANDLE).with_context(|| {
        format!(
            "{ENV_PIPE_HANDLE} is not set. On Windows the daemon creates the \
             backend's pipe and hands it down"
        )
    })?;
    let handle: usize = handle
        .parse()
        .with_context(|| format!("{ENV_PIPE_HANDLE} is not a handle: {handle}"))?;
    // SAFETY: the daemon handed this handle down for this process to serve,
    // and nothing else here owns it.
    let mut next = unsafe { NamedPipeServer::from_raw_handle(handle as RawHandle) }
        .with_context(|| format!("serving the pipe {} the daemon handed down", pipe.display()))?;
    log::info!(
        "kokoro backend listening on {} (dir {})",
        pipe.display(),
        backend_dir.display()
    );

    loop {
        if let Err(e) = next.connect().await {
            // A client that left before it was let in leaves the instance
            // unusable. The next one is made before this one closes, so the
            // pipe is never without one.
            log::warn!("a client could not connect to {}: {e}", pipe.display());
            next = next_pipe_instance(pipe)?;
            continue;
        }
        let client = std::mem::replace(&mut next, next_pipe_instance(pipe)?);
        spawn_connection(client, app.clone());
    }
}

/// Make another instance of the daemon's pipe `pipe`, for the next client.
/// Only this machine's clients may connect.
#[cfg(windows)]
fn next_pipe_instance(pipe: &Path) -> Result<tokio::net::windows::named_pipe::NamedPipeServer> {
    tokio::net::windows::named_pipe::ServerOptions::new()
        .reject_remote_clients(true)
        .create(pipe)
        .with_context(|| format!("making another instance of the pipe {}", pipe.display()))
}

/// Serve one connection's HTTP/1.1 requests with `app`.
fn spawn_connection<S>(stream: S, app: axum::Router)
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let service = TowerToHyperService::new(app);
    tokio::spawn(async move {
        let io = TokioIo::new(stream);
        if let Err(e) = hyper::server::conn::http1::Builder::new()
            .serve_connection(io, service)
            .await
        {
            log::debug!("connection ended: {e}");
        }
    });
}
