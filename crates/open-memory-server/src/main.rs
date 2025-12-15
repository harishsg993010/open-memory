//! open-memory server entry point

use open_memory_core::Config;
use open_memory_server::{create_router, AppState};
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::net::TcpListener;
use tracing::{error, info};
use tracing_subscriber::{fmt, layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

#[tokio::main]
async fn main() {
    // Initialize tracing
    tracing_subscriber::registry()
        .with(EnvFilter::try_from_default_env().unwrap_or_else(|_| {
            "open_memory=debug,open_memory_server=debug,open_memory_memory=debug,tower_http=debug"
                .into()
        }))
        .with(fmt::layer().with_target(true).with_thread_ids(true))
        .init();

    info!(
        version = env!("CARGO_PKG_VERSION"),
        "Starting open-memory server"
    );

    // Load configuration
    let config = match Config::from_env() {
        Ok(c) => c,
        Err(e) => {
            error!(error = %e, "Failed to load configuration");
            std::process::exit(1);
        }
    };

    info!(
        bind = %config.server.bind,
        database = %config.server.database.display(),
        puffer_url = %config.puffer.base_url,
        provider = %config.gateway.provider,
        "Configuration loaded"
    );

    // Initialize application state
    let state = match AppState::from_config(config.clone()).await {
        Ok(s) => Arc::new(s),
        Err(e) => {
            error!(error = %e, "Failed to initialize application state");
            std::process::exit(1);
        }
    };

    // Create router
    let app = create_router(state);

    // Parse bind address
    let addr: SocketAddr = config.server.bind.parse().unwrap_or_else(|e| {
        error!(error = %e, bind = %config.server.bind, "Invalid bind address");
        std::process::exit(1);
    });

    // Start server
    info!(addr = %addr, "Server listening");

    let listener = TcpListener::bind(addr).await.unwrap_or_else(|e| {
        error!(error = %e, addr = %addr, "Failed to bind");
        std::process::exit(1);
    });

    axum::serve(listener, app).await.unwrap_or_else(|e| {
        error!(error = %e, "Server error");
        std::process::exit(1);
    });
}
