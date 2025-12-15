//! Application state shared across handlers

use open_memory_core::{Config, Result};
use open_memory_gateway::GatewayClient;
use open_memory_memory::{MemoryRouter, PufferClient, SqliteStore};
use std::sync::Arc;
use tracing::info;

/// Shared application state
pub struct AppState {
    pub config: Config,
    pub gateway: Arc<GatewayClient>,
    pub memory: Arc<MemoryRouter>,
    pub store: Arc<SqliteStore>,
    pub puffer: Arc<PufferClient>,
}

impl AppState {
    /// Create application state from configuration
    pub async fn from_config(config: Config) -> Result<Self> {
        info!("Initializing application state...");

        // Initialize SQLite store
        let store = Arc::new(SqliteStore::new(&config.server.database).await?);
        info!(path = %config.server.database.display(), "SQLite store initialized");

        // Initialize Puffer client
        let puffer = Arc::new(PufferClient::new(config.puffer.clone())?);

        // Verify puffer is reachable
        if !puffer.health_check().await? {
            return Err(open_memory_core::Error::Puffer(
                "Puffer health check failed".to_string(),
            ));
        }
        info!(url = %config.puffer.base_url, "Puffer connection verified");

        // Ensure collection exists
        puffer.ensure_collection().await?;
        info!(collection = %config.puffer.collection, "Puffer collection ready");

        // Initialize Gateway client
        let gateway = Arc::new(GatewayClient::from_config(&config)?);
        info!(provider = %config.gateway.provider, "Gateway client initialized");

        // Initialize Memory router
        let memory = Arc::new(MemoryRouter::new(store.clone(), puffer.clone(), &config).await?);
        info!("Memory router initialized");

        Ok(AppState {
            config,
            gateway,
            memory,
            store,
            puffer,
        })
    }
}
