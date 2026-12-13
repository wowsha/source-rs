//! Viewer binary. M0 is a stub: the real map viewer starts at M1.

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    tracing::info!("source-rs {} (M0 stub)", env!("CARGO_PKG_VERSION"));
    Ok(())
}
