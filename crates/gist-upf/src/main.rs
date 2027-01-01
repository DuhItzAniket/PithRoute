use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use gist_upf::{GistUpf, MockFadingOracle, SessionLimits};
use pare_upf::{MagnitudePruner, PruningPolicy, SnrAdaptivePruner};
use tracing::info;

#[derive(Debug, Parser)]
#[command(
    name = "gist-upf",
    about = "Prototype UDP router that prunes split-AI tensors"
)]
struct Args {
    /// Local UDP socket address to listen for Semantic PDUs.
    #[arg(long, default_value = "127.0.0.1:9000")]
    bind: SocketAddr,

    /// Default egress edge inference server UDP address.
    #[arg(long, default_value = "127.0.0.1:9001")]
    egress: SocketAddr,

    /// Average wireless link SNR in dB (for mock fading oracle).
    #[arg(long, default_value_t = 8.0)]
    snr_db: f32,

    /// Deterministic PRNG seed for fading traces.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Pruning policy: "snr-adaptive" or "magnitude".
    #[arg(long, default_value = "snr-adaptive")]
    policy: String,

    /// Fixed pruning ratio when `--policy magnitude` is selected.
    #[arg(long, default_value_t = 0.5)]
    fixed_ratio: f32,

    /// Downstream task accuracy floor in [0.0, 1.0].
    #[arg(long, default_value_t = 0.85)]
    accuracy_floor: f32,

    /// Most sessions kept at once. Packets for further sessions are dropped.
    #[arg(long, default_value_t = 4096)]
    max_sessions: usize,

    /// Seconds without traffic after which a session may be removed.
    #[arg(long, default_value_t = 60)]
    session_idle_secs: u64,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let oracle = Arc::new(MockFadingOracle::new(args.snr_db, args.seed, true));
    let policy: Arc<dyn PruningPolicy> = match args.policy.as_str() {
        "magnitude" => Arc::new(MagnitudePruner::new(args.fixed_ratio)),
        _ => Arc::new(SnrAdaptivePruner::default()),
    };

    let upf = GistUpf::bind(args.bind, args.egress, args.accuracy_floor, oracle, policy)
        .await?
        .with_session_limits(SessionLimits {
            max_sessions: args.max_sessions,
            idle_timeout: Duration::from_secs(args.session_idle_secs),
        });
    info!(
        bind = %upf.local_addr()?,
        egress = %args.egress,
        snr_db = args.snr_db,
        policy = args.policy,
        "router started"
    );
    upf.run_forever().await?;
    Ok(())
}
