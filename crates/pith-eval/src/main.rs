use clap::Parser;
use pith_eval::time_process_pdu;

/// Times the packet function on one thread and prints CSV. Not a network benchmark.
#[derive(Debug, Parser)]
#[command(name = "pith-eval")]
struct Args {
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Packets per session count.
    #[arg(long, default_value_t = 4000)]
    packets: usize,
}

#[tokio::main]
async fn main() {
    let args = Args::parse();
    println!("num_sessions,packets,p50_us,p95_us,p99_us,p999_us,packets_per_sec,input_gbps,payload_saved_pct");
    for sessions in [1usize, 10, 100] {
        let r = time_process_pdu(sessions, args.packets / sessions, 6.0, args.seed).await;
        println!(
            "{},{},{:.2},{:.2},{:.2},{:.2},{:.1},{:.3},{:.2}",
            r.num_sessions,
            r.total_pdus,
            r.p50_us,
            r.p95_us,
            r.p99_us,
            r.p999_us,
            r.throughput_pdus_per_sec,
            r.input_gbps,
            r.avg_bw_saved_pct
        );
    }
}
