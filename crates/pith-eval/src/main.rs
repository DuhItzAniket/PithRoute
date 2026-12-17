use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use clap::Parser;
use gist_upf::FadingModel;
use pith_eval::{run_experiment, run_gist_upf_stress, EvalMode};

#[derive(Debug, Parser)]
#[command(
    name = "pith-eval",
    about = "PithRoute 5-policy ablation sweep & multi-session GistUPF tail-latency benchmark"
)]
struct Args {
    /// Number of Semantic PDUs per SNR point.
    #[arg(long, default_value_t = 200)]
    num_pdus: u32,

    /// Deterministic PRNG seed shared across all baselines.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Fading channel model: "rayleigh", "tdl-c", or "awgn".
    #[arg(long, default_value = "tdl-c")]
    channel: String,

    /// Optional CSV output file path for the SNR ablation sweep (prints to stdout if omitted).
    #[arg(long)]
    output_csv: Option<PathBuf>,

    /// Optional CSV output file path for the multi-session GistUPF tail-latency stress test.
    #[arg(long)]
    stress_csv: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let fading_model = match args.channel.to_lowercase().as_str() {
        "awgn" => FadingModel::Awgn,
        "rayleigh" => FadingModel::Rayleigh,
        _ => FadingModel::TdlC,
    };

    let snr_points = [-2.0f32, 0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0];

    let mut out: Box<dyn Write> = match &args.output_csv {
        Some(path) => Box::new(BufWriter::new(File::create(path)?)),
        None => Box::new(std::io::stdout()),
    };

    writeln!(
        out,
        "snr_db,channel,mode,task_accuracy,acc_ci95,bandwidth_saved_pct,p50_latency_us,p99_latency_us,avg_retransmissions"
    )?;

    for &snr_db in &snr_points {
        for &mode in &EvalMode::ALL {
            let res = run_experiment(snr_db, mode, fading_model, args.num_pdus, args.seed);
            writeln!(
                out,
                "{:.1},{},{},{:.4},{:.4},{:.2},{:.2},{:.2},{:.3}",
                res.snr_db,
                args.channel,
                res.mode.as_str(),
                res.task_accuracy,
                res.acc_ci95,
                res.bandwidth_saved_pct,
                res.p50_latency_us,
                res.p99_latency_us,
                res.avg_retransmissions,
            )?;
        }
    }
    out.flush()?;

    if let Some(stress_path) = &args.stress_csv {
        let mut s_out = BufWriter::new(File::create(stress_path)?);
        writeln!(
            s_out,
            "num_sessions,total_pdus,p50_us,p95_us,p99_us,p999_us,throughput_pdus_per_sec,throughput_gbps,avg_bw_saved_pct"
        )?;
        for &(sessions, per_sess) in &[(1usize, 1000usize), (10, 200), (100, 40)] {
            let sr = run_gist_upf_stress(sessions, per_sess, 6.0, args.seed).await;
            writeln!(
                s_out,
                "{},{},{:.2},{:.2},{:.2},{:.2},{:.1},{:.3},{:.2}",
                sr.num_sessions,
                sr.total_pdus,
                sr.p50_us,
                sr.p95_us,
                sr.p99_us,
                sr.p999_us,
                sr.throughput_pdus_per_sec,
                sr.throughput_gbps,
                sr.avg_bw_saved_pct,
            )?;
        }
        s_out.flush()?;
    }

    Ok(())
}
