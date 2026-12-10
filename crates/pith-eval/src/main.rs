use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use clap::Parser;
use pith_eval::{run_experiment, EvalMode};

#[derive(Debug, Parser)]
#[command(name = "pith-eval", about = "PithRoute 3-baseline SNR sweep evaluation harness")]
struct Args {
    /// Number of Semantic PDUs per SNR point.
    #[arg(long, default_value_t = 200)]
    num_pdus: u32,

    /// Deterministic PRNG seed shared across all baselines.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Optional CSV output file path (prints to stdout if omitted).
    #[arg(long)]
    output_csv: Option<PathBuf>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let snr_points = [-2.0f32, 0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0];
    let modes = [
        EvalMode::ClassicalArq,
        EvalMode::StaticCompression,
        EvalMode::PithRouteAdaptive,
    ];

    let mut out: Box<dyn Write> = match &args.output_csv {
        Some(path) => Box::new(BufWriter::new(File::create(path)?)),
        None => Box::new(std::io::stdout()),
    };

    writeln!(
        out,
        "snr_db,mode,task_accuracy,bandwidth_saved_pct,p99_latency_us,avg_retransmissions"
    )?;

    for &snr_db in &snr_points {
        for &mode in &modes {
            let res = run_experiment(snr_db, mode, args.num_pdus, args.seed);
            writeln!(
                out,
                "{:.1},{},{:.4},{:.2},{:.2},{:.3}",
                res.snr_db,
                res.mode.as_str(),
                res.task_accuracy,
                res.bandwidth_saved_pct,
                res.p99_latency_us,
                res.avg_retransmissions,
            )?;
        }
    }

    out.flush()?;
    Ok(())
}
