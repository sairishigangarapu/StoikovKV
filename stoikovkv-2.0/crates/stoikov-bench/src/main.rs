//! Executable benchmark runner for StoikovKV 2.0 (`stoikov-bench`).

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--real-models") {
        let report = stoikov_bench::real_models::run_real_models_benchmark()?;
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if args.iter().any(|a| a == "--autocompact") {
        let report = stoikov_bench::run_autocompact_benchmark()?;
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if args.iter().any(|a| a == "--roofline") {
        let report = stoikov_bench::run_roofline_benchmark()?;
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if args.iter().any(|a| a == "--flash-tier") {
        let report = stoikov_bench::run_flash_tier_benchmark()?;
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if args.iter().any(|a| a == "--inference-opt") {
        let report = stoikov_bench::run_inference_opt_benchmark()?;
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if args.iter().any(|a| a == "--nemotron") {
        let report = stoikov_bench::run_nemotron_14b_benchmark()?;
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        let report = stoikov_bench::run_full_benchmark_suite()?;
        println!("{}", serde_json::to_string_pretty(&report)?);
    }
    Ok(())
}
