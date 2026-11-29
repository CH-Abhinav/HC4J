//! `hc4x` — standalone zero-CUDA portable GPU LLM CLI, OpenAI server, and benchmark tool.

use std::env;
use std::process;

use hc4x_cli::args::{CliAction, help_text, parse_args};
use hc4x_cli::{cmd_bench, cmd_info, cmd_run, cmd_serve};

fn run_main() -> Result<(), String> {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    match parse_args(&raw_args)? {
        CliAction::Help => {
            print!("{}", help_text());
            Ok(())
        }
        CliAction::Version => {
            println!("hc4x {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        CliAction::Info => cmd_info::run_info(),
        CliAction::Run(run_args) => cmd_run::execute_run(&run_args),
        CliAction::Serve(serve_args) => cmd_serve::execute_serve(&serve_args),
        CliAction::Bench(bench_args) => cmd_bench::execute_bench(&bench_args),
    }
}

fn main() {
    if let Err(err) = run_main() {
        eprintln!("hc4x error: {err}");
        process::exit(1);
    }
}
