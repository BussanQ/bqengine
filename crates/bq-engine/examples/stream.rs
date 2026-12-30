//! cargo run --release -p bq-engine --example stream -- MODEL DRAFT
#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    use bq_engine::{Config, Engine, Event, Request};
    use std::io::Write;
    let mut paths = std::env::args_os().skip(1);
    let Some(model) = paths.next() else {
        println!("Pass the local model and an optional DFlash2 directory.");
        return Ok(());
    };
    let mut config = Config::new(model);
    config.files.draft = paths.next().map(Into::into);
    let engine = Engine::open(config)?;
    let mut output = std::io::stdout().lock();
    for event in engine.stream(Request::user("用一句话介绍杭州。").with_max_tokens(128))? {
        match event? {
            Event::Delta { text, .. } => {
                write!(output, "{text}")?;
                output.flush()?;
            }
            Event::Done { usage, metrics, .. } => eprintln!("\n{usage:?}\n{metrics:?}"),
            _ => {}
        }
    }
    engine.shutdown()
}
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("This example needs an Apple Silicon Mac.");
}
