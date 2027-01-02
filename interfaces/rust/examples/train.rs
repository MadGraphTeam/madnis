// Trains a flow with three channels, integrates the function and saves the flow.
// usage: cargo run --release --example train FILE
use madnis::Trainer;

const DIMS: usize = 4;

fn function(x: &[f64]) -> f64 {
    let sum: f64 = x.iter().map(|x| (x - 0.4) * (x - 0.4)).sum();
    (-10.0 * sum).exp() * (1.0 + x[0])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("The name of the file is missing")?;
    let channels = 3;
    let mut trainer = Trainer::new(DIMS, channels, "threads=2")?;
    for step in 0..300 {
        let (x, _channel) = trainer.sample(1024)?;
        let f: Vec<f64> = x.chunks(DIMS).map(function).collect();
        if step < 5 {
            trainer.adapt_grid(&f, None, None)?; // fast start with a VEGAS grid
            continue;
        }
        let loss = trainer.train(&f, None, None)?;
        if step % 50 == 0 {
            println!("step {step}, loss {loss:.6}");
        }
    }
    trainer.save(path)?;

    // the integral is the mean of the values
    let seed = 1; // another one for every call
    let (x, channel, weight) = trainer.sampler()?.generate(1_000_000, seed)?;
    let value: Vec<f64> = x.chunks(DIMS).zip(&weight).map(|(x, weight)| weight * function(x)).collect();
    let (integral, error) = madnis::integral(&value, Some(&channel))?;
    println!("integral {integral:.8} +- {error:.8}");
    Ok(())
}
