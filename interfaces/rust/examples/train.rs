// Trains a flow with three channels and saves it for the other example.
// usage: cargo run --release --example train FILE
use madnis::Trainer;

fn function(x: &[f64]) -> f64 {
    let sum: f64 = x.iter().map(|x| (x - 0.4) * (x - 0.4)).sum();
    (-10.0 * sum).exp() * (1.0 + x[0])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("The name of the file is missing")?;
    let mut trainer = Trainer::new(4, 3, "learning_rate=1e-3 threads=2")?;
    for step in 0..300 {
        let (x, _channel) = trainer.sample(1024)?;
        let f: Vec<f64> = x.chunks(4).map(function).collect();
        if step < 5 {
            trainer.adapt_grid(&f, None, None)?; // fast start with a VEGAS grid
            continue;
        }
        let loss = trainer.train(&f, None, None)?;
        if step % 50 == 0 {
            println!("step {step}, loss {loss:.6}");
        }
    }
    let (integral, error) = trainer.integral()?;
    println!("integral {integral:.8} +- {error:.8}");
    trainer.save(path)?;
    Ok(())
}
