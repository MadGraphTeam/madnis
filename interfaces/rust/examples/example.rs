// Integrates a function with a flow from a file. usage: cargo run --release --example example FILE
use madnis::Sampler;

fn function(x: &[f64]) -> f64 {
    let sum: f64 = x.iter().map(|x| (x - 0.4) * (x - 0.4)).sum();
    (-10.0 * sum).exp() * (1.0 + x[0])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("The name of the file is missing")?;
    let sampler = Sampler::load(path)?;
    let seed = 1; // another one for every call
    let (x, channel, weight) = sampler.generate(1_000_000, seed)?;
    let value: Vec<f64> =
        x.chunks(sampler.dims()).zip(&weight).map(|(x, weight)| weight * function(x)).collect();
    let (integral, error) = madnis::integral(&value, Some(&channel))?;
    println!("integral {integral:.8} +- {error:.8}");
    Ok(())
}
