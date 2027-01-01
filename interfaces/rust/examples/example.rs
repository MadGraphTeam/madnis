// Integrates a function with a trained flow. usage: cargo run --release --example example FILE
use madnis::Sampler;

fn function(x: &[f64]) -> f64 {
    let sum: f64 = x.iter().map(|x| (x - 0.4) * (x - 0.4)).sum();
    (-10.0 * sum).exp() * (1.0 + x[0])
}

// simple random number generator (SplitMix64), to avoid a dependency
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n = 1_000_000;
    let path = std::env::args().nth(1).ok_or("The name of the file is missing")?;
    let sampler = Sampler::load(path)?;
    let (dims, channels) = (sampler.dims(), sampler.channels());
    let mut state = 1;

    // evenly spaced numbers fix the number of samples per channel, which gives the smallest error
    let shift = uniform(&mut state);
    let u: Vec<f64> = (0..n).map(|i| (i as f64 + shift) / n as f64).collect();
    let r: Vec<f64> = (0..n * dims).map(|_| uniform(&mut state)).collect();
    let (mut x, mut prob) = (vec![0.0; n * dims], vec![0.0; n]);
    let mut alpha = vec![0.0; n * channels];
    let channel = sampler.select_channels(&u)?;
    sampler.sample(&r, Some(&channel), None, &mut x, &mut prob)?;
    sampler.channel_weights(&x, None, &mut alpha)?;

    // the integral is the sum of the integrals of all channels
    let mut sums = vec![(0.0, 0.0, 0.0); channels];
    for i in 0..n {
        let c = channel[i] as usize;
        let weight = alpha[i * channels + c] * function(&x[i * dims..(i + 1) * dims]) / prob[i];
        sums[c].0 += 1.0;
        sums[c].1 += weight;
        sums[c].2 += weight * weight;
    }
    let (mut integral, mut variance) = (0.0, 0.0);
    for (count, sum, sum_squares) in sums.into_iter().filter(|sums| sums.0 > 1.0) {
        let mean = sum / count;
        integral += mean;
        variance += (sum_squares / count - mean * mean) / count;
    }
    println!("integral {integral:.8} +- {:.8}", f64::sqrt(variance));
    Ok(())
}
