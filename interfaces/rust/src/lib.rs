//! Samples from a trained MadNIS flow, without python. The file is written with `Integrator.export` or
//! `Flow.export` in python.
//!
//! Arrays are stored sample by sample, i.e. `x[i * dims + j]` is component `j` of sample `i`. All
//! functions compute the results in the precision of their arguments, which is `f32` or `f64`.
//!
//! For one channel, the integral of f is the mean of `f(x) / prob`. For several channels, it is the sum
//! over the channels of the mean of `alpha * f(x) / prob`, with the channel weight `alpha`.

use std::ffi::{c_char, c_int, CStr, CString};
use std::fmt;
use std::path::Path;
use std::ptr::{null, null_mut, NonNull};

use private::{Evaluate, Raw, Weights};

extern "C" {
    fn madnis_load(path: *const c_char, sampler: *mut *mut Raw) -> c_int;
    fn madnis_free(sampler: *mut Raw);
    fn madnis_error() -> *const c_char;
    fn madnis_set_threads(sampler: *mut Raw, threads: c_int);
    fn madnis_dims(sampler: *const Raw) -> c_int;
    fn madnis_condition_dims(sampler: *const Raw) -> c_int;
    fn madnis_channels(sampler: *const Raw) -> c_int;
    fn madnis_weight_dims(sampler: *const Raw) -> c_int;
    fn madnis_channel_probs(sampler: *const Raw, probs: *mut f64);
    fn madnis_select_channels(sampler: *const Raw, n: i64, r: *const f64, channel: *mut i64) -> c_int;
}

/// Description of what went wrong
#[derive(Debug, Clone, PartialEq)]
pub struct Error(String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

fn check(error: c_int) -> Result<(), Error> {
    if error == 0 {
        return Ok(());
    }
    // the message is stored separately for every thread
    let message = unsafe { CStr::from_ptr(madnis_error()) };
    Err(Error(message.to_string_lossy().into_owned()))
}

fn check_size(name: &str, size: usize, expected: usize) -> Result<(), Error> {
    if size == expected {
        return Ok(());
    }
    Err(Error(format!("Expected {expected} elements in {name}, but got {size}")))
}

mod private {
    use std::ffi::c_int;

    #[repr(C)]
    pub struct Raw {
        _private: [u8; 0],
    }

    pub type Evaluate<T> =
        unsafe extern "C" fn(*const Raw, i64, *const T, *const i64, *const T, *mut T, *mut T) -> c_int;
    pub type Weights<T> = unsafe extern "C" fn(*const Raw, i64, *const T, *const T, *mut T) -> c_int;

    /// Functions of the library for one floating point type
    pub trait Functions: Sized {
        const SAMPLE: Evaluate<Self>;
        const PROB: Evaluate<Self>;
        const WEIGHTS: Weights<Self>;
    }
}

/// Floating point types `f32` and `f64`
pub trait Real: private::Functions + Copy {}

macro_rules! real {
    ($type:ty, $sample:ident, $prob:ident, $weights:ident) => {
        extern "C" {
            fn $sample(
                sampler: *const Raw, n: i64, r: *const $type, channel: *const i64, c: *const $type,
                x: *mut $type, prob: *mut $type,
            ) -> c_int;
            fn $prob(
                sampler: *const Raw, n: i64, x: *const $type, channel: *const i64, c: *const $type,
                r: *mut $type, prob: *mut $type,
            ) -> c_int;
            fn $weights(
                sampler: *const Raw, n: i64, y: *const $type, prior: *const $type, alpha: *mut $type,
            ) -> c_int;
        }
        impl private::Functions for $type {
            const SAMPLE: Evaluate<$type> = $sample;
            const PROB: Evaluate<$type> = $prob;
            const WEIGHTS: Weights<$type> = $weights;
        }
        impl Real for $type {}
    };
}
real!(f64, madnis_sample, madnis_prob, madnis_channel_weights);
real!(f32, madnis_sample_f32, madnis_prob_f32, madnis_channel_weights_f32);

/// Trained flow
pub struct Sampler {
    raw: NonNull<Raw>,
}

// the library never changes the sampler, except in set_threads, which needs a mutable reference
unsafe impl Send for Sampler {}
unsafe impl Sync for Sampler {}

impl Drop for Sampler {
    fn drop(&mut self) {
        unsafe { madnis_free(self.raw.as_ptr()) }
    }
}

impl Sampler {
    /// Loads a flow from a file
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path = path.as_ref().to_str().and_then(|path| CString::new(path).ok());
        let path = path.ok_or_else(|| Error("The path is not valid".into()))?;
        let mut raw = null_mut();
        check(unsafe { madnis_load(path.as_ptr(), &mut raw) })?;
        NonNull::new(raw).map(|raw| Self { raw }).ok_or_else(|| Error("Could not load the flow".into()))
    }

    /// Sets the number of threads used by every call, which is 1 by default
    pub fn set_threads(&mut self, threads: usize) {
        unsafe { madnis_set_threads(self.raw.as_ptr(), threads.min(1 << 16) as c_int) }
    }

    /// Dimension of the samples
    pub fn dims(&self) -> usize {
        unsafe { madnis_dims(self.raw.as_ptr()) as usize }
    }

    /// Dimension of the condition, or 0
    pub fn condition_dims(&self) -> usize {
        unsafe { madnis_condition_dims(self.raw.as_ptr()) as usize }
    }

    /// Number of channels
    pub fn channels(&self) -> usize {
        unsafe { madnis_channels(self.raw.as_ptr()) as usize }
    }

    /// Input dimension of the channel weight network, or 0
    pub fn weight_dims(&self) -> usize {
        unsafe { madnis_weight_dims(self.raw.as_ptr()) as usize }
    }

    /// Probabilities to select the channels
    pub fn channel_probs(&self) -> Vec<f64> {
        let mut probs = vec![0.0; self.channels()];
        unsafe { madnis_channel_probs(self.raw.as_ptr(), probs.as_mut_ptr()) };
        probs
    }

    /// Selects one channel for every uniform random number in `r`
    pub fn select_channels(&self, r: &[f64]) -> Result<Vec<i64>, Error> {
        let mut channel = vec![0; r.len()];
        let n = r.len() as i64;
        check(unsafe { madnis_select_channels(self.raw.as_ptr(), n, r.as_ptr(), channel.as_mut_ptr()) })?;
        Ok(channel)
    }

    /// Maps uniform random numbers `r` to samples `x`, both with `n * dims` elements, and writes the
    /// probability densities for the given channels to `prob`, with `n` elements. `channel` contains `n`
    /// elements and can be `None` for one channel, and the condition `c` has `n * condition_dims` elements.
    pub fn sample<T: Real>(
        &self, r: &[T], channel: Option<&[i64]>, c: Option<&[T]>, x: &mut [T], prob: &mut [T],
    ) -> Result<(), Error> {
        self.evaluate(T::SAMPLE, r, channel, c, x, prob)
    }

    /// Maps samples `x` to uniform random numbers `r`. This is the inverse of `sample`
    pub fn prob<T: Real>(
        &self, x: &[T], channel: Option<&[i64]>, c: Option<&[T]>, r: &mut [T], prob: &mut [T],
    ) -> Result<(), Error> {
        self.evaluate(T::PROB, x, channel, c, r, prob)
    }

    fn evaluate<T: Real>(
        &self, function: Evaluate<T>, input: &[T], channel: Option<&[i64]>, c: Option<&[T]>,
        output: &mut [T], prob: &mut [T],
    ) -> Result<(), Error> {
        let n = prob.len();
        check_size("the input", input.len(), n * self.dims())?;
        check_size("the output", output.len(), n * self.dims())?;
        if let Some(channel) = channel {
            check_size("channel", channel.len(), n)?;
        }
        if let Some(c) = c {
            check_size("c", c.len(), n * self.condition_dims())?;
        }
        check(unsafe {
            function(
                self.raw.as_ptr(), n as i64, input.as_ptr(), channel.map_or(null(), |v| v.as_ptr()),
                c.map_or(null(), |v| v.as_ptr()), output.as_mut_ptr(), prob.as_mut_ptr(),
            )
        })
    }

    /// Normalized channel weights `alpha` with `n * channels` elements. `y` is the input of the channel
    /// weight network with `n * weight_dims` elements, and `prior` contains `n * channels` prior weights.
    pub fn channel_weights<T: Real>(
        &self, y: &[T], prior: Option<&[T]>, alpha: &mut [T],
    ) -> Result<(), Error> {
        let n = alpha.len() / self.channels();
        check_size("alpha", alpha.len(), n * self.channels())?;
        if self.weight_dims() > 0 {
            check_size("y", y.len(), n * self.weight_dims())?;
        }
        if let Some(prior) = prior {
            check_size("prior", prior.len(), alpha.len())?;
        }
        let prior = prior.map_or(null(), |v| v.as_ptr());
        check(unsafe { T::WEIGHTS(self.raw.as_ptr(), n as i64, y.as_ptr(), prior, alpha.as_mut_ptr()) })
    }
}
