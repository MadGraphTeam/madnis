//! Trains MadNIS flows and samples from them, without python. The flow of a [`Sampler`] comes from a
//! [`Trainer`], or from a file that was written by a trainer or with `Integrator.export` or `Flow.export`
//! in python.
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
    fn madnis_generate(
        sampler: *const Raw, n: i64, seed: u64, x: *mut f64, channel: *mut i64, weight: *mut f64,
    ) -> c_int;
    fn madnis_integral(
        n: i64, channel: *const i64, value: *const f64, integral: *mut f64, error: *mut f64,
    ) -> c_int;
    fn madnis_channel_probs(sampler: *const Raw, probs: *mut f64);
    fn madnis_select_channels(sampler: *const Raw, n: i64, r: *const f64, channel: *mut i64) -> c_int;

    fn madnis_trainer_create(
        dims: c_int, channels: c_int, options: *const c_char, trainer: *mut *mut RawTrainer,
    ) -> c_int;
    fn madnis_trainer_load(
        path: *const c_char, options: *const c_char, trainer: *mut *mut RawTrainer,
    ) -> c_int;
    fn madnis_trainer_free(trainer: *mut RawTrainer);
    fn madnis_trainer_dims(trainer: *const RawTrainer) -> c_int;
    fn madnis_trainer_channels(trainer: *const RawTrainer) -> c_int;
    fn madnis_trainer_weight_dims(trainer: *const RawTrainer) -> c_int;
    fn madnis_trainer_set_learning_rate(trainer: *mut RawTrainer, learning_rate: f64);
    fn madnis_trainer_sample(trainer: *mut RawTrainer, n: i64, x: *mut f64, channel: *mut i64) -> c_int;
    fn madnis_trainer_train(
        trainer: *mut RawTrainer, n: i64, f: *const f64, y: *const f64, prior: *const f64, loss: *mut f64,
    ) -> c_int;
    fn madnis_trainer_adapt_grid(
        trainer: *mut RawTrainer, n: i64, f: *const f64, y: *const f64, prior: *const f64,
    ) -> c_int;
    fn madnis_trainer_replay(trainer: *mut RawTrainer, n: i64, loss: *mut f64) -> c_int;
    fn madnis_trainer_integral(trainer: *const RawTrainer, integral: *mut f64, error: *mut f64) -> c_int;
    fn madnis_trainer_sampler(trainer: *const RawTrainer, sampler: *mut *mut Raw) -> c_int;
    fn madnis_trainer_save(trainer: *const RawTrainer, path: *const c_char) -> c_int;
}

#[repr(C)]
struct RawTrainer {
    _private: [u8; 0],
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

fn c_string(text: &str) -> Result<CString, Error> {
    CString::new(text).map_err(|_| Error("The text contains a zero byte".into()))
}

fn c_path(path: &Path) -> Result<CString, Error> {
    c_string(path.to_str().ok_or_else(|| Error("The path is not valid".into()))?)
}

fn not_null<T>(raw: *mut T) -> Result<NonNull<T>, Error> {
    NonNull::new(raw).ok_or_else(|| Error("Could not create the flow".into()))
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

/// Integral and its error for the points from `Sampler::generate`, where `value` is the weight multiplied by
/// the function. Without the channels, the error is too large for a flow with several channels
pub fn integral(value: &[f64], channel: Option<&[i64]>) -> Result<(f64, f64), Error> {
    if let Some(channel) = channel {
        check_size("channel", channel.len(), value.len())?;
    }
    let (mut integral, mut error) = (0.0, 0.0);
    let channel = channel.map_or(null(), |v| v.as_ptr());
    check(unsafe { madnis_integral(value.len() as i64, channel, value.as_ptr(), &mut integral, &mut error) })?;
    Ok((integral, error))
}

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
        let path = c_path(path.as_ref())?;
        let mut raw = null_mut();
        check(unsafe { madnis_load(path.as_ptr(), &mut raw) })?;
        Ok(Self { raw: not_null(raw)? })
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

    /// Generates `n` points, and returns the points, with `n * dims` elements, their channels and their
    /// weights. The integral of `f` is the mean of `weight * f(x)`. The points are sorted by channel, so always
    /// use all of them. The same seed gives the same points
    pub fn generate(&self, n: usize, seed: u64) -> Result<(Vec<f64>, Vec<i64>, Vec<f64>), Error> {
        let (mut x, mut channel, mut weight) = (vec![0.0; n * self.dims()], vec![0; n], vec![0.0; n]);
        let raw = self.raw.as_ptr();
        check(unsafe {
            madnis_generate(raw, n as i64, seed, x.as_mut_ptr(), channel.as_mut_ptr(), weight.as_mut_ptr())
        })?;
        Ok((x, channel, weight))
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

/// Training of a flow. In every step, the program samples points, evaluates its function, and gives the
/// values to `train`.
pub struct Trainer {
    raw: NonNull<RawTrainer>,
}

// a trainer can be moved to another thread, but not be used by several ones at the same time
unsafe impl Send for Trainer {}

impl Drop for Trainer {
    fn drop(&mut self) {
        unsafe { madnis_trainer_free(self.raw.as_ptr()) }
    }
}

impl Trainer {
    /// Creates a new flow. The options are a list like `"units=64 learning_rate=3e-4"`, see
    /// `madnis/native/madnis.h`
    pub fn new(dims: usize, channels: usize, options: &str) -> Result<Self, Error> {
        let options = c_string(options)?;
        let size = |value| c_int::try_from(value).map_err(|_| Error(format!("{value} is too large")));
        let mut raw = null_mut();
        check(unsafe { madnis_trainer_create(size(dims)?, size(channels)?, options.as_ptr(), &mut raw) })?;
        Ok(Self { raw: not_null(raw)? })
    }

    /// Continues the training of a flow from a file
    pub fn load(path: impl AsRef<Path>, options: &str) -> Result<Self, Error> {
        let (path, options) = (c_path(path.as_ref())?, c_string(options)?);
        let mut raw = null_mut();
        check(unsafe { madnis_trainer_load(path.as_ptr(), options.as_ptr(), &mut raw) })?;
        Ok(Self { raw: not_null(raw)? })
    }

    /// Dimension of the points
    pub fn dims(&self) -> usize {
        unsafe { madnis_trainer_dims(self.raw.as_ptr()) as usize }
    }

    /// Number of channels
    pub fn channels(&self) -> usize {
        unsafe { madnis_trainer_channels(self.raw.as_ptr()) as usize }
    }

    /// Input dimension of the channel weight network, or 0
    pub fn weight_dims(&self) -> usize {
        unsafe { madnis_trainer_weight_dims(self.raw.as_ptr()) as usize }
    }

    pub fn set_learning_rate(&mut self, learning_rate: f64) {
        unsafe { madnis_trainer_set_learning_rate(self.raw.as_ptr(), learning_rate) }
    }

    /// Samples `n` points for the next training step, with the same number of points in every channel.
    /// Returns the points with `n * dims` elements, and their channels
    pub fn sample(&mut self, n: usize) -> Result<(Vec<f64>, Vec<i64>), Error> {
        let (mut x, mut channel) = (vec![0.0; n * self.dims()], vec![0; n]);
        check(unsafe {
            madnis_trainer_sample(self.raw.as_ptr(), n as i64, x.as_mut_ptr(), channel.as_mut_ptr())
        })?;
        Ok((x, channel))
    }

    /// Does one training step for the values `f` of the function at these points, and returns the loss. `y`
    /// is the input of the channel weight network with `n * weight_dims` elements, or `None` if it is `x`.
    /// `prior` contains `n * channels` prior channel weights.
    pub fn train(&mut self, f: &[f64], y: Option<&[f64]>, prior: Option<&[f64]>) -> Result<f64, Error> {
        let (n, y, prior) = self.pointers(f, y, prior)?;
        let mut loss = 0.0;
        check(unsafe { madnis_trainer_train(self.raw.as_ptr(), n, f.as_ptr(), y, prior, &mut loss) })?;
        Ok(loss)
    }

    /// Adapts a VEGAS grid to these points and initializes the flow with it, which needs much less points than
    /// the training. This can only be done for a new flow, in the first steps instead of `train`. The points
    /// for the next step are then sampled with the grid
    pub fn adapt_grid(&mut self, f: &[f64], y: Option<&[f64]>, prior: Option<&[f64]>) -> Result<(), Error> {
        let (n, y, prior) = self.pointers(f, y, prior)?;
        check(unsafe { madnis_trainer_adapt_grid(self.raw.as_ptr(), n, f.as_ptr(), y, prior) })
    }

    fn pointers(
        &self, f: &[f64], y: Option<&[f64]>, prior: Option<&[f64]>,
    ) -> Result<(i64, *const f64, *const f64), Error> {
        let n = f.len();
        if let Some(y) = y {
            check_size("y", y.len(), n * self.weight_dims())?;
        }
        if let Some(prior) = prior {
            check_size("prior", prior.len(), n * self.channels())?;
        }
        Ok((n as i64, y.map_or(null(), |v| v.as_ptr()), prior.map_or(null(), |v| v.as_ptr())))
    }

    /// Does one training step with `n` stored points of former steps, and returns the loss. This needs the
    /// option `buffer`
    pub fn replay(&mut self, n: usize) -> Result<f64, Error> {
        let mut loss = 0.0;
        check(unsafe { madnis_trainer_replay(self.raw.as_ptr(), n as i64, &mut loss) })?;
        Ok(loss)
    }

    /// Integral and its error from the last training steps
    pub fn integral(&self) -> Result<(f64, f64), Error> {
        let (mut integral, mut error) = (0.0, 0.0);
        check(unsafe { madnis_trainer_integral(self.raw.as_ptr(), &mut integral, &mut error) })?;
        Ok((integral, error))
    }

    /// Sampler with the current flow, which does not change if the training continues
    pub fn sampler(&self) -> Result<Sampler, Error> {
        let mut raw = null_mut();
        check(unsafe { madnis_trainer_sampler(self.raw.as_ptr(), &mut raw) })?;
        Ok(Sampler { raw: not_null(raw)? })
    }

    /// Saves the current flow in a file
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        let path = c_path(path.as_ref())?;
        check(unsafe { madnis_trainer_save(self.raw.as_ptr(), path.as_ptr()) })
    }
}
