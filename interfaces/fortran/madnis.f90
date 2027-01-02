! Trains MadNIS flows and samples from them, see madnis/native/madnis.h for the definition of all arguments
! and for the options of the training.
!
! Arrays have the shape (components, samples), and channels are counted from one. All subroutines have
! the optional argument ierr, which is not zero if something went wrong. Without it, the program is
! stopped with an error message. madnis_error_message returns the message of the last error.
module madnis
   use, intrinsic :: iso_c_binding
   use, intrinsic :: iso_fortran_env, only: error_unit
   implicit none
   private
   public :: madnis_sampler, madnis_trainer, madnis_integral, madnis_error_message

   type :: madnis_sampler
      type(c_ptr), private :: handle = c_null_ptr
      integer :: dims = 0           ! dimension of x
      integer :: condition_dims = 0 ! dimension of the condition c, or 0
      integer :: channels = 0       ! number of channels
      integer :: weight_dims = 0    ! input dimension of the channel weights, or 0
   contains
      procedure :: load
      procedure :: free
      procedure :: set_threads
      procedure :: generate
      procedure :: channel_probs
      procedure :: select_channels
      procedure, private :: sample_f64, sample_f32, prob_f64, prob_f32, weights_f64, weights_f32
      generic :: sample => sample_f64, sample_f32
      generic :: prob => prob_f64, prob_f32
      generic :: channel_weights => weights_f64, weights_f32
   end type

   type :: madnis_trainer
      type(c_ptr), private :: handle = c_null_ptr
      integer :: dims = 0        ! dimension of x
      integer :: channels = 0    ! number of channels
      integer :: weight_dims = 0 ! input dimension of the channel weights, or 0
   contains
      procedure :: create => trainer_create
      procedure :: load => trainer_load
      procedure :: free => trainer_free
      procedure :: set_learning_rate => trainer_set_learning_rate
      procedure :: sample => trainer_sample
      procedure :: adapt_grid => trainer_adapt_grid
      procedure :: train => trainer_train
      procedure :: replay => trainer_replay
      procedure :: integral => trainer_integral
      procedure :: get_sampler => trainer_get_sampler
      procedure :: save => trainer_save
      procedure, private :: start => trainer_start
   end type

   interface
      integer(c_int) function c_load(path, sampler) bind(c, name="madnis_load")
         import
         character(kind=c_char), intent(in) :: path(*)
         type(c_ptr), intent(out) :: sampler
      end function
      subroutine c_free(sampler) bind(c, name="madnis_free")
         import
         type(c_ptr), value :: sampler
      end subroutine
      type(c_ptr) function c_error() bind(c, name="madnis_error")
         import
      end function
      subroutine c_set_threads(sampler, threads) bind(c, name="madnis_set_threads")
         import
         type(c_ptr), value :: sampler
         integer(c_int), value :: threads
      end subroutine
      integer(c_int) function c_dims(sampler) bind(c, name="madnis_dims")
         import
         type(c_ptr), value :: sampler
      end function
      integer(c_int) function c_condition_dims(sampler) bind(c, name="madnis_condition_dims")
         import
         type(c_ptr), value :: sampler
      end function
      integer(c_int) function c_channels(sampler) bind(c, name="madnis_channels")
         import
         type(c_ptr), value :: sampler
      end function
      integer(c_int) function c_weight_dims(sampler) bind(c, name="madnis_weight_dims")
         import
         type(c_ptr), value :: sampler
      end function
      integer(c_int) function c_generate(sampler, n, seed, x, channel, weight) bind(c, name="madnis_generate")
         import
         type(c_ptr), value :: sampler
         integer(c_int64_t), value :: n, seed
         real(c_double), intent(out) :: x(*), weight(*)
         integer(c_int64_t), intent(out) :: channel(*)
      end function
      integer(c_int) function c_integral(n, channel, value, integral, error) bind(c, name="madnis_integral")
         import
         integer(c_int64_t), value :: n
         type(c_ptr), value :: channel
         real(c_double), intent(in) :: value(*)
         real(c_double), intent(out) :: integral, error
      end function
      subroutine c_channel_probs(sampler, probs) bind(c, name="madnis_channel_probs")
         import
         type(c_ptr), value :: sampler
         real(c_double), intent(out) :: probs(*)
      end subroutine
      integer(c_int) function c_select_channels(sampler, n, r, channel) bind(c, name="madnis_select_channels")
         import
         type(c_ptr), value :: sampler
         integer(c_int64_t), value :: n
         real(c_double), intent(in) :: r(*)
         integer(c_int64_t), intent(out) :: channel(*)
      end function
      integer(c_int) function c_sample_f64(sampler, n, in, channel, c, out, prob) bind(c, name="madnis_sample")
         import
         type(c_ptr), value :: sampler, channel, c
         integer(c_int64_t), value :: n
         real(c_double), intent(in) :: in(*)
         real(c_double), intent(out) :: out(*), prob(*)
      end function
      integer(c_int) function c_prob_f64(sampler, n, in, channel, c, out, prob) bind(c, name="madnis_prob")
         import
         type(c_ptr), value :: sampler, channel, c
         integer(c_int64_t), value :: n
         real(c_double), intent(in) :: in(*)
         real(c_double), intent(out) :: out(*), prob(*)
      end function
      integer(c_int) function c_weights_f64(sampler, n, y, prior, alpha) bind(c, name="madnis_channel_weights")
         import
         type(c_ptr), value :: sampler, prior
         integer(c_int64_t), value :: n
         real(c_double), intent(in) :: y(*)
         real(c_double), intent(out) :: alpha(*)
      end function
      integer(c_int) function c_sample_f32(sampler, n, in, channel, c, out, prob) bind(c, name="madnis_sample_f32")
         import
         type(c_ptr), value :: sampler, channel, c
         integer(c_int64_t), value :: n
         real(c_float), intent(in) :: in(*)
         real(c_float), intent(out) :: out(*), prob(*)
      end function
      integer(c_int) function c_prob_f32(sampler, n, in, channel, c, out, prob) bind(c, name="madnis_prob_f32")
         import
         type(c_ptr), value :: sampler, channel, c
         integer(c_int64_t), value :: n
         real(c_float), intent(in) :: in(*)
         real(c_float), intent(out) :: out(*), prob(*)
      end function
      integer(c_int) function c_weights_f32(sampler, n, y, prior, alpha) bind(c, name="madnis_channel_weights_f32")
         import
         type(c_ptr), value :: sampler, prior
         integer(c_int64_t), value :: n
         real(c_float), intent(in) :: y(*)
         real(c_float), intent(out) :: alpha(*)
      end function
      integer(c_int) function c_trainer_create(dims, channels, options, trainer) bind(c, name="madnis_trainer_create")
         import
         integer(c_int), value :: dims, channels
         character(kind=c_char), intent(in) :: options(*)
         type(c_ptr), intent(out) :: trainer
      end function
      integer(c_int) function c_trainer_load(path, options, trainer) bind(c, name="madnis_trainer_load")
         import
         character(kind=c_char), intent(in) :: path(*), options(*)
         type(c_ptr), intent(out) :: trainer
      end function
      subroutine c_trainer_free(trainer) bind(c, name="madnis_trainer_free")
         import
         type(c_ptr), value :: trainer
      end subroutine
      integer(c_int) function c_trainer_dims(trainer) bind(c, name="madnis_trainer_dims")
         import
         type(c_ptr), value :: trainer
      end function
      integer(c_int) function c_trainer_channels(trainer) bind(c, name="madnis_trainer_channels")
         import
         type(c_ptr), value :: trainer
      end function
      integer(c_int) function c_trainer_weight_dims(trainer) bind(c, name="madnis_trainer_weight_dims")
         import
         type(c_ptr), value :: trainer
      end function
      subroutine c_trainer_set_learning_rate(trainer, rate) bind(c, name="madnis_trainer_set_learning_rate")
         import
         type(c_ptr), value :: trainer
         real(c_double), value :: rate
      end subroutine
      integer(c_int) function c_trainer_sample(trainer, n, x, channel) bind(c, name="madnis_trainer_sample")
         import
         type(c_ptr), value :: trainer
         integer(c_int64_t), value :: n
         real(c_double), intent(out) :: x(*)
         integer(c_int64_t), intent(out) :: channel(*)
      end function
      integer(c_int) function c_trainer_train(trainer, n, f, y, prior, loss) bind(c, name="madnis_trainer_train")
         import
         type(c_ptr), value :: trainer, y, prior
         integer(c_int64_t), value :: n
         real(c_double), intent(in) :: f(*)
         real(c_double), intent(out) :: loss
      end function
      integer(c_int) function c_trainer_adapt_grid(trainer, n, f, y, prior) bind(c, name="madnis_trainer_adapt_grid")
         import
         type(c_ptr), value :: trainer, y, prior
         integer(c_int64_t), value :: n
         real(c_double), intent(in) :: f(*)
      end function
      integer(c_int) function c_trainer_replay(trainer, n, loss) bind(c, name="madnis_trainer_replay")
         import
         type(c_ptr), value :: trainer
         integer(c_int64_t), value :: n
         real(c_double), intent(out) :: loss
      end function
      integer(c_int) function c_trainer_integral(trainer, integral, error) bind(c, name="madnis_trainer_integral")
         import
         type(c_ptr), value :: trainer
         real(c_double), intent(out) :: integral, error
      end function
      integer(c_int) function c_trainer_sampler(trainer, sampler) bind(c, name="madnis_trainer_sampler")
         import
         type(c_ptr), value :: trainer
         type(c_ptr), intent(out) :: sampler
      end function
      integer(c_int) function c_trainer_save(trainer, path) bind(c, name="madnis_trainer_save")
         import
         type(c_ptr), value :: trainer
         character(kind=c_char), intent(in) :: path(*)
      end function
   end interface

   character(len=:), allocatable :: message
!$omp threadprivate(message)

contains

   function madnis_error_message() result(text)
      character(len=:), allocatable :: text
      text = ""
      if (allocated(message)) text = message
   end function

   ! message of the last error in the C++ library
   function library_message() result(text)
      character(len=:), allocatable :: text
      character(kind=c_char), pointer :: chars(:)
      type(c_ptr) :: pointer
      integer :: i
      pointer = c_error()
      call c_f_pointer(pointer, chars, [4096])
      text = ""
      do i = 1, size(chars)
         if (chars(i) == c_null_char) exit
         text = text // chars(i)
      end do
   end function

   ! reports an error in ierr, or stops the program
   subroutine finish(error, text, ierr)
      logical, intent(in) :: error
      character(len=*), intent(in) :: text
      integer, intent(out), optional :: ierr
      if (present(ierr)) ierr = merge(1, 0, error)
      if (.not. error) return
      message = text
      if (present(ierr)) return
      write (error_unit, "(2a)") "madnis: ", text
      stop 1
   end subroutine

   subroutine load(self, path, threads, ierr)
      class(madnis_sampler), intent(inout) :: self
      character(len=*), intent(in) :: path
      integer, intent(in), optional :: threads
      integer, intent(out), optional :: ierr
      call self%free()
      if (c_load(trim(path) // c_null_char, self%handle) /= 0) then
         call finish(.true., library_message(), ierr)
         return
      end if
      self%dims = int(c_dims(self%handle))
      self%condition_dims = int(c_condition_dims(self%handle))
      self%channels = int(c_channels(self%handle))
      self%weight_dims = int(c_weight_dims(self%handle))
      if (present(threads)) call self%set_threads(threads)
      call finish(.false., "", ierr)
   end subroutine

   subroutine free(self)
      class(madnis_sampler), intent(inout) :: self
      if (c_associated(self%handle)) call c_free(self%handle)
      self%handle = c_null_ptr
   end subroutine

   subroutine set_threads(self, threads)
      class(madnis_sampler), intent(inout) :: self
      integer, intent(in) :: threads
      if (c_associated(self%handle)) call c_set_threads(self%handle, int(threads, c_int))
   end subroutine

   ! points with weights, such that the integral of f is the mean of weight * f(x)
   subroutine generate(self, seed, x, weight, channel, ierr)
      class(madnis_sampler), intent(in) :: self
      integer, intent(in) :: seed
      real(c_double), intent(out), contiguous :: x(:, :), weight(:)
      integer, intent(out), optional :: channel(:)
      integer, intent(out), optional :: ierr
      integer(c_int64_t), allocatable :: c_channel(:)
      integer(c_int64_t) :: n
      logical :: valid
      n = size(x, 2, kind=c_int64_t)
      valid = c_associated(self%handle) .and. size(x, 1) == self%dims .and. size(weight, kind=c_int64_t) == n
      if (present(channel)) valid = valid .and. size(channel, kind=c_int64_t) == n
      if (.not. valid) then
         call finish(.true., "generate: no flow is loaded or the sizes of the arrays are wrong", ierr)
         return
      end if
      allocate (c_channel(n))
      if (c_generate(self%handle, n, int(seed, c_int64_t), x, c_channel, weight) /= 0) then
         call finish(.true., library_message(), ierr)
         return
      end if
      if (present(channel)) channel = int(c_channel) + 1
      call finish(.false., "", ierr)
   end subroutine

   ! integral and its error for the points from generate, where value = weight * f(x). Without the channels,
   ! the error is too large for a flow with several channels
   subroutine madnis_integral(value, integral, error, channel, ierr)
      real(c_double), intent(in), contiguous :: value(:)
      real(c_double), intent(out) :: integral, error
      integer, intent(in), optional :: channel(:)
      integer, intent(out), optional :: ierr
      integer(c_int64_t), allocatable, target :: c_channel(:)
      type(c_ptr) :: channel_pointer
      channel_pointer = c_null_ptr
      if (present(channel)) then
         if (size(channel) /= size(value)) then
            call finish(.true., "madnis_integral: the sizes of the arrays are wrong", ierr)
            return
         end if
         c_channel = int(channel, c_int64_t) - 1
         channel_pointer = c_loc(c_channel)
      end if
      if (c_integral(size(value, kind=c_int64_t), channel_pointer, value, integral, error) /= 0) then
         call finish(.true., library_message(), ierr)
         return
      end if
      call finish(.false., "", ierr)
   end subroutine

   function channel_probs(self) result(probs)
      class(madnis_sampler), intent(in) :: self
      real(c_double) :: probs(self%channels)
      if (c_associated(self%handle)) call c_channel_probs(self%handle, probs)
   end function

   subroutine select_channels(self, r, channel, ierr)
      class(madnis_sampler), intent(in) :: self
      real(c_double), intent(in), contiguous :: r(:)
      integer, intent(out) :: channel(:)
      integer, intent(out), optional :: ierr
      integer(c_int64_t), allocatable :: c_channel(:)
      if (.not. c_associated(self%handle) .or. size(channel) /= size(r)) then
         call finish(.true., "select_channels: no flow is loaded or the sizes of the arrays are wrong", ierr)
         return
      end if
      allocate (c_channel(size(r)))
      if (c_select_channels(self%handle, size(r, kind=c_int64_t), r, c_channel) /= 0) then
         call finish(.true., library_message(), ierr)
         return
      end if
      channel = int(c_channel) + 1
      call finish(.false., "", ierr)
   end subroutine

   subroutine sample_f64(self, r, x, prob, channel, c, ierr)
      class(madnis_sampler), intent(in) :: self
      real(c_double), intent(in), contiguous :: r(:, :)
      real(c_double), intent(out), contiguous :: x(:, :), prob(:)
      integer, intent(in), optional :: channel(:)
      real(c_double), intent(in), optional, contiguous, target :: c(:, :)
      integer, intent(out), optional :: ierr
      integer(c_int64_t), allocatable, target :: c_channel(:)
      type(c_ptr) :: channel_pointer, c_pointer
      logical :: valid
      valid = c_associated(self%handle) .and. size(r, 1) == self%dims .and. size(x, 1) == self%dims &
         .and. size(x, 2) == size(r, 2) .and. size(prob) == size(r, 2)
      if (present(channel)) valid = valid .and. size(channel) == size(r, 2)
      if (present(c)) valid = valid .and. size(c, 1) == self%condition_dims .and. size(c, 2) == size(r, 2)
      if (.not. valid) then
         call finish(.true., "sample: no flow is loaded or the sizes of the arrays are wrong", ierr)
         return
      end if
      channel_pointer = c_null_ptr
      c_pointer = c_null_ptr
      if (present(channel)) then
         c_channel = int(channel, c_int64_t) - 1
         channel_pointer = c_loc(c_channel)
      end if
      if (present(c)) c_pointer = c_loc(c)
      if (c_sample_f64(self%handle, size(r, 2, c_int64_t), r, channel_pointer, c_pointer, x, prob) /= 0) then
         call finish(.true., library_message(), ierr)
      else
         call finish(.false., "", ierr)
      end if
   end subroutine

   subroutine prob_f64(self, x, r, prob, channel, c, ierr)
      class(madnis_sampler), intent(in) :: self
      real(c_double), intent(in), contiguous :: x(:, :)
      real(c_double), intent(out), contiguous :: r(:, :), prob(:)
      integer, intent(in), optional :: channel(:)
      real(c_double), intent(in), optional, contiguous, target :: c(:, :)
      integer, intent(out), optional :: ierr
      integer(c_int64_t), allocatable, target :: c_channel(:)
      type(c_ptr) :: channel_pointer, c_pointer
      logical :: valid
      valid = c_associated(self%handle) .and. size(x, 1) == self%dims .and. size(r, 1) == self%dims &
         .and. size(r, 2) == size(x, 2) .and. size(prob) == size(x, 2)
      if (present(channel)) valid = valid .and. size(channel) == size(x, 2)
      if (present(c)) valid = valid .and. size(c, 1) == self%condition_dims .and. size(c, 2) == size(x, 2)
      if (.not. valid) then
         call finish(.true., "prob: no flow is loaded or the sizes of the arrays are wrong", ierr)
         return
      end if
      channel_pointer = c_null_ptr
      c_pointer = c_null_ptr
      if (present(channel)) then
         c_channel = int(channel, c_int64_t) - 1
         channel_pointer = c_loc(c_channel)
      end if
      if (present(c)) c_pointer = c_loc(c)
      if (c_prob_f64(self%handle, size(x, 2, c_int64_t), x, channel_pointer, c_pointer, r, prob) /= 0) then
         call finish(.true., library_message(), ierr)
      else
         call finish(.false., "", ierr)
      end if
   end subroutine

   subroutine weights_f64(self, y, alpha, prior, ierr)
      class(madnis_sampler), intent(in) :: self
      real(c_double), intent(in), contiguous :: y(:, :)
      real(c_double), intent(out), contiguous :: alpha(:, :)
      real(c_double), intent(in), optional, contiguous, target :: prior(:, :)
      integer, intent(out), optional :: ierr
      type(c_ptr) :: prior_pointer
      logical :: valid
      valid = c_associated(self%handle) .and. size(alpha, 1) == self%channels .and. size(alpha, 2) == size(y, 2)
      ! without a channel weight network, y is not used
      valid = valid .and. (self%weight_dims == 0 .or. size(y, 1) == self%weight_dims)
      if (present(prior)) valid = valid .and. all(shape(prior) == shape(alpha))
      if (.not. valid) then
         call finish(.true., "channel_weights: no flow is loaded or the sizes of the arrays are wrong", ierr)
         return
      end if
      prior_pointer = c_null_ptr
      if (present(prior)) prior_pointer = c_loc(prior)
      if (c_weights_f64(self%handle, size(y, 2, c_int64_t), y, prior_pointer, alpha) /= 0) then
         call finish(.true., library_message(), ierr)
      else
         call finish(.false., "", ierr)
      end if
   end subroutine

   subroutine sample_f32(self, r, x, prob, channel, c, ierr)
      class(madnis_sampler), intent(in) :: self
      real(c_float), intent(in), contiguous :: r(:, :)
      real(c_float), intent(out), contiguous :: x(:, :), prob(:)
      integer, intent(in), optional :: channel(:)
      real(c_float), intent(in), optional, contiguous, target :: c(:, :)
      integer, intent(out), optional :: ierr
      integer(c_int64_t), allocatable, target :: c_channel(:)
      type(c_ptr) :: channel_pointer, c_pointer
      logical :: valid
      valid = c_associated(self%handle) .and. size(r, 1) == self%dims .and. size(x, 1) == self%dims &
         .and. size(x, 2) == size(r, 2) .and. size(prob) == size(r, 2)
      if (present(channel)) valid = valid .and. size(channel) == size(r, 2)
      if (present(c)) valid = valid .and. size(c, 1) == self%condition_dims .and. size(c, 2) == size(r, 2)
      if (.not. valid) then
         call finish(.true., "sample: no flow is loaded or the sizes of the arrays are wrong", ierr)
         return
      end if
      channel_pointer = c_null_ptr
      c_pointer = c_null_ptr
      if (present(channel)) then
         c_channel = int(channel, c_int64_t) - 1
         channel_pointer = c_loc(c_channel)
      end if
      if (present(c)) c_pointer = c_loc(c)
      if (c_sample_f32(self%handle, size(r, 2, c_int64_t), r, channel_pointer, c_pointer, x, prob) /= 0) then
         call finish(.true., library_message(), ierr)
      else
         call finish(.false., "", ierr)
      end if
   end subroutine

   subroutine prob_f32(self, x, r, prob, channel, c, ierr)
      class(madnis_sampler), intent(in) :: self
      real(c_float), intent(in), contiguous :: x(:, :)
      real(c_float), intent(out), contiguous :: r(:, :), prob(:)
      integer, intent(in), optional :: channel(:)
      real(c_float), intent(in), optional, contiguous, target :: c(:, :)
      integer, intent(out), optional :: ierr
      integer(c_int64_t), allocatable, target :: c_channel(:)
      type(c_ptr) :: channel_pointer, c_pointer
      logical :: valid
      valid = c_associated(self%handle) .and. size(x, 1) == self%dims .and. size(r, 1) == self%dims &
         .and. size(r, 2) == size(x, 2) .and. size(prob) == size(x, 2)
      if (present(channel)) valid = valid .and. size(channel) == size(x, 2)
      if (present(c)) valid = valid .and. size(c, 1) == self%condition_dims .and. size(c, 2) == size(x, 2)
      if (.not. valid) then
         call finish(.true., "prob: no flow is loaded or the sizes of the arrays are wrong", ierr)
         return
      end if
      channel_pointer = c_null_ptr
      c_pointer = c_null_ptr
      if (present(channel)) then
         c_channel = int(channel, c_int64_t) - 1
         channel_pointer = c_loc(c_channel)
      end if
      if (present(c)) c_pointer = c_loc(c)
      if (c_prob_f32(self%handle, size(x, 2, c_int64_t), x, channel_pointer, c_pointer, r, prob) /= 0) then
         call finish(.true., library_message(), ierr)
      else
         call finish(.false., "", ierr)
      end if
   end subroutine

   subroutine weights_f32(self, y, alpha, prior, ierr)
      class(madnis_sampler), intent(in) :: self
      real(c_float), intent(in), contiguous :: y(:, :)
      real(c_float), intent(out), contiguous :: alpha(:, :)
      real(c_float), intent(in), optional, contiguous, target :: prior(:, :)
      integer, intent(out), optional :: ierr
      type(c_ptr) :: prior_pointer
      logical :: valid
      valid = c_associated(self%handle) .and. size(alpha, 1) == self%channels .and. size(alpha, 2) == size(y, 2)
      ! without a channel weight network, y is not used
      valid = valid .and. (self%weight_dims == 0 .or. size(y, 1) == self%weight_dims)
      if (present(prior)) valid = valid .and. all(shape(prior) == shape(alpha))
      if (.not. valid) then
         call finish(.true., "channel_weights: no flow is loaded or the sizes of the arrays are wrong", ierr)
         return
      end if
      prior_pointer = c_null_ptr
      if (present(prior)) prior_pointer = c_loc(prior)
      if (c_weights_f32(self%handle, size(y, 2, c_int64_t), y, prior_pointer, alpha) /= 0) then
         call finish(.true., library_message(), ierr)
      else
         call finish(.false., "", ierr)
      end if
   end subroutine

   subroutine trainer_create(self, dims, channels, options, ierr)
      class(madnis_trainer), intent(inout) :: self
      integer, intent(in) :: dims
      integer, intent(in), optional :: channels
      character(len=*), intent(in), optional :: options
      integer, intent(out), optional :: ierr
      integer(c_int) :: n_channels, error
      character(len=:), allocatable :: text
      n_channels = 1
      text = ""
      if (present(channels)) n_channels = int(channels, c_int)
      if (present(options)) text = trim(options)
      call self%free()
      error = c_trainer_create(int(dims, c_int), n_channels, text // c_null_char, self%handle)
      call self%start(error, ierr)
   end subroutine

   subroutine trainer_load(self, path, options, ierr)
      class(madnis_trainer), intent(inout) :: self
      character(len=*), intent(in) :: path
      character(len=*), intent(in), optional :: options
      integer, intent(out), optional :: ierr
      integer(c_int) :: error
      character(len=:), allocatable :: text
      text = ""
      if (present(options)) text = trim(options)
      call self%free()
      error = c_trainer_load(trim(path) // c_null_char, text // c_null_char, self%handle)
      call self%start(error, ierr)
   end subroutine

   subroutine trainer_start(self, error, ierr)
      class(madnis_trainer), intent(inout) :: self
      integer(c_int), intent(in) :: error
      integer, intent(out), optional :: ierr
      if (error /= 0) then
         call finish(.true., library_message(), ierr)
         return
      end if
      self%dims = int(c_trainer_dims(self%handle))
      self%channels = int(c_trainer_channels(self%handle))
      self%weight_dims = int(c_trainer_weight_dims(self%handle))
      call finish(.false., "", ierr)
   end subroutine

   subroutine trainer_free(self)
      class(madnis_trainer), intent(inout) :: self
      if (c_associated(self%handle)) call c_trainer_free(self%handle)
      self%handle = c_null_ptr
   end subroutine

   subroutine trainer_set_learning_rate(self, learning_rate)
      class(madnis_trainer), intent(inout) :: self
      real(c_double), intent(in) :: learning_rate
      if (c_associated(self%handle)) call c_trainer_set_learning_rate(self%handle, learning_rate)
   end subroutine

   ! samples size(x, 2) points for the next training step
   subroutine trainer_sample(self, x, channel, ierr)
      class(madnis_trainer), intent(inout) :: self
      real(c_double), intent(out), contiguous :: x(:, :)
      integer, intent(out), optional :: channel(:)
      integer, intent(out), optional :: ierr
      integer(c_int64_t), allocatable :: c_channel(:)
      logical :: valid
      valid = c_associated(self%handle) .and. size(x, 1) == self%dims
      if (present(channel)) valid = valid .and. size(channel) == size(x, 2)
      if (.not. valid) then
         call finish(.true., "sample: there is no flow or the sizes of the arrays are wrong", ierr)
         return
      end if
      allocate (c_channel(size(x, 2)))
      if (c_trainer_sample(self%handle, size(x, 2, c_int64_t), x, c_channel) /= 0) then
         call finish(.true., library_message(), ierr)
         return
      end if
      if (present(channel)) channel = int(c_channel) + 1
      call finish(.false., "", ierr)
   end subroutine

   ! one training step for the values f of the function at these points
   subroutine trainer_train(self, f, y, prior, loss, ierr)
      class(madnis_trainer), intent(inout) :: self
      real(c_double), intent(in), contiguous :: f(:)
      real(c_double), intent(in), optional, contiguous, target :: y(:, :), prior(:, :)
      real(c_double), intent(out), optional :: loss
      integer, intent(out), optional :: ierr
      type(c_ptr) :: y_pointer, prior_pointer
      real(c_double) :: c_loss
      logical :: valid
      valid = c_associated(self%handle)
      if (present(y)) valid = valid .and. size(y, 1) == self%weight_dims .and. size(y, 2) == size(f)
      if (present(prior)) valid = valid .and. size(prior, 1) == self%channels .and. size(prior, 2) == size(f)
      if (.not. valid) then
         call finish(.true., "train: there is no flow or the sizes of the arrays are wrong", ierr)
         return
      end if
      y_pointer = c_null_ptr
      prior_pointer = c_null_ptr
      if (present(y)) y_pointer = c_loc(y)
      if (present(prior)) prior_pointer = c_loc(prior)
      if (c_trainer_train(self%handle, size(f, kind=c_int64_t), f, y_pointer, prior_pointer, c_loss) /= 0) then
         call finish(.true., library_message(), ierr)
         return
      end if
      if (present(loss)) loss = c_loss
      call finish(.false., "", ierr)
   end subroutine

   ! adapts a VEGAS grid to these points and initializes the flow with it, before the first call of train
   subroutine trainer_adapt_grid(self, f, y, prior, ierr)
      class(madnis_trainer), intent(inout) :: self
      real(c_double), intent(in), contiguous :: f(:)
      real(c_double), intent(in), optional, contiguous, target :: y(:, :), prior(:, :)
      integer, intent(out), optional :: ierr
      type(c_ptr) :: y_pointer, prior_pointer
      logical :: valid
      valid = c_associated(self%handle)
      if (present(y)) valid = valid .and. size(y, 1) == self%weight_dims .and. size(y, 2) == size(f)
      if (present(prior)) valid = valid .and. size(prior, 1) == self%channels .and. size(prior, 2) == size(f)
      if (.not. valid) then
         call finish(.true., "adapt_grid: there is no flow or the sizes of the arrays are wrong", ierr)
         return
      end if
      y_pointer = c_null_ptr
      prior_pointer = c_null_ptr
      if (present(y)) y_pointer = c_loc(y)
      if (present(prior)) prior_pointer = c_loc(prior)
      if (c_trainer_adapt_grid(self%handle, size(f, kind=c_int64_t), f, y_pointer, prior_pointer) /= 0) then
         call finish(.true., library_message(), ierr)
         return
      end if
      call finish(.false., "", ierr)
   end subroutine

   ! one training step with n stored points
   subroutine trainer_replay(self, n, loss, ierr)
      class(madnis_trainer), intent(inout) :: self
      integer, intent(in) :: n
      real(c_double), intent(out), optional :: loss
      integer, intent(out), optional :: ierr
      real(c_double) :: c_loss
      if (.not. c_associated(self%handle)) then
         call finish(.true., "replay: there is no flow", ierr)
         return
      end if
      if (c_trainer_replay(self%handle, int(n, c_int64_t), c_loss) /= 0) then
         call finish(.true., library_message(), ierr)
         return
      end if
      if (present(loss)) loss = c_loss
      call finish(.false., "", ierr)
   end subroutine

   subroutine trainer_integral(self, integral, error, ierr)
      class(madnis_trainer), intent(in) :: self
      real(c_double), intent(out) :: integral, error
      integer, intent(out), optional :: ierr
      if (.not. c_associated(self%handle)) then
         call finish(.true., "integral: there is no flow", ierr)
      else if (c_trainer_integral(self%handle, integral, error) /= 0) then
         call finish(.true., library_message(), ierr)
      else
         call finish(.false., "", ierr)
      end if
   end subroutine

   ! sampler with the current flow, which does not change if the training continues
   subroutine trainer_get_sampler(self, sampler, threads, ierr)
      class(madnis_trainer), intent(in) :: self
      type(madnis_sampler), intent(inout) :: sampler
      integer, intent(in), optional :: threads
      integer, intent(out), optional :: ierr
      call sampler%free()
      if (.not. c_associated(self%handle)) then
         call finish(.true., "get_sampler: there is no flow", ierr)
      else if (c_trainer_sampler(self%handle, sampler%handle) /= 0) then
         call finish(.true., library_message(), ierr)
      else
         sampler%dims = self%dims
         sampler%condition_dims = 0
         sampler%channels = self%channels
         sampler%weight_dims = self%weight_dims
         if (present(threads)) call sampler%set_threads(threads)
         call finish(.false., "", ierr)
      end if
   end subroutine

   subroutine trainer_save(self, path, ierr)
      class(madnis_trainer), intent(in) :: self
      character(len=*), intent(in) :: path
      integer, intent(out), optional :: ierr
      if (.not. c_associated(self%handle)) then
         call finish(.true., "save: there is no flow", ierr)
      else if (c_trainer_save(self%handle, trim(path) // c_null_char) /= 0) then
         call finish(.true., library_message(), ierr)
      else
         call finish(.false., "", ierr)
      end if
   end subroutine

end module
