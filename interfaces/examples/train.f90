! Trains a flow with three channels, integrates the function and saves the flow. usage: train_fortran FILE
program train
   use madnis
   implicit none
   integer, parameter :: dp = kind(1d0), dims = 4, channels = 3, n_train = 1024, n = 1000000
   type(madnis_trainer) :: trainer
   type(madnis_sampler) :: sampler
   character(len=1000) :: path
   real(dp), allocatable :: x(:, :), f(:), weight(:)
   integer, allocatable :: channel(:)
   real(dp) :: loss, integral, error
   integer :: step, i, seed

   call get_command_argument(1, path)
   call trainer%create(dims, channels, options="threads=2")
   allocate (x(dims, n_train), f(n_train))
   do step = 1, 300
      call trainer%sample(x)
      do i = 1, n_train
         f(i) = func(x(:, i))
      end do
      if (step <= 5) then ! fast start with a VEGAS grid
         call trainer%adapt_grid(f)
         cycle
      end if
      call trainer%train(f, loss=loss)
      if (mod(step, 50) == 0) print "(a, i0, a, f9.6)", "step ", step, ", loss ", loss
   end do
   call trainer%save(path)

   ! the integral is the mean of weight * f
   deallocate (x, f)
   allocate (x(dims, n), f(n), weight(n), channel(n))
   call trainer%get_sampler(sampler)
   seed = 1 ! another one for every call
   call sampler%generate(seed, x, weight, channel)
   do i = 1, n
      f(i) = func(x(:, i))
   end do
   call madnis_integral(weight * f, integral, error, channel)
   print "(a, f11.8, a, f11.8)", "integral ", integral, " +- ", error
   call sampler%free()
   call trainer%free()

contains

   real(dp) function func(x)
      real(dp), intent(in) :: x(:)
      func = exp(-10 * sum((x - 0.4_dp)**2)) * (1 + x(1))
   end function

end program
