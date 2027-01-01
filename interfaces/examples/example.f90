! Integrates a function with a trained flow. usage: example_fortran FILE
program example
   use madnis
   implicit none
   integer, parameter :: dp = kind(1d0), n = 1000000
   type(madnis_sampler) :: sampler
   character(len=1000) :: path
   real(dp), allocatable :: u(:), r(:, :), x(:, :), prob(:), alpha(:, :), weight(:)
   integer, allocatable :: channel(:)
   real(dp) :: shift, integral, variance, mean
   integer :: i, c, n_c

   call get_command_argument(1, path)
   call sampler%load(path)
   allocate (u(n), channel(n), prob(n), weight(n))
   allocate (r(sampler%dims, n), x(sampler%dims, n), alpha(sampler%channels, n))

   ! evenly spaced numbers fix the number of samples per channel, which gives the smallest error
   call random_number(shift)
   u = [((i - 1 + shift) / n, i = 1, n)]
   call random_number(r)
   call sampler%select_channels(u, channel)
   call sampler%sample(r, x, prob, channel)
   call sampler%channel_weights(x, alpha)
   do i = 1, n
      weight(i) = alpha(channel(i), i) * func(x(:, i)) / prob(i)
   end do

   ! the integral is the sum of the integrals of all channels
   integral = 0
   variance = 0
   do c = 1, sampler%channels
      n_c = count(channel == c)
      if (n_c < 2) cycle
      mean = sum(weight, mask=channel == c) / n_c
      integral = integral + mean
      variance = variance + sum((weight - mean)**2, mask=channel == c) / n_c / n_c
   end do
   print "(a, f11.8, a, f11.8)", "integral ", integral, " +- ", sqrt(variance)
   call sampler%free()

contains

   real(dp) function func(x)
      real(dp), intent(in) :: x(:)
      func = exp(-10 * sum((x - 0.4_dp)**2)) * (1 + x(1))
   end function

end program
