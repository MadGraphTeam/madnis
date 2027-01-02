! Integrates a function with a flow from a file. usage: example_fortran FILE
program example
   use madnis
   implicit none
   integer, parameter :: dp = kind(1d0), n = 1000000
   type(madnis_sampler) :: sampler
   character(len=1000) :: path
   real(dp), allocatable :: x(:, :), f(:), weight(:)
   integer, allocatable :: channel(:)
   real(dp) :: integral, error
   integer :: i, seed

   call get_command_argument(1, path)
   call sampler%load(path)
   allocate (x(sampler%dims, n), f(n), weight(n), channel(n))
   seed = 1 ! another one for every call
   call sampler%generate(seed, x, weight, channel)
   do i = 1, n
      f(i) = func(x(:, i))
   end do
   call madnis_integral(weight * f, integral, error, channel)
   print "(a, f11.8, a, f11.8)", "integral ", integral, " +- ", error
   call sampler%free()

contains

   real(dp) function func(x)
      real(dp), intent(in) :: x(:)
      func = exp(-10 * sum((x - 0.4_dp)**2)) * (1 + x(1))
   end function

end program
