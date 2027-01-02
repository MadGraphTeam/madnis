! Trains a flow with three channels and saves it. usage: ./train FILE
program train
   use madnis
   implicit none
   integer, parameter :: dp = kind(1d0), dims = 4, channels = 3, n = 1024
   type(madnis_trainer) :: trainer
   character(len=1000) :: path
   real(dp) :: x(dims, n), f(n), loss, integral, error
   integer :: step, i

   call get_command_argument(1, path)
   call trainer%create(dims, channels, options="threads=2")
   do step = 1, 300
      call trainer%sample(x)
      do i = 1, n
         f(i) = func(x(:, i))
      end do
      if (step <= 5) then ! fast start with a VEGAS grid
         call trainer%adapt_grid(f)
         cycle
      end if
      call trainer%train(f, loss=loss)
      if (mod(step, 50) == 0) print "(a, i0, a, f9.6)", "step ", step, ", loss ", loss
   end do
   call trainer%integral(integral, error) ! estimate from the last steps
   print "(a, f11.8, a, f11.8)", "integral ", integral, " +- ", error
   call trainer%save(path)
   call trainer%free()

contains

   real(dp) function func(x)
      real(dp), intent(in) :: x(:)
      func = exp(-10 * sum((x - 0.4_dp)**2)) * (1 + x(1))
   end function

end program
