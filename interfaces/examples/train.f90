! Trains a flow with three channels and saves it for the other example. usage: train_fortran FILE
program train
   use madnis
   implicit none
   integer, parameter :: dp = kind(1d0), n = 1024
   type(madnis_trainer) :: trainer
   character(len=1000) :: path
   real(dp) :: x(4, n), f(n), loss, integral, error
   integer :: channel(n), step, i

   call get_command_argument(1, path)
   call trainer%create(dims=4, channels=3, options="learning_rate=1e-3 threads=2")
   do step = 1, 300
      call trainer%sample(x, channel)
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
   call trainer%integral(integral, error)
   print "(a, f11.8, a, f11.8)", "integral ", integral, " +- ", error
   call trainer%save(path)
   call trainer%free()

contains

   real(dp) function func(x)
      real(dp), intent(in) :: x(:)
      func = exp(-10 * sum((x - 0.4_dp)**2)) * (1 + x(1))
   end function

end program
