program density_probe
 use constants, only: pi
 use get_vals, only: outflow_parameters, rho_static_profile, rho_explosion
 implicit none
 type(outflow_parameters) :: op
 integer :: n, nq, i, moving
 real(8) :: r, t, interval, value
 read(*,*) n, nq, moving, interval
 allocate(op%r_grid_static(n), op%rho_static(n), op%v_grid(n), op%rho_expl(n))
 do i=1,n
  read(*,*) op%r_grid_static(i), op%rho_static(i)
 enddo
 op%t_ref=interval
 op%delay=interval
 op%v_grid=op%r_grid_static/interval
 op%rho_expl=op%rho_static
 op%scan_i=1
 do i=1,nq
  read(*,*) r,t
  if(moving==1)then
   value=rho_explosion(r,t,op)
  else
   value=rho_static_profile(r,t,op)
  endif
  write(*,'(es26.17)') value/(4d0*pi*r*r)
 enddo
end program density_probe
