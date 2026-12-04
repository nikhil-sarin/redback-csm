program source_rows_probe
 use lc_mod
 implicit none
 real(8), allocatable :: grid(:), density(:)
 integer :: n, i, mode, with_opacity
 real(8) :: diffuse
 read(*,*) n, mode, with_opacity
 allocate(grid(n),density(n))
 do i=1,n
  read(*,*) grid(i),density(i)
 enddo
 call set_run_mode(mode)
 call set_efficiency_mode(0)
 call set_diffusion_escape_mode(1)
 call set_bpl_cutoff_ratio(3d0)
 call set_transport_parameters(40,0.34d0)
 if(with_opacity==1)then
  call lightcurve_static_bpl(density,grid,1d0,10d0,1.989d34,1d51,0.5d0,0.34d0)
 else
  call lightcurve_static_bpl(density,grid,1d0,10d0,1.989d34,1d51,0.5d0)
 endif
 do i=1,size(tarray)
  diffuse=0d0
  if(allocated(ldiff))diffuse=ldiff(i)
  write(*,'(7(es26.17,1x))') tarray(i),rarray(i),varray(i),marray(i),larray(i),diffuse,rphcsmarray(i)
 enddo
end program source_rows_probe
