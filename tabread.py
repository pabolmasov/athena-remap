from numpy import *
from matplotlib import gridspec

import os
import sys
import glob
from os.path import exists
sys.path.append("../vis/python")
import athena_read

import h5py
import scipy

from scipy.optimize import root_scalar, curve_fit
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.interpolate import interp1d, RectBivariateSpline, griddata

# globals:
addmass = 3.0e3
rper = 100. 
rzero = 1466.1010576154054
rstar = 10.
# f0 = arccos(2.*rper/rzero-1.)
# t0 = sqrt(2.*rper**3/addmass)*tan(f0/2.)*(1.+tan(f0/2.)**2/3.)
t0 = 100.
f0 = 0.
print("f0 = ", f0)
print("t0 = ", t0)

gad = 5./3.

# radiative beta
import beta as b

pbetafun = b.betafun_press_define()

# 2^6 / 3^4 (m/k)^4 sigmaSB/c G^3 Msun^2 \simeq
# assuming m = 0.6 mp
betacoeff = 0.00490395 

phiscale = 51.38 * sqrt(4.*pi) # * 1e28 CGS units ; note that the code uses Heavyside notation!
tscale = 0.442717 # hours; assuming distances are in Rsun, masses in Msun

def third(x, y):
    '''
    if the arguments are two different numbers from 0 to 2, gives the remaining third one
    if the arguments are equal, gives their value
    '''
    return -(x+y) % 3

ifplot = True

if(ifplot):
    import matplotlib
    from matplotlib.pyplot import *

########   parabolic motion:
    
def time_from_anomaly(f, dt):
    # Barker's equation
    tf = tan(f/2.) 
    return sqrt(2.*rper**3/addmass)*tf*(1.+tf**2/3.) - dt 
    
def star_coords(time):
    # finding the root of Barker's equation
    f = root_scalar(time_from_anomaly, args=time, bracket = [-pi*0.99, pi*0.99])
    print("true anomaly ",f)
    r = 2.*rper/(1.+cos(f.root))
    x = -r * cos(f.root+f0)
    y = -r * sin(f.root+f0)
    return x,y

def tangent(x, y):
    
    theta = arctan2(y,x) + pi
    
    # norm = sqrt(2.*(1.+cos(theta-f0)))
    
    # dx = -(sin(theta)+sin(f0))/norm
    # dy = -(cos(theta)+cos(f0))/norm
    
    print("nu = ", theta)
    
    dx = 0.5 * sin(theta) / (1.+cos(theta))
    dy = -0.5
    
    return dx, dy
    
def mixed(a, b, c):
    '''
    mixed product a \cdot (b \times c)
    '''
    ax, ay, az = a ;  bx, by, bz = b ;   cx, cy, cz = c
    
    return ax * (by * cz - cy * bz) + ay * (bz * cx - cz * bx) + az * (bx * cy - cx * by)
    
####################################################################    

def curl(v1, v2, v3, dxs):
    '''
    calculates a curl of a 3D vector field; dxs contains the grid step (assumed uniform, but not isotropic in general)
    '''
    dx, dy, dz = dxs
    
    cv11 = (v3[:,1:,:]-v3[:,:-1,:])/dy
    cv12 = (v2[1:,:,:]-v2[:-1,:,:])/dz
    
    cv1 = copy(v1)*0.    
    cvtmp = (cv11[1:,:,1:]+cv11[1:,:,:-1]+cv11[:-1,:,1:]+cv11[:-1,:,:-1] - (cv12[:,1:,1:]+cv12[:,:-1,1:]+cv12[:,1:,:-1]+cv12[:,:-1,:-1]))/4.
    
    cv1[1:,1:,1:] += cvtmp/8. ;   cv1[1:,1:,:-1] += cvtmp/8.
    cv1[1:,:-1,1:] += cvtmp/8. ;   cv1[1:,:-1,:-1] += cvtmp/8.
    cv1[:-1,1:,1:] += cvtmp/8. ;    cv1[:-1,1:,:-1] += cvtmp/8.
    cv1[:-1,:-1,1:] += cvtmp/8. ;   cv1[:-1,:-1,:-1] += cvtmp/8.
    
    cv21 = (v1[1:,:,:]-v1[:-1,:,:])/dz
    cv22 = (v3[:,:,1:]-v3[:,:,:-1])/dx

    cv2 = copy(v2)*0.    
    cvtmp = (cv21[:,1:,1:]+cv21[:,1:,:-1]+cv21[:,:-1,1:]+cv21[:,:-1,:-1] - (cv22[1:,1:,:]+cv22[1:,:-1,:]+cv22[:-1,1:,:]+cv22[:-1,:-1,:]))/4.    
    
    cv2[1:,1:,1:] += cvtmp/8. ;   cv2[1:,1:,:-1] += cvtmp/8.
    cv2[1:,:-1,1:] += cvtmp/8. ;   cv2[1:,:-1,:-1] += cvtmp/8.
    cv2[:-1,1:,1:] += cvtmp/8. ;    cv2[:-1,1:,:-1] += cvtmp/8.
    cv2[:-1,:-1,1:] += cvtmp/8. ;   cv2[:-1,:-1,:-1] += cvtmp/8.

    cv31 = (v2[:,:,1:]-v2[:,:,:-1])/dx
    cv32 = (v1[:,1:,]-v1[:,:-1,:])/dy

    cv3 = copy(v3) * 0.
    
    cvtmp = (cv31[1:,1:,:]+cv31[1:,:-1,:]+cv31[:-1,1:,:]+cv31[:-1,:-1,:] -(cv32[1:,:,1:]+cv32[1:,:,:-1]+cv32[:-1,:,1:]+cv32[:-1,:,:-1]))/4.
    
    cv3[1:,1:,1:] += cvtmp/8. ;   cv3[1:,1:,:-1] += cvtmp/8.
    cv3[1:,:-1,1:] += cvtmp/8. ;   cv3[1:,:-1,:-1] += cvtmp/8.
    cv3[:-1,1:,1:] += cvtmp/8. ;    cv3[:-1,1:,:-1] += cvtmp/8.
    cv3[:-1,:-1,1:] += cvtmp/8. ;   cv3[:-1,:-1,:-1] += cvtmp/8.
    
    return cv1, cv2, cv3   
    

def history(colno = 1, ddirs = ['SG2M']):
    
    markersequence = ['o', 'x', '+', 'd', 's']
    
    nf = size(ddirs)
    
    alias = 20
    
    clf()
    fig = figure()
    for k in arange(nf):
        lines = loadtxt(ddirs[k]+'/pois.hst')
        t = lines[:,0] ; q = lines[:,colno]
    
        t = t[::alias] ; q = q[::alias]
    
        n = arange(size(t))
        
        scatter(t, q, c=n, marker = markersequence[k], s = rcParams['lines.markersize'] ** 2 * (0.25 + 1.75*(n==n[-1])), cmap='jet')
        if colno == 12:
            w = (t>200.) * (t<400.)
            lfit = polyfit(t,log(q), 1)
            print("e-folding time = ", 2./lfit[0])
            plot(t, exp(t * lfit[0]+lfit[1]), 'k:')
    
    xlabel(r'$t$') ; ylabel(r'$\Delta t$')
    yscale('log')
    # xlim(200.,220.)
    # colorbar()
    fig.set_size_inches(10.,8.)
    savefig('history.png')    
    
###################################################################
    
def phibz_plot(ddirs = ['tintoD3_omega_p6', 'tintoD3_high'], tcors = None, massboosts = None, ganttmode = False):
    '''
    plots magnetic flux as a function of time    
    '''
    
    formatsequence = ['-k', ':r', '--g', 'b-.', 'c-..', 'm--.', 'ok']
    
    nd = size(ddirs)
    
    if tcors is None:
        tcors = zeros(nd)
    
    if massboosts is None:
        massboosts = ones(nd)
    
    # is it sqrt(G) Msun??
    
    ## 0.0514 * sqrt(4.*pi) # why did I get this expression? 
    phi_Edd = 4.96e-4 * (addmass/1e3)**1.5 # 2 sqrt(3) (2\pi GM_{\rm BH})^{3/2}/\sqrt{\varkappa} c^2
    ## 1.53715e-5 * (addmass/1e3)**1.5 # (GM_{\rm BH})^{3/2}/\varkappa c^2 , Eddington-limited magnetic flux, * 1e28 CGS units
    
    tflyby = tscale/24. * sqrt(rper**3/addmass) * 2.*pi
    print(tflyby)
    
    clf()
    fig, ax = subplots()
    for k in arange(nd):
        l = loadtxt(ddirs[k]+'/phibz.dat')
        print(shape(l))
        t = l[:,0] - t0 * tscale/24. ; phi = l[:,1]
        # t = (t - t0+tcors[k])*tscale/24.
    
        print("minimal t = ", t.min(), ";    maximal t = ", t.max())
    
        nonlinear_time = tflyby * log(1.+t/tflyby)
        
        if ganttmode:
            if massboosts[k] <= 1.0:
                ax.plot(nonlinear_time, phi * 0. + k, 'k-', linewidth = 10)
            else:
                ax.plot(nonlinear_time, phi * 0. + k, 'g-', linewidth = 15)
        else:
            ax.plot(nonlinear_time, phi * phiscale / sqrt(massboosts[k]), formatsequence[k])
        
        if k==0:
            ymin = (phi * phiscale / sqrt(massboosts[k])).min()
            ymax = (phi * phiscale / sqrt(massboosts[k])).max()
        else:
            ymin = minimum((phi * phiscale / sqrt(massboosts[k])).min(), ymin)
            ymax = maximum((phi * phiscale / sqrt(massboosts[k])).max(), ymax)
        
    func1 = lambda x: tflyby * (exp(x/tflyby) - 1.)
    func2 = lambda x: tflyby * log(1. + x/tflyby)
        
    ax.get_xaxis().set_ticks([])
    xax1 = ax.secondary_xaxis('bottom', functions = (func1, func2), transform=ax.transData)
    xax1.set_ticks([-1.5, -1.0, 0., 1.0, 5., 10., 100., 200., 500.])
        # plot((t - t0+tcors[k])*tscale/24., phi * phiscale / sqrt(massboosts[k]), formatsequence[k])
        # if k==0:
        # plot((t - t0+tcors[k])*tscale/24., phi*0.+phi_Edd, formatsequence[nd])
        # plot((t - t0+tcors[k])*tscale/24., phi*0.+phi_Edd*1e3**1.5, formatsequence[nd])
        # slope:
        # print("dir ", ddirs[k], "fit for t > ", (2100. - t0)*tscale/24.)
        # wfit = (t > 2100.)
        # pfit, pcov = polyfit((t[wfit]-t0)*tscale/24., log(phi[wfit] * phiscale), 1, cov=True)
        
        # print('slope ', pfit[0], '+/-', sqrt(pcov[0,0]))
        # print('e-folding time ', 1./pfit[0], '+/-', sqrt(pcov[0,0])/pfit[0]**2, 'd')
        # plot((t[wfit] - t0)*tscale/24., exp(pfit[0] * (t[wfit] - t0)*tscale/24. + pfit[1]), 'k:')
    if ganttmode:
        ax.get_yaxis().set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    else:        
        yscale('log') 
        ylim(ymin*0.5, ymax*2.)
        ylabel(r'$\Phi_{\rm M}$, $10^{28}{\rm Mx}$', fontsize=14)
    xax1.set_xlabel(r'$t$, d', fontsize=14)
    tick_params(labelsize=10, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=10, length=1, width=1., which='major', direction = "in")
    fig.set_size_inches(12.,6.)
    fig.tight_layout()
    savefig('phiz.png')
    savefig('phiz.pdf')
         
    
    
def dvz_plot(ddir = 'Tsq2T_flat'):
    l = loadtxt(ddir+'/dvz.dat')
    t = l[:,0] ; v = l[:,1]
    
    rstar = copy(t)
    
    for k in arange(size(t)):
        xstar, ystar = star_coords(t[k])
        rstar[k] = sqrt(xstar**2+ystar**2)
    
    clf()
    plot(t, sqrt(addmass / rstar), 'r-')
    plot(t, v, 'k.')
    yscale('log')
    xlabel(r'$t$') ; ylabel(r'$\Delta v_z$')
    savefig(ddir+'/dvz.png')

# distributions in different variables:    
    
def mostshow(nfile, ddir = 'Tsq4T_flat'):
    '''
    plots reduced data
    '''
    filename = ddir+'/pois.out1.'+'{:05d}'.format(nfile)+'.athdf'
    
    lines = loadtxt(filename+'_distrhoZ.dat')
    rho = unique(lines[:,0])
    rho = concatenate([rho, [lines[-1,1]]])
    print(rho)
    bz = unique(lines[:,2]) 
    bz = concatenate([bz, [lines[-1,3]]])
    print(bz)
       
    dist = lines[:,4]
    
    nrho = size(rho)-1
    nb = size(bz)-1
    
    dist = reshape(dist, [nrho, nb])
    
    clf()
    fig = figure()
    pc = pcolormesh(rho, bz, transpose(log10(dist)))
    cb = colorbar()
    cb.set_label(r'$dN/d\ln \rho d\ln B$')
    xscale('log') ; yscale('log')
    xlabel(r'$\rho$')  ; ylabel(r'$|B_z|$')
    fig.set_size_inches(12., 8.)
    savefig(ddir+'/most'+'{:05d}'.format(nfile)+'_dist_rhoBz1.png')
    
    # phi-r
    
    lines = loadtxt(filename+'_dist_phir.dat')
    br = unique(lines[:,2])
    br = concatenate([br, [lines[-1,3]]])
    print(br)
    bphi = unique(lines[:,0]) 
    bphi = concatenate([bphi, [lines[-1,1]]])
    print(bphi)

    nr = size(br)-1 ; nphi = size(bphi)-1
    dist = lines[:,4]
    dist = reshape(dist, [nr, nphi])
    
    clf()
    fig = figure()
    pc = pcolormesh(br, bphi, log10(dist))
    cb = colorbar()
    cb.set_label(r'$dN/d\ln B_r d\ln B_\varphi$')
    plot(br, br, 'w:')
    xscale('log') ; yscale('log')
    xlabel(r'$B_r$')  ; ylabel(r'$|B_\varphi|$')
    fig.set_size_inches(12., 8.)
    savefig(ddir+'/most'+'{:05d}'.format(nfile)+'_dist_phir1.png')

    # phi-z
    
    lines = loadtxt(filename+'_dist_phiz.dat')
    bz = unique(lines[:,2])
    bz = concatenate([bz, [lines[-1,3]]])
    print(bz)
    bphi = unique(lines[:,0]) 
    bphi = concatenate([bphi, [lines[-1,1]]])
    print(bphi)

    nz = size(bz)-1 ; nphi = size(bphi)-1
    dist = lines[:,4]
    dist = reshape(dist, [nz, nphi])
    
    clf()
    fig = figure()
    pc = pcolormesh(bz, bphi, log10(dist))
    cb = colorbar()
    cb.set_label(r'$dN/d\ln B_r d\ln B_\varphi$')
    plot(br, br, 'w:')
    xscale('log') ; yscale('log')
    xlabel(r'$B_z$')  ; ylabel(r'$|B_\varphi|$')
    fig.set_size_inches(12., 8.)
    savefig(ddir+'/most'+'{:05d}'.format(nfile)+'_dist_phiz1.png')
    
def mostplot(nfile, ddir = 'Tsq4T_flat', prefix = 'from_array.prim', minlev=0, bcut = 1e-7, r0cut = 0.1, scattersample = 100, nrho = 100, nb=101, scatterplot=False):
    '''
    plot analogous to Most+ 2021 ("On accretion discs formed in MHD simulations of black hole-neutron star mergers with accurate microphysics") Fig. 8
    let us start with vertical MF
    '''
    filename = ddir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, quantities = ['rho', 'r0', 'Bcc1', 'Bcc2', 'Bcc3'], raw = True)
    
    levels = data['Levels']
    nlevels = size(levels)
    
    xstar, ystar = star_coords(data['Time'])
    
    rhomin = data['rho'].min() ; rhomax = data['rho'].max()
    bmin = maximum(asarray([abs(data['Bcc1']).min(),abs(data['Bcc2']).min(),abs(data['Bcc3']).min()]).max(), bcut)
    bmax = asarray([abs(data['Bcc1']).max(),abs(data['Bcc2']).max(),abs(data['Bcc3']).max()]).max()
    
    rhomesh = (rhomax/rhomin)**(arange(nrho+1)/double(nrho))*rhomin
    bmesh = (bmax/bmin)**(arange(nb+1)/double(nb))*bmin
    
    nmax = 0
    
    dist_rhoBz = zeros([nrho, nb])
    dist_BphiBr = zeros([nb, nb])
    dist_BphiBz = zeros([nb, nb])
    dist_BrBz = zeros([nb, nb])
    
    if scatterplot:
        clf()
        fig = figure()
        plot(bmesh, bmesh, 'k:')
    
    for l in arange(nlevels):
        if levels[l] >= minlev:
            x = data['x1v'][l,:] 
            y = data['x2v'][l,:] 
            z = data['x3v'][l,:] 
            x3, y3, z3 = meshgrid(x, y, z, indexing = 'ij')
            r3 = sqrt(x3**2+y3**2+z3**2)
            # print('box N',l)
            r0 = data['r0'][l,:]
            rho = data['rho'][l,:]
            Bcc1 = abs(data['Bcc1'][l,:])
            Bcc2 = abs(data['Bcc2'][l,:])
            Bcc3 = abs(data['Bcc3'][l,:])
            br = Bcc1 * (x3/r3) + Bcc2 * (y3/r3) # radial field
            bphi = Bcc2 * (x3/r3) - Bcc1 * (y3/r3) # poloidal field
            genfilter = (Bcc3 > bcut) & (r0 > r0cut)
            n = genfilter.sum()
            if n > scattersample:
                print('block ',l,' of ', nlevels)
                idx = np.random.choice(np.arange(n), int(n/scattersample))
                if scatterplot:
                    scatter((br[genfilter])[idx], (bphi[genfilter])[idx], c = (r0[genfilter])[idx], vmin = r0cut, vmax=1., s = 2**levels[l])
                if n>nmax:
                    nmax = n
            for krho in arange(nrho):
                for kb in arange(nb):
                    w = (rho > rhomesh[krho]) * (rho < rhomesh[krho+1]) * (Bcc3 > bmesh[kb]) * (Bcc3 < bmesh[kb+1])
                    dist_rhoBz[krho, kb] += w.sum() / log(rhomesh[krho+1]/rhomesh[krho]) / log(bmesh[kb+1]/bmesh[kb])
            for kphi in arange(nb):
                for kr in arange(nb):
                    w = (bphi > bmesh[kphi]) * (bphi < bmesh[kphi+1]) * (br > bmesh[kr]) * (br < bmesh[kr+1])
                    dist_BphiBr[kr, kphi] += w.sum() / log(bmesh[kr+1]/bmesh[kr]) / log(bmesh[kphi+1]/bmesh[kphi])
                    # phi-z distribution:
                    w = (bphi > bmesh[kphi]) * (bphi < bmesh[kphi+1]) * (Bcc3 > bmesh[kr]) * (Bcc3 < bmesh[kr+1])
                    dist_BphiBz[kr, kphi] += w.sum() / log(bmesh[kr+1]/bmesh[kr]) / log(bmesh[kphi+1]/bmesh[kphi])
                    # br - bz
                    w = (br > bmesh[kphi]) * (br < bmesh[kphi+1]) * (Bcc3 > bmesh[kr]) * (Bcc3 < bmesh[kr+1])
                    dist_BrBz[kphi, kr] += w.sum() / log(bmesh[kr+1]/bmesh[kr]) / log(bmesh[kphi+1]/bmesh[kphi])
            #  scatter(rho, abs(Bcc3), c = r0, vmin = 0., vmax=1., s = levels[l])
    fdist_rhoZ = open(filename+'_distrhoZ.dat', 'w')
    # rho1 rho2 Bz1 Bz2 dist
    for krho in arange(nrho):
        for kb in arange(nb):
            fdist_rhoZ.write(str(rhomesh[krho])+' '+str(rhomesh[krho+1])+' '+str(bmesh[kb])+' '+str(bmesh[kb+1])+' '+str(dist_rhoBz[krho, kb])+'\n')
            
    fdist_rhoZ.close()
    
    fdist_phir = open(filename+'_dist_phir.dat', 'w')
    fdist_phiz = open(filename+'_dist_phiz.dat', 'w')
    fdist_rz = open(filename+'_dist_rz.dat', 'w')

    for kphi in arange(nb):
        for kr in arange(nb):
            fdist_phir.write(str(bmesh[kphi])+' '+str(bmesh[kphi+1])+' '+str(bmesh[kr])+' '+str(bmesh[kr+1])+' '+str(dist_BphiBr[kr, kphi])+'\n')
            fdist_phiz.write(str(bmesh[kphi])+' '+str(bmesh[kphi+1])+' '+str(bmesh[kr])+' '+str(bmesh[kr+1])+' '+str(dist_BphiBz[kr, kphi])+'\n')
            fdist_rz.write(str(bmesh[kphi])+' '+str(bmesh[kphi+1])+' '+str(bmesh[kr])+' '+str(bmesh[kr+1])+' '+str(dist_BrBz[kphi, kr])+'\n')
    fdist_phir.close()
    fdist_phiz.close()
    fdist_rz.close()
        
    if scatterplot:
        if nmax >0:
            cb = colorbar()
            cb.set_label(r'$R_0$')
        xscale('log') ; yscale('log')
        ylabel(r'$|B_\varphi|$')  ; xlabel(r'$|B_r|$')
        fig.set_size_inches(12., 8.)
        savefig(ddir+'/most'+'{:05d}'.format(nfile)+'_scatter.png')
        show()
    
    clf()
    fig = figure()
    pc = pcolormesh(rhomesh, bmesh, transpose((dist_rhoBz)))
    cb = colorbar()
    cb.set_label(r'$dN/d\ln \rho d\ln B$')
    xscale('log') ; yscale('log')
    xlabel(r'$\rho$')  ; ylabel(r'$|B_z|$')
    fig.set_size_inches(10., 8.)
    savefig(ddir+'/most'+'{:05d}'.format(nfile)+'_dist_rhoBz.png')
    show()
    
    clf()
    fig = figure()
    pc = pcolormesh(bmesh, bmesh, transpose((dist_BphiBr)))
    cb = colorbar()
    cb.set_label(r'$dN/d\ln \rho d\ln B$')
    plot(bmesh, bmesh, 'w:')
    xscale('log') ; yscale('log')
    xlabel(r'$|B_r|$')  ; ylabel(r'$|B_\varphi|$')
    fig.set_size_inches(10., 8.)
    savefig(ddir+'/most'+'{:05d}'.format(nfile)+'_dist_BphiBr.png')
    show()
    
    clf()
    fig = figure()
    pc = pcolormesh(bmesh, bmesh, transpose((dist_BphiBz)))
    cb = colorbar()
    cb.set_label(r'$dN/d\ln \rho d\ln B$')
    plot(bmesh, bmesh, 'w:')
    xscale('log') ; yscale('log')
    xlabel(r'$|B_z|$')  ; ylabel(r'$|B_\varphi|$')
    fig.set_size_inches(10., 8.)
    savefig(ddir+'/most'+'{:05d}'.format(nfile)+'_dist_BphiBz.png')
    show()
        
    clf()
    fig = figure()
    pc = pcolormesh(bmesh, bmesh, ((dist_BrBz)))
    cb = colorbar()
    cb.set_label(r'$dN/d\ln \rho d\ln B$')
    plot(bmesh, bmesh, 'w:')
    xscale('log') ; yscale('log')
    xlabel(r'$|B_r|$')  ; ylabel(r'$|B_z|$')
    fig.set_size_inches(10., 8.)
    savefig(ddir+'/most'+'{:05d}'.format(nfile)+'_dist_BrBz.png')
    show()
    
    
# vertical mass fluxes
def vzden(nfile, ddir = 'tintoD3_omega2', prefix = 'from_array', iflog=True, tcor = 1630., ifplot = False, bernoullifilter = False):
    
    filename = ddir+'/'+prefix+'.prim.'+'{:05d}'.format(nfile)+'.athdf'
    
    if bernoullifilter:
        data = athena_read.athdf(filename, quantities = ['vel1', 'vel2', 'vel3', 'rho', 'r0', 'press'], raw = True)
        gad = 5./3.
    else:
        data = athena_read.athdf(filename, quantities = ['vel3', 'rho', 'r0'], raw = True)
    
    levels = data['Levels']

    t = data['Time']
    
    nlevels = size(levels)
    
    xmax = data['x1v'].max() ;  xmin = data['x1v'].min()
    zmax = data['x3v'].max() ;  zmin = data['x3v'].min()
    nx = 100
    xar = (xmax - xmin) * arange(nx) / double(nx-1) + xmin
    nz = 100
    zar = (zmax - zmin) * arange(nz) / double(nz-1) + zmin
    mflux = zeros(nz) ;   mflux_star = zeros(nz) ;  mtot = 0. ;  mstar = 0.
    mflux_bound = zeros(nz) ; mflux_unbound = zeros(nz)
    if bernoullifilter:
        mxflux_bound = zeros(nx) ; mxflux_unbound = zeros(nx)
    moss_bound = 0. ; moss_unbound = 0.
    
    for l in arange(nlevels):
        x = data['x1v'][l,:]  ;   y = data['x2v'][l,:]   ;    z = data['x3v'][l,:] 
        dx = x[1] - x[0] ;  dy = y[1]-y[0] ;  dz = z[1] - z[0]
        # print('box N',l)
        v = data['vel3'][l,:] ;  rho = data['rho'][l,:] ;  r0 = data['r0'][l,:]
        if bernoullifilter:
            vx = data['vel1'][l,:]
            press = data['press'][l,:]
            vsq = data['vel3'][l,:]**2 + data['vel2'][l,:]**2 + data['vel1'][l,:]**2 
            z3, y3, x3 = meshgrid(z, y, x, indexing = 'ij')  
            r3 = sqrt(x3**2+y3**2+z3**2)
            b = vsq / 2. - addmass/r3 + gad/(gad-1.) * press/rho
        # mass flux:
            moss_bound = ((v * rho * (b <= 0.)).sum(axis=-1)).sum(axis=-1) * dx * dy
            moss_unbound = ((v * rho * (b > 0.)).sum(axis=-1)).sum(axis=-1) * dx * dy
            mossfun_bound = interp1d(z, moss_bound, bounds_error = False, fill_value = 0.)
            mossfun_unbound = interp1d(z, moss_unbound, bounds_error = False, fill_value = 0.)
            mflux_bound += mossfun_bound(zar)
            mflux_unbound += mossfun_unbound(zar)
            mossx_bound = ((vx * rho * (b <= 0.)).sum(axis=0)).sum(axis=0) * dz * dy
            mossx_unbound = ((vx * rho * (b > 0.)).sum(axis=0)).sum(axis=0) * dz * dy
            mossfun_bound = interp1d(x, mossx_bound, bounds_error = False, fill_value = 0.)
            mossfun_unbound = interp1d(x, mossx_unbound, bounds_error = False, fill_value = 0.)            
            mxflux_bound += mossfun_bound(xar)
            mxflux_unbound += mossfun_unbound(xar)            
        else:
            moss = ((v * rho).sum(axis=-1)).sum(axis=-1) * dx * dy
            moss_star = ((v * rho * r0).sum(axis=-1)).sum(axis=-1) * dx * dy
            mossfun = interp1d(z, moss, bounds_error = False, fill_value = 0.)
            mflux += mossfun(zar)
            mossfun_star = interp1d(z, moss_star, bounds_error = False, fill_value = 0.)
            mflux_star += mossfun_star(zar)
        
        mtot += rho.sum() * dx * dy * dz
        mstar += (rho*r0).sum() * dx * dy * dz
            
    
    if bernoullifilter:
        mflux = mflux_bound + mflux_unbound
            
    if ifplot:
        clf()
        fig = figure()
        if bernoullifilter:
            plot(zar, mflux_bound, 'k.')
            plot(zar, mflux_unbound, 'rs')
        else:
            plot(zar, mflux, 'k.')
            plot(zar, mflux_star, 'rs')
            
        if iflog:
            if bernoullifilter:
                plot(zar, -mflux_bound, 'k.', mfc = 'none')
                plot(zar, -mflux_unbound, 'rs', mfc = 'none')
            else:                
                plot(zar, -mflux, 'k.', mfc = 'none')
                plot(zar, -mflux_star, 'rs', mfc = 'none')
            ylim(maximum(median(abs(mflux)[abs(mflux)>0.])*1e-2, min(abs(mflux[abs(mflux)>0.]))), abs(mflux).max()*1.1)
            yscale('log')
        else:
            ylim(mflux.min(), mflux.max())        
         
        xlabel(r'$z$')  ;  ylabel(r'$\dot{M}$')
        fig.set_size_inches(10.,6.)
        show()
    
    if bernoullifilter:
        return (t+tcor), mflux_bound[-4]-mflux_bound[3], mflux_unbound[-4]-mflux_unbound[3], mtot, mstar, mxflux_bound[-4]-mxflux_bound[3], mxflux_unbound[-4]-mxflux_unbound[3]
    else:
        return (t+tcor), mflux[-4]-mflux[3], mflux_star[-4]-mflux_star[3], mtot, mstar

def vzdencurve(narr, ddir = 'tintoD3_omega2', prefix = 'from_array', tcor = 0.):
    
    tlist = [] ; mfboundlist = [] ; mfunboundlist = [] ; mlist = [] ; mstarlist = []
    mxboundlist = [] ; mxunboundlist = []
    
    for k in narr:
        filename = ddir+'/'+prefix+'.prim.'+'{:05d}'.format(k)+'.athdf'
        if exists(filename):
            t, mfbound, mfunbound, m, mstar, mxbound, mxunbound = vzden(k, ddir = ddir, prefix = prefix, iflog=True, tcor = tcor, ifplot = False, bernoullifilter=True) 
            tlist.append(t)  ; mfboundlist.append(mfbound) ; mfunboundlist.append(mfunbound) ;  mlist.append(m) ; mstarlist.append(mstar) ; mxboundlist.append(mxbound) ; mxunboundlist.append(mxunbound)
            print(filename+" finished")
            
    massboost = 1e3
    
    tlist = asarray(tlist)  ; mlist = asarray(mlist) ; mfboundlist = asarray(mfboundlist)  ; mstarlist = asarray(mstarlist)  ; mfunboundlist = asarray(mfunboundlist) ; mxboundlist = asarray(mxboundlist) ; mxunboundlist = asarray(mxunboundlist)
    
    md = cumulative_trapezoid(mfboundlist/massboost, x = tlist, initial = 0.)
    mu = cumulative_trapezoid(mfunboundlist/massboost, x = tlist, initial = 0.)
    mxd = cumulative_trapezoid(mxboundlist/massboost, x = tlist, initial = 0.)
    mxu = cumulative_trapezoid(mxunboundlist/massboost, x = tlist, initial = 0.)
    
    clf()
    fig = figure()
    subplot(211)
    plot(tlist*tscale/24., mfboundlist/massboost, 'k.', label = '$z$ bound')
    plot(tlist*tscale/24., mfunboundlist/massboost, 'k.', mfc = 'none', label = '$z$ unbound')
    plot(tlist*tscale/24., mxboundlist/massboost, 'r*', label = '$x$ bound')
    plot(tlist*tscale/24., mxunboundlist/massboost, 'r*', mfc = 'none', label = '$x$ unbound')
    yscale('log')
    xlabel(r'$t$, d')  ; ylabel(r'${\rm d} M / {\rm d} t$')
    subplot(212)
    plot(tlist*tscale/24., md, 'k.', label = '$z$ bound')
    plot(tlist*tscale/24., mu, 'k.', mfc = 'none', label = '$z$ unbound')
    plot(tlist*tscale/24., mxd, 'rs', label = '$x$ bound')
    plot(tlist*tscale/24., mxu, 'rs', mfc = 'none', label = '$z$ unbound')
    plot(tlist*tscale/24., mlist/massboost, 'g*', mfc = 'none', label = 'total mass')
    plot(tlist*tscale/24., mstarlist/massboost, 'g*', label = 'stellar mass')    
    yscale('log')
    ylim(minimum(mlist.min()/massboost, median(mu)), mstarlist.max()/massboost)
    xlabel(r'$t$, d')  ; ylabel(r'$\Delta M,$ M$_\odot$')
    fig.set_size_inches(8.,10.)
    
    
    #    print("mass lost in vertical direction = ", md, "Msun")
        
################3 making uniform cubes:

def cubeset(ddir = 'T3M', narray = [300], barycenter = None, dx = 200., dy = 200., dz = 200., nx=100, nz=100, 
            absolute = False, prefix = 'from_array'):

    # x0 = 0. ; y0 = 0. ; z0=0.

    # barycenter = [0., 0.]
    
    # nx = 200
    
    if size(dx)<=1:
        xrange = [-dx, dx]
    else:
        xrange = dx
    if size(dy)<=1:
        yrange = [-dy, dy]
    else:
        yrange = dy
    if size(dz)<=1:
        zrange = [-dz, dz]
    else:
        zrange = dz
    
    for k in narray:
        if exists(ddir+'/'+prefix+'.prim.'+'{:05d}'.format(k)+'.athdf'):
            barypos = unicube(k, nx=nx, ny=nx, nz=nz, ddir=ddir, prefix = prefix, xrange = xrange, yrange=yrange, zrange=zrange, qua='r0', absolute = absolute, barycenter = barycenter, minlev=0)
            print("barycenter coordinates = ", barypos)
            barypos = [0.,0.,0.]
            unicube(k, nx=nx, ny=nx, nz=nz, ddir=ddir, prefix = prefix, xrange = xrange, yrange=yrange, zrange=zrange, qua='rho', absolute = absolute, barycenter = barypos, minlev=0)
            unicube(k, nx=nx, ny=nx, nz=nz, ddir=ddir, prefix = prefix, xrange = xrange, yrange=yrange, zrange=zrange, qua='press', absolute = absolute, barycenter = barypos, minlev=0)
            unicube(k, nx=nx, ny=nx, nz=nz, ddir=ddir, prefix = prefix, xrange = xrange, yrange=yrange, zrange=zrange, qua='Bcc1', absolute = absolute, barycenter = barypos, minlev=0)
            unicube(k, nx=nx, ny=nx, nz=nz, ddir=ddir, prefix = prefix, xrange = xrange, yrange=yrange, zrange=zrange, qua='Bcc2', absolute = absolute, barycenter = barypos, minlev=0)
            unicube(k, nx=nx, ny=nx, nz=nz, ddir=ddir, prefix = prefix, xrange = xrange, yrange=yrange, zrange=zrange, qua='Bcc3', absolute = absolute, barycenter = barypos, minlev=0)
                   
                
def sigmaset(narr):
    
    ddir = 'tintoD3_omega2'
    prefix = 'from_array'
    
    for k in narr:
        filename = ddir+'/'+prefix+'.prim.'+'{:05d}'.format(k)+'.athdf'
        if exists(filename):
            unicube(k, ddir= ddir, xrange = [-1000.,3000.], yrange=[-1500.,1000.], zrange=[-500.,500.], qua='rho', absolute = True, barycenter = [0.,0.,0.,], minlev=0, nx = 512, ny=512, nz=32, tcor = 1630., iflog = False)
            os.system('cp sigma.png '+filename+'_sigma.png')
    
def unicube(nfile, xrange = [-100., 100.], yrange = [-100., 100.], zrange = [-30., 30.], qua = 'rho', nx = 100, ny = 101, nz = 102, ddir = 'SG3', prefix = 'from_array', minlev = 1, absolute = False, barycenter = None, tcor = 0., iflog=True, photosphere = False):
    '''
    makes a uniform low-resolution datacube out of an AMR snapshot
    '''
    filename = ddir+'/'+prefix+'.prim.'+'{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, quantities = [qua], raw = True)
    
    levels = data['Levels']
    # first coordinate is everywhere the number of the volume    
    nlevels = size(levels)
    
    xstar, ystar = star_coords(data['Time']+t0)

    print(xstar, ystar)
    
    if absolute:
        if (qua == 'r0') and (barycenter == None):
            # find the barycenter of the most resolved level
            baryl = zeros(3)
            ctr = 0
            for l in arange(nlevels):
                if levels[l] >= levels.max():
                    x = data['x1v'][l,:] 
                    y = data['x2v'][l,:]                         
                    z = data['x3v'][l,:] 
                    # print('box N',l)
                    q = data[qua][l,:]
                    q = ma.masked_array(q, mask=isnan(q))
                    x3, y3, z3 = meshgrid(x,y,z)
                    w = (q > 0.5)
                    if w.sum() > 0:
                        baryl += asarray([x3[w].mean(), y3[w].mean(), z3[w].mean()])
                        ctr += 1
                    baryl /= double(ctr)
        else:
            baryl = barycenter           
        xout = (xrange[1]-xrange[0])*arange(nx)/double(nx-1)+xrange[0] + baryl[0]
        yout = (yrange[1]-yrange[0])*arange(ny)/double(ny-1)+yrange[0] + baryl[1]
    else:
        xout = (xrange[1]-xrange[0])*arange(nx)/double(nx-1)+xrange[0] + xstar
        yout = (yrange[1]-yrange[0])*arange(ny)/double(ny-1)+yrange[0] + ystar
    
    zout = (zrange[1]-zrange[0])*arange(nz)/double(nz-1)+zrange[0]
    
    print("dx(out) = ", (xrange[1]-xrange[0])/double(nx-1))
    print("dy(out) = ", (yrange[1]-yrange[0])/double(ny-1))
    print("dz(out) = ", (zrange[1]-zrange[0])/double(nz-1))
    
    dxout = (xrange[1]-xrange[0])/double(nx-1)
    dyout = (yrange[1]-yrange[0])/double(ny-1)
    dzout = (zrange[1]-zrange[0])/double(nz-1)
    
    qout = zeros([nx,ny,nz])
    dqout = zeros([nx,ny,nz])
    nout = zeros([nx,ny,nz])
    
    print("nlevels = ",nlevels)
    
    hfile = h5py.File(filename+'_'+qua+'_tabbox.hdf5', 'w')
    glo = hfile.create_group('globals')
    glo.attrs['Time'] = data['Time']
    glo.attrs['xstar'] = xstar
    glo.attrs['ystar'] = ystar

    geom = hfile.create_group('geometry')
    geom.create_dataset("x", data=xout)
    geom.create_dataset("y", data=yout)
    geom.create_dataset("z", data=zout)
    
    hfile.flush()
    
    for l in arange(nlevels):
        if levels[l] >= minlev:
            x = data['x1v'][l,:] 
            y = data['x2v'][l,:] 
            z = data['x3v'][l,:] 
            z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
            dx = x[1] - x[0] ; dy = y[1] - y[0]  ; dz = z[1] - z[0]
            dxeff = max(dxout, dx) ; dyeff = max(dyout, dy) ; dzeff = max(dzout, dz)
            # print("dz(in) = ", z[1]-z[0])
            # print('box N',l)
            q = data[qua][l,:]
            for i in arange(nx):
                if (x.max() >= (xout[i]-dxeff)) and (x.min() <= (xout[i]+dxeff)):
                    for j in arange(ny):
                        if (y.max() >= (yout[j]-dyeff)) and (y.min() <= (yout[j]+dyeff)):
                            for k in arange(nz):
                                if (z.max() >= (zout[k]-dzeff)) and (z.min() <= (zout[k]+dzeff)):
                                    wout = (x3 >= (xout[i]-dxeff)) * (x3 <= (xout[i]+dxeff)) * \
                                           (y3 >= (yout[j]-dyeff)) * (y3 <= (yout[j]+dyeff)) * \
                                           (z3 >= (zout[k]-dzeff)) * (z3 <= (zout[k]+dzeff))
                                    nout[i,j,k] += wout.sum()
                                    if wout.sum() > 0:
                                        qout[i,j,k] += q[wout].sum()
                                        dqout[i,j,k] += (q[wout]**2).sum()
            
            '''
            for i in arange(size(x)):
                if (x[i]>=xout[0]) & (x[i]<xout[-1]):
                    iout = abs(xout-x[i]).argmin()
                    for j in arange(size(y)):
                        if (y[j]>=yout[0]) & (y[j]<yout[-1]):
                            jout = abs(yout-y[j]).argmin()
                            for k in arange(size(z)):
                                if (z[k]>=zout[0]) & (z[k]<zout[-1]):
                                    kout = abs(zout-z[k]).argmin()
                                    #if q[k,j,i]>0.:
                                    #    print(iout, jout, kout)
                                    # if qout[iout, jout, kout] <=0.:
                                    qout[iout, jout, kout] += q[k,j,i]
                                    dqout[iout, jout, kout] += q[k,j,i]**2
                                    nout[iout, jout, kout] += 1
                                    # if q[k,j,i] > 1e-6:
                                        # print(iout, jout, kout,": ", qout[iout, jout, kout])
             '''
    qout[nout>0] /= nout[nout>0]
    dqout[nout>1] = sqrt(dqout[nout>1]/nout[nout>1]-qout[nout>1]**2)
    print("writing ",qua)
    q = hfile.create_group(qua)
    q.create_dataset(qua, data=qout)
    q.create_dataset('D '+qua, data=dqout)
    q.create_dataset('npoints', data=nout)
    print("in total, ", (nout>0).sum(), " points")
    hfile.flush()
    hfile.close()
    
    if qua == 'rho':
        sigma = qout.sum(axis = -1) * dzout # summing over Z
        
        # now plot it
        clf()
        fig = figure()
        if iflog:
            pc = pcolormesh(xout, yout, log10(transpose(sigma)), cmap = 'hot') # , vmin= log10(vrange[0]), vmax=log10(vrange[1]))
        else:
            pc = pcolormesh(xout, yout, transpose(sigma), cmap = 'hot')
        cb = colorbar()
        if iflog:
            cb.set_label(r'$\log_{10}\Sigma$, $M_\odot \, R_\odot^{-2}$')
        else:
            cb.set_label(r'$\Sigma$, $M_\odot \, R_\odot^{-2}$')
        xlabel(r'$X$, $R_\odot$')   ;   ylabel(r'$Y$, $R_\odot$')
        title(r'$t = '+str(round((data['Time']+tcor)*tscale/24.,2))+'$d')
        fig.set_size_inches(8. * (xrange[1]-xrange[0])/(yrange[1]-yrange[0]), 8.)
        savefig('sigma.png')
        show()
    
        if photosphere:
            #            zout3, yout3, xout3 = meshgrid(zout, yout, xout, indexing = 'ij')
            cumsigma = cumulative_trapezoid(qout, axis = -1, initial = 0) * dzout
            w1 = (cumsigma > 1.0)
            w2 = (cumsigma < 1.0)
            z1 = zout.max() - ((cumsigma < 1.0)).sum(axis = -1) * dzout 
            print(shape(cumsigma))
            print(z1.min(), '..', z1.max())
            clf()
            fig = figure()        
            pc = pcolormesh(xout, yout, z1, cmap = 'hot')
            xlabel(r'$X$, $R_\odot$')   ;   ylabel(r'$Y$, $R_\odot$')
            title(r'$t = '+str(round((data['Time']+tcor)*tscale/24.,2))+'$d')
            fig.set_size_inches(8. * (xrange[1]-xrange[0])/(yrange[1]-yrange[0]), 8.)
            savefig('photosphere.png')
            show()
            
    
    
    if absolute and (qua == 'r0'):
        return baryl
    
def plotbox(nfile, qua = 'rho', nslices = 3, ddir = 'SG3', vrange=[-1e-9, 1e-9], iflog=False, zrange = None):
    
    filename = ddir+'/from_array.prim.'+'{:05d}'.format(nfile)+'.athdf'
    hfile = h5py.File(filename+'_'+qua+'_tabbox.hdf5', 'r')
    
    geom=hfile["geometry"]
    glo=hfile["globals"]
    x = geom['x'][:] ; y = geom['y'][:]  ; z = geom['z'][:]
    
    x2, y2 = meshgrid(x,y)

    print(hfile[qua][qua])
    
    q = hfile[qua][qua][:]
    hfile.close()
    
    if zrange is None:
        zmax = z.max() ; zmin = z.min()
    else:
        zmax = zrange[1] ; zmin = zrange[0]
        
    zslices = (zmax - zmin) * arange(nslices)/double(nslices-1)+zmin
    
    print(shape(q))
    print(size(x), size(y), size(z))
    
    clf()
    fig = figure()
    for k in arange(nslices):
        kz = abs(z-zslices[k]).argmin()
        subplot(1, nslices, k+1)
        print(q[:,:, kz].min(), q[:,:, kz].max())
        if iflog:
            pc = pcolormesh(x, y, transpose(log10(q[:,:, kz])), vmin= log10(vrange[0]), vmax=log10(vrange[1]))
        else:
            pc = pcolormesh(x, y, transpose((q[:,:, kz])), vmin= vrange[0], vmax=vrange[1])
        title(r"$z = "+str(round(zslices[k], 3))+"$")
    colorbar()
    fig.set_size_inches(4.*nslices, 4.)    
    savefig('plotbox.png')    

def cube_Fourier_rphi(nfile, qua = 'Bcc', ddir = 'tintoD3_high600_zoomin', nF=20, prefix = 'from_array.prim', logbins = True):
    '''
    requires two datacubes of X- and Y-components of a vector field to reproduce the Fourier transforms of its phi and r components
    qua may be Bcc or vel
    '''
    filename = ddir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'
    hfileX = h5py.File(filename+'_'+qua+'1_tabbox.hdf5', 'r')
    hfileY = h5py.File(filename+'_'+qua+'2_tabbox.hdf5', 'r')    
    
    geom=hfileX["geometry"]
    glo =hfileX["globals"]
    x = geom['x'][:] ; y = geom['y'][:]  ; z = geom['z'][:]
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    dz = z[1] - z[0]
    
    z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
    r3 = sqrt(x3**2+y3**2+z3**2)
    
    # print(hfileX.keys())

    qx = hfileX[qua+'1'][qua+'1'][:] # assuming the shapes are identical 
    qy = hfileY[qua+'2'][qua+'2'][:] 
    
    qr = qx * x3 / r3 + qy * y3 / r3 # radial component
    qphi = qy * x3 / r3 - qx * y3 / r3 # azimuthal component
    
    qrnorm = (qr**2).sum() # * dx*dy*dz # if q is B, this is an estimate for total energy
    qphinorm = (qphi**2).sum() # * dx*dy*dz # if q is B, this is an estimate for total energy
    
    Fq_r = fft.fftn(qr, norm='ortho') # B^2 per unit minimal frequency (\nu_min = 2/dx = 2/dy = 2/dz)
    Fq_phi = fft.fftn(qphi, norm='ortho') # B^2 per unit minimal frequency (\nu_min = 2/dx = 2/dy = 2/dz)
            
    # frequency meshes:
    lfreq_x = fft.fftfreq(size(x), dx) 
    lfreq_y = fft.fftfreq(size(y), dy)
    lfreq_z = fft.fftfreq(size(z), dz)
    
    lx3, ly3, lz3 = meshgrid(lfreq_x, lfreq_y, lfreq_z)
    lfreqsq = lx3**2+ly3**2+lz3**2
    dk3 = (lfreq_x[1]-lfreq_x[0]) * (lfreq_y[1]-lfreq_y[0]) * (lfreq_z[1]-lfreq_z[0]) # volume element in k space
    print("dk3 = ", dk3)
    print(nF, " bins\n")
    if logbins:
        binF = (lfreq_x.max()/lfreq_x[lfreq_x > 0.].min()) ** (arange(nF+1)/double(nF)-1.) * lfreq_x.max()  # real frequency is binF/lscale[ksize]
        binF[0] = 0.
    else:
        binF = ((lfreq_x.max()**(1./3.) - lfreq_x[lfreq_x>0.].min()**(1./3.)) * (arange(nF+1)/double(nF)) + lfreq_x[lfreq_x>0.].min()**(1./3.))**3

    pds_r = zeros(nF) ;    dpds_r = zeros(nF) ; pds_phi = zeros(nF) ;    dpds_phi = zeros(nF) ; npoints = zeros(nF)

    filename_Fr = ddir+'/'+prefix+'.{:05d}'.format(nfile)+'_'+qua+'r_tabboxF'
    filename_Fphi = ddir+'/'+prefix+'.{:05d}'.format(nfile)+'_'+qua+'phi_tabboxF'
    fout_r = open(filename_Fr+'.dat', 'w+')
    fout_phi = open(filename_Fphi+'.dat', 'w+')
    
    print("Parceval test: ", (Fq_r.real**2+Fq_r.imag**2).sum()/qrnorm, "; ", (Fq_phi.real**2+Fq_phi.imag**2).sum()/qphinorm)    
    
    for kF in arange(nF):      
        w = (lfreqsq >= (binF[kF])**2) * (lfreqsq < (binF[kF+1])**2)
        # print(w.sum())
        if(w.sum()>0):
            norm = 4.*pi/3. * (binF[kF+1]**3-binF[kF]**3) / (binF[kF+1]-binF[kF])
            pds_r[kF] += ((Fq_r.real**2+Fq_r.imag**2)[w]).mean() * norm * 2. / qrnorm / dk3
            dpds_r[kF] += ((Fq_r.real**2+Fq_r.imag**2)[w]).std() * norm * 2. / qrnorm / dk3
            pds_phi[kF] += ((Fq_phi.real**2+Fq_phi.imag**2)[w]).mean() * norm * 2. / qphinorm / dk3
            dpds_phi[kF] += ((Fq_phi.real**2+Fq_phi.imag**2)[w]).std() * norm * 2. / qphinorm / dk3
            npoints[kF] += w.sum()
        fout_r.write(str(binF[kF])+' '+str(binF[kF+1])+' '+str(pds_r[kF])+' '+str(dpds_r[kF])+'\n')
        fout_phi.write(str(binF[kF])+' '+str(binF[kF+1])+' '+str(pds_phi[kF])+' '+str(dpds_phi[kF])+'\n')
    fout_r.flush() ;    fout_r.close()
    fout_phi.flush() ;    fout_phi.close()
    
    binc = (binF[1:]+binF[:-1])/2.    
    bins = (binF[1:]-binF[:-1])/2. 
    
    clf()
    fig = figure()
    errorbar(binc, pds_r, xerr = bins, yerr = dpds_r, fmt='.k')
    errorbar(binc, pds_phi, xerr = bins, yerr = dpds_phi, fmt='og', mfc = 'none')
    xscale('log') ; yscale('log')
    xlabel(r'$k$, $R_\odot^{-1}$', fontsize = 14) ; ylabel(r'$\frac{1}{E_{\rm M}}\frac{{\rm d}E_{\rm M}}{{\rm d}k}$', fontsize=14)
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=14, length=1, width=1., which='major', direction = "in")
    
    fig.set_size_inches(6.,5.)
    # savefig(filename_F+'_rphi.png')
    show()
    
def cube_Fourier(nfile, qua = 'rho', ddir = 'GT', nF=20, prefix = 'from_array.prim', logbins = True):
    '''
    takes a 3D data cube (isotropic), computed Fourier power and plots a 1D spetral density dE/dk normalized by the integral power
    '''    
    
    filename = ddir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'
    hfile = h5py.File(filename+'_'+qua+'_tabbox.hdf5', 'r')
    
    geom=hfile["geometry"]
    glo=hfile["globals"]
    x = geom['x'][:] ; y = geom['y'][:]  ; z = geom['z'][:]
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    dz = z[1] - z[0]
    
    z3, y3, x3 = meshgrid(z,y,x, indexing='ij')

    q = hfile[qua][qua][:]
    
    # normalization:
    qnorm = (q**2).sum() # * dx*dy*dz # if q is B, this is an estimate for total energy
    # qnorm /= (x[-1]-x[0]) * (y[-1]-y[0]) * (z[-1]-z[0])
    
    # now Fourier transform:
    Fq = fft.fftn(q, norm='ortho') # B^2 per unit minimal frequency (\nu_min = 2/dx = 2/dy = 2/dz)
            
    # frequency meshes:
    lfreq_x = fft.fftfreq(size(x), dx) 
    lfreq_y = fft.fftfreq(size(y), dy)
    lfreq_z = fft.fftfreq(size(z), dz)
    
    lx3, ly3, lz3 = meshgrid(lfreq_x, lfreq_y, lfreq_z)
    lfreqsq = lx3**2+ly3**2+lz3**2
    dk3 = (lfreq_x[1]-lfreq_x[0]) * (lfreq_y[1]-lfreq_y[0]) * (lfreq_z[1]-lfreq_z[0]) # volume element in k space
    print("dk3 = ", dk3)
    print(nF, " bins\n")
    if logbins:
        binF = (lfreq_x.max()/lfreq_x[lfreq_x > 0.].min()) ** (arange(nF+1)/double(nF)-1.) * lfreq_x.max()  # real frequency is binF/lscale[ksize]
        binF[0] = 0.
    else:
        binF = ((lfreq_x.max()**(1./3.) - lfreq_x[lfreq_x>0.].min()**(1./3.)) * (arange(nF+1)/double(nF)) + lfreq_x[lfreq_x>0.].min()**(1./3.))**3
    
    print(binF)
    
    # ii =input('F')
    
    pds = zeros(nF)
    dpds = zeros(nF)
    npoints = zeros(nF)

    filename_F = ddir+'/'+prefix+'.{:05d}'.format(nfile)+'_'+qua+'_tabboxF'

    fout = open(filename_F+'.dat', 'w+')
    
    print("Parceval test: ", (Fq.real**2+Fq.imag**2).sum()/qnorm)
    # ii =input("P")
    
    for kF in arange(nF):      
        w = (lfreqsq >= (binF[kF])**2) * (lfreqsq < (binF[kF+1])**2)
        # print(w.sum())
        if(w.sum()>0):
            norm = 4.*pi/3. * (binF[kF+1]**3-binF[kF]**3) / (binF[kF+1]-binF[kF])
            pds[kF] += ((Fq.real**2+Fq.imag**2)[w]).mean() * norm * 2. / qnorm / dk3
            dpds[kF] += ((Fq.real**2+Fq.imag**2)[w]).std() * norm * 2. / qnorm / dk3
            npoints[kF] += w.sum()
        fout.write(str(binF[kF])+' '+str(binF[kF+1])+' '+str(pds[kF])+' '+str(dpds[kF])+'\n')
    fout.flush()
    fout.close()
    
    binc = (binF[1:]+binF[:-1])/2.    
    bins = (binF[1:]-binF[:-1])/2. 
        
    clf()
    fig = figure()
    errorbar(binc, pds, xerr = bins, yerr = dpds, fmt='.k')
    xscale('log') ; yscale('log')
    xlabel(r'$k$, $R_\odot^{-1}$', fontsize = 14) ; ylabel(r'$\frac{1}{E_{\rm M}}\frac{{\rm d}E_{\rm M}}{{\rm d}k}$', fontsize=14)
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=14, length=1, width=1., which='major', direction = "in")
    
    fig.set_size_inches(6.,5.)
    savefig(filename_F+'.png')

def breakfun(x, anorm, af0, a):
    return anorm / ((x/af0)**a + 1.)
    
def aver_Fourier(narr, qua = 'rho', ddir = 'GT', prefix = 'from_array.prim'):
    '''
    averages a number of Fourier spectra with identical frequency bins
    '''    
    
    nnarr = size(narr)
    
    for k in arange(nnarr):
        filename_F = ddir+'/'+prefix+'.'+'{:05d}'.format(narr[k])+'_'+qua+'_tabboxF'
        print(filename_F)
        lines = loadtxt(filename_F+'.dat')
        if k==0:
            binF1 = lines[:,0]
            binF2 = lines[:,1]
            binc = (binF1+binF2)/2.
            bins = (-binF1+binF2)/2.
            binF = concatenate([binF1, [binF2[-1]]])
            nb = size(binF1)
            p2d = zeros([nb,nnarr])
            dp2d = zeros([nb,nnarr])
        p2d[:,k] = lines[:,2]
        dp2d[:,k] = lines[:,3]
    
    clf()
    pcolor(binc, narr, transpose(p2d))
    xlabel(r'$k$') ; ylabel(r'$N$')
    xscale('log')
    savefig('faver2d.png')
    show()
    
    pmean = p2d.mean(axis = 1)
    pstd = sqrt((p2d.std(axis=1)**2 + dp2d.mean(axis=1))**2/double(nnarr))
    
    # fitting with a lognormal law
    wpos = pmean > 0.
    bnorm = 100. ; bf0 = 0.01 ; aslope = 1.
        
    cfit, cov = curve_fit(breakfun, binc[wpos], pmean[wpos], sigma = pstd[wpos], p0 = (bnorm, bf0, aslope))
    
    print("norm = ", cfit[0], '+/-', sqrt(cov[0,0]))
    print("f0 = ", cfit[1], '+/-', sqrt(cov[1,1]))
    print("slope = ", cfit[2], '+/-', sqrt(cov[2,2]))

    clf()
    fig = figure()
    plot(binc, breakfun(binc, cfit[0], cfit[1], cfit[2]), 'r-')
    errorbar(binc, pmean, xerr = bins, yerr = pstd, fmt='.k')
    xscale('log') ; yscale('log')
    xlabel(r'$k$, $R_\odot^{-1}$', fontsize = 14) ; ylabel(r'${\rm d}\ln E / {\rm d}k$', fontsize = 14)
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=14, length=1, width=1., which='major', direction = "in")
    fig.set_size_inches(6., 5.)
    savefig(ddir+'/caver.png')
    savefig(ddir+'/caver.pdf')
    show()
    
    # ASCII output 
    fout = open(ddir + '/caver_'+qua+'.dat', 'w+')
    fout.write('# f1 f2 PDS dPDS\n')
    nbins = size(binc)    
    
    for k in arange(nbins):
        fout.write(str(binF1[k])+' '+str(binF2[k])+' '+str(pmean[k])+' '+str(pstd[k])+'\n')
        
    fout.flush()
    fout.close()

def three_Fourier(ddir = 'tintoD3_high600_zoomin', quas = ['Bccr', 'Bccphi', 'Bcc3'], labelsequence = [r'$B_\varpi$', r'$B_\varphi$', r'$B_z$']):
    
    formatsequence = ['ok', 'xr', 'dg']
    

    nqs = size(quas)
    
    clf()
    fig = figure()
    
    for k in arange(nqs):
        lines = loadtxt(ddir + '/caver_'+quas[k]+'.dat')
        binf1 = lines[:,0] ; binf2 = lines[:,1] ; pmean = lines[:,2] ; pstd = lines[:,3]
        errorbar((binf1+binf2)/2., pmean, xerr = (-binf1+binf2)/2., yerr = pstd, fmt = formatsequence[k], label=labelsequence[k], mfc = 'none')
        
    legend()
    xscale('log') ; yscale('log')
    xlabel(r'$k$, $R_\odot^{-1}$', fontsize = 14) ; ylabel(r'${\rm d}\ln E / {\rm d}k$', fontsize = 14)
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=14, length=1, width=1., which='major', direction = "in")
    fig.set_size_inches(6., 4.)
    savefig(ddir+'/caver3.png')
    savefig(ddir+'/caver3.pdf')
    show()
    
##########################################    
# distributions in j and energy
    
def deng_2d(narr, ddir = 'Tsq1T_flat'):
    '''
    2D-distribution in energy; requires dat-files already calculated by deng 
    '''
    nf = size(narr)
    print(size(ddir))
    njbins = 100
    
    ndir = size(ddir)
    
    tarr = double(narr) * 2. # temporary! 
    mplus = zeros([nf, njbins])
    
    exist = ones(nf, dtype = bool)
    
    for k in arange(nf):
        if ndir <= 1:
            filename = ddir+'/pois.out1.'+'{:05d}'.format(narr[k])+'.athdf'
        else:
            filename = ddir[k]+'/pois.out1.'+'{:05d}'.format(narr[k])+'.athdf'
        if exists(filename+'_edist0.5.dat'):
            lines = loadtxt(filename+'_edist0.5.dat') # note the rthresh!!!
            # print(shape(lines))
            if k == 0:
                e1 = lines[:,0]   ; e2 = lines[:,1]
                earr = (e1+e2)/2.                
            mplus[k,:] = lines[:,2]
        else:
            exist[k] = False
            
    nex = exist.sum()
    tarr = tarr[exist]
    
    mplus1 = zeros([nex,njbins])
    
    for k in arange(njbins):
        mplus1[:,k] = (mplus[:,k])[exist]
            
    clf()    
    fig =figure()
    pcolormesh(earr, (tarr-t0)*tscale/24., mplus1)
    plot(tarr*0., (tarr-t0)*tscale/24., 'w:')
    xlabel(r'$B$')    ;    ylabel(r'$t$, d')
    fig.set_size_inches(4.,10.)
    savefig('deng2d.png')
    fig =figure()
    nslice = abs((tarr-t0)*tscale/24. - 17.7).argmin()
    mmax = mplus1[0,:].max()

    e0 = addmass * rstar / rzero**2
    
    clf()
    fig = figure()
    gs = gridspec.GridSpec(2, 1, height_ratios=[5,1])
    subplot(gs[1])
    plot(earr/e0, mplus1[0,:], 'r-')
    plot(earr/e0, mplus1[nslice,:], '.k')
    plot([0.,0.], [mmax * 1e-6, mmax], 'k:')
    xlabel(r'$E/E_0$')    ;    ylabel(r'$dM/dE$')
    yscale('log') ; ylim(mmax * 1e-6, mmax)
    title(r'$t = {:.1f} $d'.format(round(tarr[nslice]-t0)*tscale/24.,2))
    xlim(-2.5,2.5)
    # fig.set_size_inches(4.,3.)
    # fig.tight_layout()
    # savefig('deng2d_fl.png')
    # clf()    
    # fig =figure()
    subplot(gs[0])
    pcolormesh(earr/e0, (tarr-t0)*tscale/24., log10(mplus1+median(mplus1[mplus1>0.])))
    plot(tarr*0., (tarr-t0)*tscale/24., 'w:')
    plot(tarr*0.-1., (tarr-t0)*tscale/24., 'w:')
    xlim(-2.5,2.5)
    # xlabel(r'$E$')    
    ylabel(r'$t$, d')
    fig.set_size_inches(4.,12.)
    fig.tight_layout()
    savefig('deng2d_log.png')      
    
##################    

def dangmo_global(nfile1, nfile2, ddir1 = 'GT', ddir2 = 'SD3'):
    '''
    first is assumed to be global, second star-frame
    '''

    # global:
    filename1 = ddir1+'/pois.out1.'+'{:05d}'.format(nfile1)+'.athdf'
    lines = loadtxt(filename1+'_jdist.dat')
    t1 = lines[0,0] 
    print("t1 = ", t1)
    j01 = lines[0,1]
    lines = lines[1:,:]
    j1 = lines[:,0]   ; j2 = lines[:,1]
    jarr1 = (j1+j2)/2. * sqrt(2.)
    mbins1=lines[:,2] / 1e3
    rbins1=lines[:,3]
   
    # star-frame:
    filename2 = ddir2+'/pois.out1.'+'{:05d}'.format(nfile2)+'.athdf'
    lines = loadtxt(filename2+'_jdist.dat')
    t2 = lines[0,0] 
    print("t2 = ", t2)
    j02 = lines[0,1] * sqrt(2.)
    lines = lines[1:,:]
    j1 = lines[:,0]   ; j2 = lines[:,1]
    jarr2 = (j1+j2)/2. * sqrt(2.)
    mbins2=lines[:,2]
    rbins2=lines[:,3]
    
    clf()
    plot(jarr1/j01, mbins1, 'k-')
    plot(jarr1/j01, mbins1*rbins1, 'k:')
    plot(jarr2/j02, mbins2, 'r-')
    plot(jarr2/j02, mbins2*rbins2, 'r:')
    xlabel(r'$j/j0$')
    yscale('log')
    savefig('jdist_compare.png')
    
    
def dangmo_2d(narr, ddir = 'Tsq1T_flat'):
    
    nf = size(narr)
    print(size(ddir))
    njbins = 100
    
    ndir = size(ddir)
    
    tarr = double(narr) * 2. # temporary! 
    mplus = zeros([nf, 2*njbins])
    Ltot = zeros(nf)
    Mtot = zeros(nf)
    exist = ones(nf, dtype=bool)
    #     mminus = zeros([nf, njbins])
    
    for k in arange(nf):
        if ndir <= 1:
            filename = ddir+'/pois.out1.'+'{:05d}'.format(narr[k])+'.athdf'
        else:
            filename = ddir[k]+'/pois.out1.'+'{:05d}'.format(narr[k])+'.athdf'
        if not(exists(filename+'_jdist0.5.dat')):
            exist[k] = False
        else:
            lines = loadtxt(filename+'_jdist0.5.dat')
            print(shape(lines))
            if k == 0:
                j1 = lines[:,0]   ; j2 = lines[:,1]
                jarr = (j1+j2)/2.
                jarr = concatenate([-jarr[::-1], jarr])
                
            mplus[k,:njbins] = lines[::-1,3]  ; mplus[k,njbins:] = lines[:,2]
            Mtot[k] = mplus[k,:].sum()
            Ltot[k] = (jarr*mplus[k,:]).sum()

    tarr = tarr[exist]
    Ltot = Ltot[exist]
    Mtot = Mtot[exist]
    
    nex = exist.sum()
    mplus1 = zeros([nex, 2*njbins])
    
    for k in arange(2*njbins):
        mplus1[:,k] = (mplus[:,k])[exist]
    
    print(shape(mplus1))
    print(shape(tarr), nex)
    
    clf()
    subplot(211)
    plot((tarr-t0) * tscale, Ltot/Mtot, '.k')
    plot((tarr-t0) * tscale, tarr*0.+sqrt(2.*addmass*rper), ':r')
    # xlabel(r'$t$') ; 
    ylabel(r'$j$')
    subplot(212)
    plot((tarr-t0)*tscale, Mtot*1e-3, '.k')
    plot(tarr, tarr*0.+1.4, ':r')
    savefig('ndangmo.png')

    clf()    
    fig =figure()
    pcolormesh(jarr, (tarr-t0)*tscale/24., mplus1) # +mplus[mplus>0.].min()))
    plot(tarr*0.+sqrt(2.*addmass*rper), (tarr-t0)*tscale/24., 'w:')
    xlabel(r'$j$')    ;    ylabel(r'$t$, d')
    fig.set_size_inches(4.5,10.)
    savefig('dangmo2d.png')
    
    nslice = 80
    mmax = mplus1[0,:].max()
    
    j0 = sqrt(addmass*rper)
    clf()
    fig = figure()
    gs = gridspec.GridSpec(2, 1, height_ratios=[5,1])
    subplot(gs[1])
    plot(jarr/j0, mplus1[0,:], 'r-')
    plot(jarr/j0, mplus1[nslice,:], '.k')
    plot([sqrt(2.),sqrt(2.)], [mmax*1e-6, mmax], 'k:')
    plot([1.,1.], [mmax*1e-6, mmax], 'k:')
    xlim(-1.,3.)
    xlabel(r'$j/\sqrt{GM_{\rm BH}R_{\rm p}}$')    
    ylabel(r'$dM/dj$')
    title(r'$t = {:.1f} $d'.format(round(tarr[nslice]-t0)*tscale/24.,2))
    yscale('log') ; ylim(mmax*1e-6, mmax)
    # fig.set_size_inches(4.5,3.)
    # fig.tight_layout()
    # savefig('dangmo2d_fl.png')   
    #clf()    
    #fig =figure()
    subplot(gs[0])
    pcolormesh(jarr/j0, (tarr-t0)*tscale/24., log10(mplus1+median(mplus1[mplus1>0.])))
    plot(tarr*0.+sqrt(2.), (tarr-t0)*tscale/24., 'w:')
    plot(tarr*0.+1., (tarr-t0)*tscale/24., 'w:')
    xlim(-1.,3.)
    # xlabel(r'$j/\sqrt{GM_{\rm BH}R_{\rm p}}$')    
    ylabel(r'$t$, d')
    fig.set_size_inches(4.,12.)
    fig.tight_layout()
    savefig('dangmo2d_combo.png')
    
def ndangmo(narr, ddir = 'Tsq1T_flat', ifj = True, ife = False):
    '''
    multiple distributions in j or E
    
    '''
    ndir = size(ddir)
    
    nf = size(narr)
    
    tarr = zeros(nf)
    marr = zeros(nf)
    earr = zeros(nf)
    jarr = zeros(nf)
    
    masks = zeros(nf, dtype = bool)
    
    if ndir <= 1:
        if ifj:
            fout_j = open(ddir+'/ndangmo_j.dat', 'w')
        if ife:
            fout_e = open(ddir+'/ndangmo_e.dat', 'w')
    else:
        if ifj:
            fout_j = open(ddir+'/ndangmo_j.dat', 'w')
        else:
            fout_e = open(ddir+'/ndangmo_e.dat', 'w')
        
    for k in arange(nf):
        if ndir <= 1:
            dir = ddir
        else:
            dir = ddir[k]
        if ifj:
            t, m, j = dangmo(narr[k], minlev=0, maxlev=6, dir=dir) #, rthresh=0.5)
        if ife:
            t, m, e = deng(narr[k], minlev = 0, maxlev = 6, dir = dir, rthresh=0.5)
        if m is None:
            masks[k]=True
        else:    
            tarr[k] = t ; marr[k] = m 
            if ifj:
                jarr[k] = j 
                print(t, " ", m, " ", j)
                fout_j.write(str(t)+" "+str(m)+" "+str(j)+"\n")
            if ife:
                earr[k] = e
                print(t, " ", m, " ", e)
                fout_e.write(str(t)+" "+str(m)+" "+str(e)+"\n")
            # energy distribution:
    if ife or ifj:
        
        if masks.sum()>0:
            marr = ma.masked_array(marr, mask=masks)
            tarr = ma.masked_array(tarr, mask=masks)
        
        if ifj:
            fout_j.flush()
            fout_j.close()
        if ife:
            fout_e.flush()
            fout_e.close()
    
        clf()
        subplot(211)
        plot(tarr, marr/1e3, '.k')
        plot(tarr, tarr*0.+0.9, ':r')
        plot(tarr, tarr*0.+1.4, ':r')
        ylabel(r'$M/M_\odot$')
        subplot(212)
        if ifj:
            plot(tarr, jarr/marr, '.k')
            plot(tarr, tarr*0.+sqrt(2.*addmass*rper), ':r')
            xlabel(r'$t$') ; ylabel(r'$j$')
        if ife:
            plot(tarr, earr/marr, '.k')
            plot(tarr, tarr*0., ':r')
            xlabel(r'$t$') ; ylabel(r'$E$')        
        savefig('ndangmo.png')
    
def dangmo(nfile, minlev = 3, maxlev = 5, dir = 'SG3'):
    '''
    angular momentum distribution
    '''
    filename = dir+'/from_array.prim.'+'{:05d}'.format(nfile)+'.athdf'

    if not(exists(filename)):
        return 0., None, None
    data = athena_read.athdf(filename, quantities = ['rho', 'vel1', 'vel2', 'r0'], raw = True)
    levels = data['Levels']

    t = data['Time']
    
    nlevels = size(levels)

    njbins = 100
    j0 = sqrt(2. * rper * addmass)
    jbins = j0 * (4. * arange(njbins+1)/double(njbins)-1.)
    mbins = zeros(njbins)
    rbins = zeros(njbins)
    
    mtot = 0. ; jtot = 0. ; mass = 0.

    tstar = sqrt(rper**3/addmass) * 2.*pi
    
    fout = open(filename+'_jdist.dat', 'w')
    fout.write(str(t/tstar)+' '+str(j0)+' 0 0\n')
    
    for k in arange(nlevels):
        if (levels[k]>=minlev) * (levels[k]<=maxlev):
            x = data['x1v'][k,:] 
            y = data['x2v'][k,:] 
            z = data['x3v'][k,:] 
            z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
            dx = x[1]-x[0]
            dy = y[1]-y[0] # data['x2f'][k,1]-data['x2f'][k,0]
            dz = z[1]-z[0] #data['x3f'][k,1]-data['x3f'][k,0]
            dv = dx * dy * dz
            dm = data['rho'][k,:] * dv
            vx = data['vel1'][k,:] ; vy = data['vel2'][k,:]
            j = (x3 * vy - y3 * vx) # net angular momentum
            r0 = data['r0'][k,:]
            mass += (dm*r0).sum()
            
            for q in arange(njbins):
                w = (j>=jbins[q]) * (j<jbins[q+1])
                wneg = ((-j)>=jbins[q]) * ((-j)<jbins[q+1]) # * (r0 > rthresh)
                if w.sum() > 0:
                    mbins[q] += (dm*w).sum() # total mass in the j bin
                    rbins[q] += (dm*w*r0).sum() # total mass in the j bin
                    # how to estimate the uncertainties?
               
    for q in arange(njbins):
        mtot += mbins[q]
        jtot += mbins[q] * (jbins[q]+jbins[q+1])/2.
        fout.write(str(jbins[q])+' '+str(jbins[q+1])+' '+str(mbins[q])+' '+str(rbins[q]/mbins[q])+'\n')
    fout.flush()
    fout.close()
    
    print("Mtot = ", mtot, " = ", mass)
    print("Jtot = ", jtot, " = Mtot * ", jtot/mtot)
    
    clf()
    plot((jbins[1:]+jbins[:-1])/2., mbins, 'k.')
    errorbar((jbins[1:]+jbins[:-1])/2., mbins, fmt='k.', xerr = (jbins[1:]-jbins[:-1])/2.)
    errorbar((jbins[1:]+jbins[:-1])/2., rbins, fmt='r.', xerr = (jbins[1:]-jbins[:-1])/2.)
    # errorbar((jbins[1:]+jbins[:-1])/2., mbins_neg, fmt='bs', xerr = (jbins[1:]-jbins[:-1])/2.)
    # errorbar((jbins[1:]+jbins[:-1])/2., mbins_tot, fmt='o', fillstyle='none', xerr = (jbins[1:]-jbins[:-1])/2., ecolor='k')
    # errorbar((jbins[1:]+jbins[:-1])/2., mbins_tot_neg, fmt='s', fillstyle='none', xerr = (jbins[1:]-jbins[:-1])/2., ecolor='b')
    plot(jbins[1:]*0.+j0, mbins, 'r:')
    xlabel(r'$j$') ; ylabel(r'$dM/dj$')
    # xscale('log') ; 
    yscale('log')
    savefig(dir+'/jdist.png')
    
    print("j0  = ", j0)
    
    return t, mtot, jtot

def adists(narr, ddir = 'tintoD3_omega1', recalc=True, ifbernoulli = False):
    
    nnarr = size(narr)
    
    tar = []
    mar = [] # list of arrays
    msar = []
    a1ar = [] # list of arrays
    a2ar = [] # list of arrays
    
    mmax = 0.
    
    for k in narr:
        if recalc:
            deng(k, minlev = 0, dir = ddir, ifakin = True, ifbernoulli=ifbernoulli)
            
        filename = ddir+'/adist{:05d}'.format(k)+'.dat'
        print("reading "+filename)
        lines = loadtxt(filename)
        time = lines[0,0] 
        tar.append(time)
        a1 = lines[1:,0] ; a2 = lines[1:,1] ; m = lines[1:,2] ; ms = lines[1:,3]
        a1ar.append(a1)  ; a2ar.append(a2) ; mar.append(m) ; msar.append(ms)
       
    clf()
    fig = figure()
    subplot(211)
    for k in arange(nnarr):
        a1 = a1ar[k] ; a2 = a2ar[k] ;  m = mar[k] ; ms = msar[k]
        scatter((a1+a2)/2., m, c = (tar[k]/tar[-1], 1-tar[k]/tar[-1],0))
        # scatter((a1+a2)/2. / (tar[k]/tar[-1])**(2./3.), m, edgecolors = (tar[k]/tar[-1], 1-tar[k]/tar[-1],0), facecolors='none')
        # plot((a1+a2)/2., m, 'k.')
        # errorbar((a1+a2)/2., m, fmt='k.', xerr = (a2-a1)/2.)
        # plot((a1+a2)/2., ms, 'r*')
        # errorbar((a1+a2)/2., ms, fmt='r*', xerr = (a2-a1)/2.)
        # print(m)
        mmax = maximum(m.max(), mmax)      
    ylim(mmax*1e-4, mmax*10.)
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=14, length=1, width=1., which='major', direction = "in")
    ylabel(r'$dM/d\ln a$', fontsize=16)
    yscale('log');  xscale('log')
    subplot(212)
    for k in arange(nnarr):
        a1 = a1ar[k] ; a2 = a2ar[k] ;  m = mar[k] ; ms = msar[k]        
        # plot((a1+a2)/2., m, 'k.')
        # errorbar((a1+a2)/2., m, fmt='k.', xerr = (a2-a1)/2.)
        scatter((a1+a2)/2. , ms, c = (tar[k]/tar[-1], 1-tar[k]/tar[-1],0))
        # scatter((a1+a2)/2. / (tar[k]/tar[-1])**(2./3.), ms, edgecolors = (tar[k]/tar[-1], 1-tar[k]/tar[-1],0), facecolors='none')
        # plot((a1+a2)/2., ms, 'r*')
        # errorbar((a1+a2)/2., ms, fmt='r*', xerr = (a2-a1)/2.)
    # colorbar()
    ylim(mmax*1e-4, mmax*10.)
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=14, length=1, width=1., which='major', direction = "in")
    yscale('log');  xscale('log')
    xlabel(r'$a_{\rm eff}$', fontsize=16) ; ylabel(r'$dM/d\ln a$', fontsize=16)
    fig.set_size_inches(8.,8.)
    savefig(ddir+'/akins.png')      
        
    

def deng(nfile, minlev = 3, maxlev = 5, ddir = 'SG3', rthresh = 0.0, ifbernoulli = False, ifakin = False, prefix = 'from_array.prim'):
    '''
    distribution in Bernoulli parameter
    if ifbernoulli is on, thermal energy is added, otherwise it is only mechanical 
    if ifakin is on, the energy (for bound matter) is converted to semimajor axis
    '''
        
    filename = ddir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'

    if not(exists(filename)):
        return 0., None, None

    if ifbernoulli:
        data = athena_read.athdf(filename, quantities = ['rho', 'press', 'vel1', 'vel2', 'vel3', 'r0'], raw = True)
    else:
        data = athena_read.athdf(filename, quantities = ['vel1', 'vel2', 'vel3', 'r0'], raw = True)
    levels = data['Levels']

    t = data['Time']
    
    nlevels = size(levels)

    nebins = 100
    e0 = addmass * rstar / rzero**2
    xi = 1.64 #  correction by Ryu (check!)
    
    ebins = (2. * arange(nebins+1)/double(nebins)-1.) * 4.
    mbins = zeros(nebins)
    msbins = zeros(nebins)
    
    mtot = 0. ; etot = 0. 

    fout = open(filename+'_edist'+str(rthresh)+'.dat', 'w')

    rgrav = addmass/1e3 * 2.1218e-3;
    
    for k in arange(nlevels):
        if (levels[k]>=minlev) * (levels[k]<=maxlev):
            x = data['x1v'][k,:] 
            y = data['x2v'][k,:] 
            z = data['x3v'][k,:] 
            z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
            dx = x[1]-x[0]
            dy = y[1]-y[0] # data['x2f'][k,1]-data['x2f'][k,0]
            dz = z[1]-z[0] #data['x3f'][k,1]-data['x3f'][k,0]
            dv = dx * dy * dz
            dm = data['rho'][k,:] * dv
            vx = data['vel1'][k,:] ; vy = data['vel2'][k,:]  ; vz = data['vel3'][k,:]
            e = (vx**2+vy**2+vz**2)/2. - addmass/(sqrt(x3**2+y3**2+z3**2)-rgrav) # net energy
            if ifbernoulli:
                h = data['press'][k,:]/data['rho'][k,:] * gad / (gad-1.)
                e += h
            r0 = data['r0'][k,:]
            for q in arange(nebins):
                w = (e>=ebins[q]) * (e<ebins[q+1]) * (r0 > rthresh)
                if w.sum() > 0:
                    mbins[q] += (dm*w).sum() # total mass in the e bin
                    msbins[q] += (dm*w * r0).sum() # total mass in the e bin
                    # how to estimate the uncertainties?
    
    for q in arange(nebins):
        mtot += mbins[q]
        etot += mbins[q] * (ebins[q]+ebins[q+1])/2.
        fout.write(str(ebins[q])+' '+str(ebins[q+1])+' '+str(mbins[q])+'\n')
    fout.flush()
    fout.close()

    print("Mtot = ", mtot)
    print("Etot = ", etot, " = Mtot * ", etot/mtot)
    
    clf()
    plot((ebins[1:]+ebins[:-1])/2., mbins, 'k.')
    errorbar((ebins[1:]+ebins[:-1])/2., mbins, fmt='k.', xerr = (ebins[1:]-ebins[:-1])/2.)
    plot((ebins[1:]+ebins[:-1])/2., msbins, 'r*')
    errorbar((ebins[1:]+ebins[:-1])/2., msbins, fmt='r*', xerr = (ebins[1:]-ebins[:-1])/2.)
    plot(ebins[1:]*0.-e0, mbins, 'r:')
    xlabel(r'$e$') ; ylabel(r'$dM/dE$')
    yscale('log')
    savefig(ddir+'/edist.png')
    
    if ifakin:
        abins = - addmass / ebins / 2. 
        clf()
        fig = figure()
        plot((abins[1:]+abins[:-1])/2., -mbins * ((ebins[1:]+ebins[:-1])/2.), 'k.')
        errorbar((abins[1:]+abins[:-1])/2., -mbins * ((ebins[1:]+ebins[:-1])/2.), fmt='k.', xerr = (abins[1:]-abins[:-1])/2.)
        plot((abins[1:]+abins[:-1])/2., -msbins * ((ebins[1:]+ebins[:-1])/2.), 'r*')
        errorbar((abins[1:]+abins[:-1])/2., -msbins * ((ebins[1:]+ebins[:-1])/2.), fmt='r*', xerr = (abins[1:]-abins[:-1])/2.)
        plot(ebins[1:]*0.+addmass/e0/2., mbins, 'r:')
        xlabel(r'$a_{\rm eff}$', fontsize=16) ; ylabel(r'$dM/d\ln a$', fontsize=16)
        xlim(abins[abins>0.].min(), abins[abins>0.].max())
        ylim(maximum((-mbins * ((ebins[1:]+ebins[:-1])/2.)).min(), (-mbins * ((ebins[1:]+ebins[:-1])/2.)).max()*1e-6), (-mbins * ((ebins[1:]+ebins[:-1])/2.)).max()*2.)
        tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
        tick_params(labelsize=14, length=1, width=1., which='major', direction = "in")
        yscale('log');  xscale('log')
        fig.set_size_inches(6.,6.)
        savefig(ddir+'/edist_akin.png')      
        # ascii output
        foutname = ddir+'/adist{:05d}'.format(nfile)+'.dat'
        fout = open(foutname, 'w')
        fout.write('# a1  a2  dM/dlnE\n')
        fout.write(str(t)+' 0 0 0\n')
        for k in arange(nebins):
            if isfinite(abins[k+1]) and (abins[k+1]>0.):
                fout.write(str(abins[k])+' '+str(abins[k+1])+' '+str(-mbins[k] * ((ebins[k+1]+ebins[k])/2.))+' '+str(-msbins[k] * ((ebins[k+1]+ebins[k])/2.))+'\n')
                fout.flush()
        fout.close()
    
    return t, mtot, etot

def ljdeng(nfile, minlev = 3, maxlev = 5, ddir = 'SG3', prefix = 'from_array.prim', rthresh = 0.0, nebins = 10, njbins = 11):
    '''
    joint distribution in energy and angular momentum; separately for positive and negative energies
    '''
    
    filename = ddir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'

    data = athena_read.athdf(filename, quantities = ['vel1', 'vel2', 'vel3', 'r0'], raw = True)
    levels = data['Levels']

    t = data['Time']
    
    nlevels = size(levels)
    
    ec0 = addmass / rzero  # star centre potential
    e0 = addmass * rstar / rzero**2
    xi = 1.64 #  correction by Ryu (check!)
    
    eper = addmass / rper
    
    rmin = 10. ; rmax = 1e4
    
    emax = addmass / rmin # 10 is kind of the smallest reasonable radius
    emin = addmass / rmax # 1e4 is about the size of the box
    
    
    ebins =  (emax / emin)**(arange(nebins+1)/double(nebins))  * emin
    
    # print(ebins)
    
    j0 = sqrt(2. * rper * addmass)
    jbins = j0 * (3.0 * arange(njbins+1)/double(njbins)-1.)
    
    mbins_pos = zeros([nebins, njbins]) ; mbins_neg = zeros([nebins, njbins])
    
    for k in arange(nlevels):
        if (levels[k]>=minlev) * (levels[k]<=maxlev):
            x = data['x1v'][k,:] 
            y = data['x2v'][k,:] 
            z = data['x3v'][k,:] 
            z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
            dx = x[1]-x[0]
            dy = y[1]-y[0] # data['x2f'][k,1]-data['x2f'][k,0]
            dz = z[1]-z[0] #data['x3f'][k,1]-data['x3f'][k,0]
            dv = dx * dy * dz
            dm = data['rho'][k,:] * dv
            vx = data['vel1'][k,:] ; vy = data['vel2'][k,:]  ; vz = data['vel3'][k,:]
            # h = data['press'][k,:]/data['rho'][k,:] * gad / (gad-1.)
            e = (vx**2+vy**2+vz**2)/2. - addmass/sqrt(x3**2+y3**2+z3**2) # net energy
            r0 = data['r0'][k,:]
            j = (x3 * vy - y3 * vx) # net angular momentum

            for qe in arange(nebins):
                for qj in arange(njbins):
                    wpos = (e>=ebins[qe]) * (e<ebins[qe+1]) * (j>=jbins[qj]) * (j<jbins[qj+1]) * (r0 > rthresh)
                    wneg = (e>=(-ebins[qe+1])) * (e<(-ebins[qe])) * (j>=jbins[qj]) * (j<jbins[qj+1]) * (r0 > rthresh)
                    if wpos.sum() > 0:
                        mbins_pos[qe, qj] += (dm*wpos).sum() # total mass in the e bin
                    if wneg.sum() > 0:
                        mbins_neg[qe, qj] += (dm*wneg).sum() # total mass in the e bin
    
    ec = (ebins[1:]+ebins[:-1])/2.
    jc = (jbins[1:]+jbins[:-1])/2.
    
    # print((mbins_pos>0).sum(), " positive points for E >0")
    # print((mbins_neg>0).sum(), " positive points for E <0")
    
    mbins_pos = ma.masked_array(mbins_pos, mask = (mbins_pos<=0.))
    mbins_neg = ma.masked_array(mbins_neg, mask = (mbins_neg<=0.))
    
    clf()
    fig, ax = subplots(1, 2)
    pc0 = ax[0].pcolormesh(ec/eper, jc/j0, log10(transpose(mbins_neg)))
    ax[0].plot([ebins[0]/eper, ebins[-1]/eper], [1.,1.], 'w:')
    ax[0].plot([0.,0.], [jbins[0]/j0,jbins[-1]/j0], 'w:')
    ax[0].plot([ebins[0]/eper, ebins[-1]/eper], [0.,0.], 'r--')
    # Keplerian locus:
    rtmp1 = rmin ; rtmp2 = rmax  ;  ntmp = 100
    rtmp = (rtmp2/rtmp1)**(arange(ntmp)/double(ntmp-1))*rtmp1
    eccar = [0.,0.5, 0.8, 0.9, 0.95]
    jtmp = sqrt(addmass * rtmp) # Keplerian momentum as function of radius
    for k in arange(size(eccar)):
        ax[0].plot(addmass/rtmp/2./eper * (1.-eccar[k]), sqrt(addmass * rtmp)/j0, 'k--')
        ax[0].plot(addmass/rtmp/2./eper * (1.-eccar[k]), -sqrt(addmass * rtmp)/j0, 'k--')
        ax[0].text(addmass/rtmp[0]/2./eper * (1.-eccar[k]), sqrt(addmass * rtmp[0])/j0, eccar[k], fontsize=14)
    cb0 = colorbar(pc0, ax = ax[0])
    # cb.set_label(r'$dM/dE dj$')
    ax[0].set_xscale('log')
    ax[0].set_xlim(ebins.max()/eper, ebins.min()/eper)
    ax[0].set_ylim(jbins.min()/j0, jbins.max()/j0)
    pc1 = ax[1].pcolormesh(ec/eper, jc/j0, log10(transpose(mbins_pos)))
    cb1 = colorbar(pc1, ax = ax[1])
    ax[1].plot([ebins[0]/eper, ebins[-1]/eper], [1.,1.], 'w:')
    ax[1].plot([0.,0.], [jbins[0]/j0,jbins[-1]/j0], 'w:')
    ax[1].plot([ebins[0]/eper, ebins[-1]/eper], [0.,0.], 'r--')
    # cb.set_label(r'$dM/dE dj$')
    ax[1].set_xscale('log')
    ax[1].set_xlim(ebins.min()/eper, ebins.max()/eper)
    
    ax[0].set_xlabel(r'$-E/E_0$')  ; ax[1].set_xlabel(r'$E/E_0$')  ; ax[0].set_ylabel(r'$j_z/j_0$')
    fig.set_size_inches(14., 6.)
    savefig(filename+'_lej.png')
    show()
    
    
    

def jdeng(nfile, minlev = 3, maxlev = 5, ddir = 'SG3', prefix = 'from_array.prim', rthresh = 0.0, nebins = 10, njbins = 11):
    '''
    joint distribution in energy and angular momentum
    '''
    
    filename = ddir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'

    data = athena_read.athdf(filename, quantities = ['vel1', 'vel2', 'vel3', 'r0'], raw = True)
    levels = data['Levels']

    t = data['Time']
    
    nlevels = size(levels)
    
    ec0 = addmass / rzero  # star centre potential
    e0 = addmass * rstar / rzero**2
    xi = 1.64 #  correction by Ryu (check!)
    
    eper = addmass / rper
    
    ebins = (2. * arange(nebins+1)/double(nebins)-1.5) * xi * 1.5 * eper
    
    j0 = sqrt(2. * rper * addmass)
    jbins = j0 * (3.0 * arange(njbins+1)/double(njbins)-1.)
    
    mbins = zeros([nebins, njbins])
    
    for k in arange(nlevels):
        if (levels[k]>=minlev) * (levels[k]<=maxlev):
            x = data['x1v'][k,:] 
            y = data['x2v'][k,:] 
            z = data['x3v'][k,:] 
            z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
            dx = x[1]-x[0]
            dy = y[1]-y[0] # data['x2f'][k,1]-data['x2f'][k,0]
            dz = z[1]-z[0] #data['x3f'][k,1]-data['x3f'][k,0]
            dv = dx * dy * dz
            dm = data['rho'][k,:] * dv
            vx = data['vel1'][k,:] ; vy = data['vel2'][k,:]  ; vz = data['vel3'][k,:]
            # h = data['press'][k,:]/data['rho'][k,:] * gad / (gad-1.)
            e = (vx**2+vy**2+vz**2)/2. - addmass/sqrt(x3**2+y3**2+z3**2) # net energy
            r0 = data['r0'][k,:]
            j = (x3 * vy - y3 * vx) # net angular momentum

            for qe in arange(nebins):
                for qj in arange(njbins):
                    w = (e>=ebins[qe]) * (e<ebins[qe+1]) * (j>=jbins[qj]) * (j<jbins[qj+1]) * (r0 > rthresh)
                    if w.sum() > 0:
                        mbins[qe, qj] += (dm*w).sum() # total mass in the e bin
    
    ec = (ebins[1:]+ebins[:-1])/2.
    jc = (jbins[1:]+jbins[:-1])/2.
    
    mbins = ma.masked_array(mbins, mask = (mbins<=0.))
    
    clf()
    fig = figure()
    pc = pcolormesh(ec/eper, jc/j0, log10(transpose(mbins)))
    cb = colorbar()
    cb.set_label(r'$dM/dE dj$')
    plot([ebins[0]/eper, ebins[-1]/eper], [1.,1.], 'w:')
    plot([0.,0.], [jbins[0]/j0,jbins[-1]/j0], 'w:')
    plot([ebins[0]/eper, ebins[-1]/eper], [0.,0.], 'r--')
    # Keplerian locus:
    rtmp1 = 15. ; rtmp2 = 1000.  ;  ntmp = 100
    rtmp = (rtmp2/rtmp1)**(arange(ntmp)/double(ntmp-1))*rtmp1
    eccar = [0.,0.5, 0.8, 1.0]
    jtmp = sqrt(addmass * rtmp) # Keplerian momentum as function of radius
    for k in arange(size(eccar)):
        plot(-addmass/rtmp/2./eper * (1.-eccar[k]), sqrt(addmass * rtmp)/j0, 'k--')
        plot(-addmass/rtmp/2./eper * (1.-eccar[k]), -sqrt(addmass * rtmp)/j0, 'k--')
        text(-addmass/rtmp[0]/2./eper * (1.-eccar[k]), sqrt(addmass * rtmp[0])/j0, eccar[k], fontsize=14)
    # ec2, jc2 = meshgrid(ec, jc)
    #    cs = contour(ec/eper, jc/j0, sqrt(1.+2.*ec2*jc2**2/addmass**2), levels = [0.,0.5,1.0])
    # clabel(cs, [0.,0.5,1.0])
    
    # xscale('log') ; yscale('log')
    xlim(ebins[0]/eper, ebins[-1]/eper)
    ylim(jbins[0]/j0, jbins[-1]/j0)
    xlabel(r'$E/E_0$')  ; ylabel(r'$j_z/j_0$')
    fig.set_size_inches(14., 8.)
    savefig(filename+'_ej.png')
    show()
# stream plots in the Eq. plane    
    
def streamset(narr, ddir = 'tintoD3_omega2', prefix = 'from_array.prim', tcor = 0., eps=0.):
    
    for k in narr:
        filename = ddir+'/'+prefix+'.{:05d}'.format(k)+'.athdf'
        if exists(filename):
            stream_fromraw(k, ddir = ddir, prefix=prefix, xrange = [-450,1550], yrange = [-550, 450], 
                           zslice = 1.0, nx = 256*3, ny = 256, iflog=True,tracerfilter=0.1, tcor=tcor, eps=eps)
    
def stream_fromraw(nfile, maxlev = 10, minlev = 0, ddir = 'tintoD3_omega2', prefix = 'from_array.prim', xrange = [-1000,1000], yrange = [-1000, 1000], zslice = 0.5, nx = 256, ny = 256, vmin = None, vmax = None, blim = None, ifshow = False, iflog = False, tracerfilter = 0., tcor = 0., eps = 1e-4, figscale=1):
    '''
    creates a readable streamplot in a z=const plane by interpolating the original data onto a regular grid    
    '''
    
    filename = ddir+'/'+prefix+'.{:05d}'.format(nfile)+'.athdf'
    
    if tracerfilter > 0.:
        data = athena_read.athdf(filename, quantities = ['Bcc1', 'Bcc2', 'Bcc3', 'r0'], raw = True)
    else:
        data = athena_read.athdf(filename, quantities = ['Bcc1', 'Bcc2', 'Bcc3'], raw = True)
    
    if vmin is None:
        if iflog:
            vmin = sqrt(quantile((data['Bcc1']**2+data['Bcc2']**2+data['Bcc3']**2)[data['Bcc1']**2+data['Bcc2']**2+data['Bcc3']**2 > 1e-20], eps))
        else:
            vmin = quantile(data['Bcc3'], 0.01)
    if vmax is None:
        if iflog:
            vmax = sqrt(quantile(data['Bcc1']**2+data['Bcc2']**2+data['Bcc3']**2, 1.-eps))
        else:
            vmax = quantile(data['Bcc3'], 0.99)
    print("vmin, vmax = ", vmin, vmax)    
    #        vmax = quantile(data['Bcc3'], 0.99)
    
    time = data['Time']
    
    levels = data['Levels']
    nlevels = size(levels)
    
    xreg = arange(nx)/double(nx)*(xrange[1]-xrange[0])+xrange[0]
    yreg = arange(ny)/double(ny)*(yrange[1]-yrange[0])+yrange[0]
    
    yreg2, xreg2 = meshgrid(yreg, xreg)
    
    Bx = zeros([nx, ny]) ; By = zeros([nx, ny]) ; Bz = zeros([nx, ny]); Rr = zeros([nx, ny])
    
    for k in arange(nlevels):
        if (levels[k]>=minlev) * (levels[k]<=maxlev):
            x = data['x1v'][k,:] 
            y = data['x2v'][k,:] 
            z = data['x3v'][k,:] 
            dz = z[1]-z[0] ; dx = x[1] - x[0] ; dy = y[1] - y[0]
            
            if (z.max() >= (zslice-dz)) & (z.min() <= (zslice+dz)) & (x.max() >= xrange[0]) & (x.min() <= xrange[1])  & (y.max() >= yrange[0]) & (y.min() <= yrange[1]):
                w1 = z>zslice
                w2 = z<zslice
                if (w1.sum()>0) and (w2.sum()>0):
                    kzslice1 = (z[z>zslice]-zslice).argmin()
                    kzslice2 = (z[z<zslice]-zslice).argmax()
                else:
                    kzslice1 = abs(z[:-1]-zslice).argmin()
                    kzslice2 = kzslice1+1

                # x2, y2 = meshgrid(x,y)
                # Bcc1:
                q1 = data['Bcc1'][k,kzslice1,:,:]  ; q2 = data['Bcc1'][k,kzslice2,:,:]
                Bcc1 = (zslice-z[kzslice1]) * (q2-q1) / (z[kzslice2]-z[kzslice1])+q1
                # Bcc2:
                q1 = data['Bcc2'][k,kzslice1,:,:]  ; q2 = data['Bcc2'][k,kzslice2,:,:]
                Bcc2 = (zslice-z[kzslice1]) * (q2-q1) / (z[kzslice2]-z[kzslice1])+q1
                # Bcc3:
                q1 = data['Bcc3'][k,kzslice1,:,:]  ; q2 = data['Bcc3'][k,kzslice2,:,:]
                Bcc3 = (zslice-z[kzslice1]) * (q2-q1) / (z[kzslice2]-z[kzslice1])+q1
                
                # tracer filter
                if tracerfilter > 0.0:
                    q1 = data['r0'][k,kzslice1,:,:]  ; q2 = data['r0'][k,kzslice2,:,:]
                    r0 = (zslice-z[kzslice1]) * (q2-q1) / (z[kzslice2]-z[kzslice1])+q1                    
                
                b1spline = RectBivariateSpline(x, y, transpose(Bcc1))
                b2spline = RectBivariateSpline(x, y, transpose(Bcc2))
                b3spline = RectBivariateSpline(x, y, transpose(Bcc3))
                if tracerfilter > 0.:
                    brspline = RectBivariateSpline(x, y, transpose(r0))
                
                w = (xreg2 >= (x.min()-dx)) * (xreg2 <= (x.max()+dx)) * (yreg2 >= (y.min()-dy)) * (yreg2 <= (y.max()+dy))
                                
                if(w.sum() > 0):
                    xsub = xreg2[w] ; ysub = yreg2[w]
                    # print(xsub)
                
                    Bx[w] = b1spline(xreg2[w], yreg2[w], grid = False)
                    By[w] = b2spline(xreg2[w], yreg2[w], grid = False)
                    Bz[w] = b3spline(xreg2[w], yreg2[w], grid = False)
                    
                    if tracerfilter > 0.:
                        Rr[w] = brspline(xreg2[w], yreg2[w], grid = False)
                
    
    bsq = Bx**2 + By**2 + Bz**2
    if blim is None:
        blim = minimum(abs(vmin), abs(vmax)) * 0.05
    
    Bx = ma.masked_array(Bx, mask = (bsq < blim**2) | (Rr < tracerfilter))
    Bz = ma.masked_array(Bz, mask = (Rr < tracerfilter))
    
    clf()
    fig = figure()
    if iflog:
        pc = pcolormesh(xreg2, yreg2, log10(Bx**2+By**2+Bz**2)/2., vmin = log10(vmin), vmax = log10(vmax))
    else:
        pc = pcolormesh(xreg2, yreg2, Bz, vmin = vmin, vmax = vmax)
    cb = colorbar(mappable = pc)
    
    if iflog:
        cb.set_label(r'$\log_{10}B$', fontsize=14.*figscale)
    else:
        cb.set_label(r'$B_z$', fontsize=14.*figscale)
        
    # print(shape(xreg2), shape(yreg2), shape(Bx), shape(By))    
        
    streamplot(xreg, yreg, transpose(Bx), transpose(By), color='w', density=2)

    # plotting initial trajectory:
    nphi = 1000
    phi0 = 0. # arccos(1.-2. * rper/rzero)
    phitmp = (arange(nphi)+0.5)/double(nphi) * 2.*pi
    rtmp = 2. * rper / (1.-cos(phitmp+phi0))
    plot(rtmp * cos(phitmp), rtmp * sin(phitmp), 'k:')
    xlim(xrange[0], xrange[1])   ;   ylim(yrange[0], yrange[1])
    
    tick_params(labelsize=12.*figscale, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=12.*figscale, length=1, width=1., which='major', direction = "in")

    xlabel(r'$X$, $R_\odot$', fontsize = 14.*figscale) ; ylabel(r'$Y$, $R_\odot$', fontsize = 14.*figscale) # ; title(r' t = '+str(time))
    title(r'$t = '+str(round((data['Time']+tcor)*tscale/24.,2))+'$d', fontsize=16.*figscale)    
    fig.set_size_inches(8.*(xrange[1]-xrange[0])/(yrange[1]-yrange[0]) * figscale, 7. * figscale)
    
    savefig(ddir+'/Bstream.{:05d}'.format(nfile)+'.png')
    if not ifshow:
        close()
        
def phistream(nfile, ddir = 'tintoD3_high', prefix = 'from_array.prim', zrange = [-100,100], rrange = [0., 200.], phiar = [0., pi/2., pi, pi * 1.5], nz = 100, nr = 100, figscale = 1, tcor = 0.0):
    
    filename = ddir+'/'+prefix+'.{:05d}'.format(nfile)+'.athdf'
    
    data = athena_read.athdf(filename, quantities = ['Bcc1', 'Bcc2', 'Bcc3'], raw = True)
    
    time = data['Time']
    
    levels = data['Levels']
    nlevels = size(levels)
    
    zreg = arange(nz)/double(nz)*(zrange[1]-zrange[0])+zrange[0]
    rreg = arange(nr)/double(nr)*(rrange[1]-rrange[0])+rrange[0]
    
    zreg2, rreg2 = meshgrid(zreg, rreg)
    
    print("zreg = ", zreg.min(), '..', zreg.max())
    print("rreg = ", rreg.min(), '..', rreg.max())
    
    nphi = size(phiar)
    Phit = zeros(nphi)
    
    phiar = asarray(phiar) % (2.*pi)
    
    for kphi in arange(nphi):        
        Bt = zeros([nr, nz])
        nl = zeros([nr, nz])
        for k in arange(nlevels):
            x = data['x1v'][k,:] 
            y = data['x2v'][k,:] 
            z = data['x3v'][k,:] 
            z3, y3, x3 = meshgrid(z, y, x)
            r3 = sqrt(x3**2+y3**2)
            phi3 = arctan2(y3, x3) % (2.*pi)           
            
            if (phi3.min() <= phiar[kphi]) & (phi3.max() >= phiar[kphi]):
                # w = (z3 > zrange[0]) & (z3 < zrange[1]) & (r3 > rrange[0]) & (r3 < rrange[1])
                #print("phi = ", phi3.min(), '..', phi3.max())
                #print("z = ", z.min(), "..", z.max())
                #print("r = ", r3.min(), "..", r3.max())
                wreg = (zreg2 > z.min()) & (zreg2 < z.max()) & (rreg2 > r3.min()) & (rreg2 < r3.max()) & ((nl < levels[k]) | (Bt == 0))
            
                if wreg.sum() > 0:
                    # print(wreg.sum(), " points")
                    bx = data['Bcc1'][k,:,:,:].flatten()
                    by = data['Bcc2'][k,:,:,:].flatten()
                    Bt[wreg] = griddata((z3.flatten(), y3.flatten(), x3.flatten()), ((by * x3.flatten() -  bx * y3.flatten())/r3.flatten()), (zreg2[wreg], rreg2[wreg] * sin(phiar[kphi]), rreg2[wreg] * cos(phiar[kphi])), method = 'nearest', fill_value=0.)
                    nl[wreg] = levels[k]
            
        clf()
        pc = pcolormesh(rreg2, zreg2, Bt)
        cb = colorbar(pc)
        xlabel(r'$R$, $R_\odot$', fontsize = 12. * figscale) ; ylabel(r'$Z$, $R_\odot$', fontsize = 12. * figscale) # ; title(r' t = '+str(time))
        tick_params(labelsize=10*figscale, length=1, width=1., which='minor', direction = "in")
        tick_params(labelsize=10*figscale, length=1, width=1., which='major', direction = "in")
    
        title(r'$t = '+str(round((data['Time']+tcor)*tscale/24.))+'$d \n '+r'$\varphi = '+str(round(phiar[kphi], 2))+'$', fontsize = 14*figscale)
        show()
        
        
        
def Xstream_fromraw(nfile, maxlev = 10, minlev = 0, ddir = 'tintoD3_high', prefix = 'from_array.prim', zrange = [-100,100], yrange = [-150, 150], xslice = -170., nz = 256, ny = 384, vmin = None, vmax = None, blim = None, ifshow = False, iflog = False, tracerfilter = 0., tcor = 0., eps = 1e-4, figscale = 1.0):
    '''
    creates a readable streamplot in a x=const plane by interpolating the original data onto a regular grid    
    '''
    
    filename = ddir+'/'+prefix+'.{:05d}'.format(nfile)+'.athdf'
    
    if tracerfilter > 0.:
        data = athena_read.athdf(filename, quantities = ['Bcc1', 'Bcc2', 'Bcc3', 'r0'], raw = True)
    else:
        data = athena_read.athdf(filename, quantities = ['Bcc1', 'Bcc2', 'Bcc3'], raw = True)
    
    if vmin is None:
        if iflog:
            vmin = sqrt(quantile((data['Bcc1']**2+data['Bcc2']**2+data['Bcc3']**2)[data['Bcc1']**2+data['Bcc2']**2+data['Bcc3']**2 > 1e-20], eps))
        else:
            vmin = quantile(data['Bcc1'], 0.01)
            vmax = quantile(data['Bcc1'], 0.99)
    if vmax is None:
        if iflog:
            vmax = sqrt(quantile(data['Bcc1']**2+data['Bcc2']**2+data['Bcc3']**2, 1.-eps))
        else:
            vmax = quantile(data['Bcc3'], 0.99)
    print("vmin, vmax = ", vmin, vmax)    
    #        vmax = quantile(data['Bcc3'], 0.99)
    
    time = data['Time']
    
    levels = data['Levels']
    nlevels = size(levels)
    
    zreg = arange(nz)/double(nz)*(zrange[1]-zrange[0])+zrange[0]
    yreg = arange(ny)/double(ny)*(yrange[1]-yrange[0])+yrange[0]
    
    zreg2, yreg2 = meshgrid(zreg, yreg, indexing = 'ij')
    
    Bx = zeros([nz, ny]) ; By = zeros([nz, ny]) ; Bz = zeros([nz, ny]); Rr = zeros([nz, ny])
    
    for k in arange(nlevels):
        if (levels[k]>=minlev) * (levels[k]<=maxlev):
            x = data['x1v'][k,:] 
            y = data['x2v'][k,:] 
            z = data['x3v'][k,:] 
            dz = z[1]-z[0] ; dx = x[1] - x[0] ; dy = y[1] - y[0]
            
            if (x.max() >= (xslice-dx)) & (x.min() <= (xslice+dx)) & (z.max() >= zrange[0]) & (z.min() <= zrange[1])  & (y.max() >= yrange[0]) & (y.min() <= yrange[1]):
                w1 = x>xslice
                w2 = x<xslice
                if (w1.sum()>0) and (w2.sum()>0):
                    kxslice1 = (x[x>xslice]-xslice).argmin()
                    kxslice2 = (x[x<xslice]-xslice).argmax()
                else:
                    kxslice1 = abs(x[:-1]-xslice).argmin()
                    kxslice2 = kxslice1+1

                # x2, y2 = meshgrid(x,y)
                # Bcc1:
                q1 = data['Bcc1'][k,:,:,kxslice1]  ; q2 = data['Bcc1'][k,:,:,kxslice2]
                Bcc1 = (xslice-x[kxslice1]) * (q2-q1) / (x[kxslice2]-x[kxslice1])+q1
                # Bcc2:
                q1 = data['Bcc2'][k,:,:,kxslice1]  ; q2 = data['Bcc2'][k,:,:,kxslice2]
                Bcc2 = (xslice-x[kxslice1]) * (q2-q1) / (x[kxslice2]-x[kxslice1])+q1
                # Bcc3:
                q1 = data['Bcc3'][k,:,:,kxslice1]  ; q2 = data['Bcc3'][k,:,:,kxslice2]
                Bcc3 = (xslice-x[kxslice1]) * (q2-q1) / (x[kxslice2]-x[kxslice1])+q1
                
                # tracer filter
                if tracerfilter > 0.0:
                    q1 = data['r0'][k,:,:,kxslice1]  ; q2 = data['r0'][k,:,:,kxslice2]
                    r0 = (xslice-x[kxslice1]) * (q2-q1) / (x[kxslice2]-x[kxslice1])+q1                    
                
                b1spline = RectBivariateSpline(z, y, (Bcc1))
                b2spline = RectBivariateSpline(z, y, (Bcc2))
                b3spline = RectBivariateSpline(z, y, (Bcc3))
                if tracerfilter > 0.:
                    brspline = RectBivariateSpline(z, y, (r0))
                
                w = (zreg2 >= (z.min()-dz)) * (zreg2 <= (z.max()+dz)) * (yreg2 >= (y.min()-dy)) * (yreg2 <= (y.max()+dy))
                                
                if(w.sum() > 0):
                    zsub = zreg2[w] ; ysub = yreg2[w]
                    # print(xsub)
                
                    Bx[w] = b1spline(zreg2[w], yreg2[w], grid = False)
                    By[w] = b2spline(zreg2[w], yreg2[w], grid = False)
                    Bz[w] = b3spline(zreg2[w], yreg2[w], grid = False)
                    
                    if tracerfilter > 0.:
                        Rr[w] = brspline(zreg2[w], yreg2[w], grid = False)
                
    
    bsq = Bx**2 + By**2 + Bz**2
    if blim is None:
        blim = minimum(abs(vmin), abs(vmax)) * 0.05
    
    By = ma.masked_array(By, mask = (bsq < blim**2) | (Rr < tracerfilter))
    Bz = ma.masked_array(Bz, mask = (Rr < tracerfilter))
    
    clf()
    fig = figure()
    if iflog:
        pc = pcolormesh(yreg2, zreg2, (log10(Bx**2+By**2+Bz**2))/2., vmin = log10(vmin), vmax = log10(vmax))
    else:
        pc = pcolormesh(yreg2, zreg2, (By), vmin = vmin, vmax = vmax)
    cb = colorbar(mappable = pc)
    
    if iflog:
        cb.set_label(r'$\log_{10}B$')
    else:
        cb.set_label(r'$B_x$')
        
    streamplot(yreg, zreg, (By), (Bz), color='w', density=2)

    xlim(yrange[0], yrange[1])   ;   ylim(zrange[0], zrange[1])
    
    xlabel(r'$Y$, $R_\odot$', fontsize = 12. * figscale) ; ylabel(r'$Z$, $R_\odot$', fontsize = 12. * figscale) # ; title(r' t = '+str(time))
    tick_params(labelsize=10*figscale, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=10*figscale, length=1, width=1., which='major', direction = "in")
    
    title(r'$t = '+str(round((data['Time']+tcor)*tscale/24.))+'$d \n $X = '+str(round(xslice))+'R_\odot$', fontsize = 14*figscale)
#    title(r'$t = '+str(round((data['Time']+tcor)*tscale/24.,2))+'$d')    
    fig.set_size_inches(12.*figscale, (zrange[1]-zrange[0])/(yrange[1]-yrange[0]) * 10. * figscale)
    
    savefig(ddir+'/BXstream.{:05d}'.format(nfile)+'.png')
    if not ifshow:
        close()
    
# rawplots:
    
def rawplot_x(nfile, maxlev = 10, minlev = 0, qua = 'rho', ddir = 'tintoD3_high', ifcbar = False, iflog = True, vrange = None, yzrange = [10., 10.], coords=None, prefix='from_array', figscale = 1.0, tcor = 0.0, domainnet = False, addtitle = True):
    '''
    the same as rawplot, by in the yz plot containing the star or a given X=const plane
    '''
    filename = ddir+'/'+prefix+'.prim.'+'{:05d}'.format(nfile)+'.athdf'
    if qua == 'b':
        data = athena_read.athdf(filename, quantities = ['Bcc2', 'Bcc3'], raw = True)
    else:
        if qua == 'beta':
            data = athena_read.athdf(filename, quantities = ['Bcc1', 'Bcc2', 'Bcc3', 'press', 'r0'], raw = True)
        else:
            data = athena_read.athdf(filename, quantities = [qua], raw = True)
    
    levels = data['Levels']
    # first coordinate is everywhere the number of the volume   
    nlevels = size(levels)

    print("maximal level is ", levels.max())

    modifier = '_'+qua
    
    xstar, ystar = star_coords(data['Time'])
    
    if coords is not None:
        xstar = coords[0]
        ystar = coords[1]
    
    dy = yzrange[0] ;  dz = yzrange[1] # ;  dz = 10.
    
    print("XY = ", xstar, ystar)
    
    rlist = [] ; plist = [] ; r0list = []

    if qua == 'b':
        if vrange is None:
            vmin = (abs(data['Bcc3'][data['Bcc3']>0.])).mean() ; vmax = data['Bcc3'].max()
        else:
            vmin = vrange[0]
            vmax = vrange[1]
        print("b range = ",vmin, vmax)
    else:
        if qua == 'beta':
            # press = data['press']
            # b1 = data['Bcc1'] ; b2 = data['Bcc2'] ; b3 = data['Bcc3']
            if vrange == None:
                vmin = 1.0 ; vmax = 1e5
            else:
                vmin = vrange[0] ; vmax = vrange[1]
        else:
            if vrange == None:
                vmin = data[qua].min() ; vmax = data[qua].max()
            else:
                vmin = vrange[0]
                vmax = vrange[1]
            print("range ", vmin, "..", vmax )
     
    clf()
    fig = figure()
    for k in arange(nlevels):
        if (levels[k]>=minlev) * (levels[k]<=maxlev):
            x = data['x1v'][k,:] 
            y = data['x2v'][k,:] 
            z = data['x3v'][k,:] 
            dx = x[1]-x[0]
            # print(x.min(), x.max())
            if (x.max() > (xstar-dx)) and (x.min() < (xstar+dx)) and (y.max() > (ystar-dy)) and (y.min() < (ystar+dy)) and (z.max() > (-dz)) and (z.min() < (dz)):
                kxslice = abs(x-xstar).argmin()
                if qua == 'b':
                    qx = data['Bcc1'][k, :, :, kxslice]
                    qy = data['Bcc2'][k, :, :, kxslice]
                    qz = data['Bcc3'][k, :, :, kxslice]
                    print("bx range = ", qx.min(), qx.max())
                    print("by range = ", qy.min(), qy.max())
                    print("bz range = ", qz.min(), qz.max())
                    pc = pcolormesh(y, z, 0.5*log10(qx**2+qy**2+qz**2), vmin = vmin, vmax = vmax)
                    print(2.**(minlev-double(levels[k])))
                    streamplot(y, z, qy, qz, density = maximum(2.**(minlev-double(levels[k])), 0.1), color='w')
                else:
                    if qua == 'beta':
                        r0 = data['r0'][k, :, :, kxslice]
                        q = (data['press']/(data['Bcc1']**2+data['Bcc2']**2+data['Bcc3']**2))[k, :, :, kxslice] * 2.
                        y2, z2 = meshgrid(y-ystar, z)
                        r = sqrt(y2**2+z2**2)
                        rlist.append(r) ; plist.append(q) ; r0list.append(r0)
                    else:
                        q = data[qua][k, :, :, kxslice]
                    if iflog:
                        # print("pc")
                        pc = pcolormesh(y, z, log10(q), vmin = log10(vmin), vmax = log10(vmax))
                    else:
                        pc = pcolormesh(y, z, q, vmin = vmin, vmax = vmax)
                    if qua == 'beta':
                        qy = data['Bcc2'][k, :, :, kxslice]
                        qz = data['Bcc3'][k, :, :, kxslice]
                        # streamplot(y, z, qy, qz, density = 0.5, color='w')
                        contour(y,z, r0, levels = [0.5], colors='w')
                        w = isfinite(q)
                        if w.sum() > 0:
                            print("level = ", levels[k],': <beta> = ',q[w].min(),'..',q[w].max())
                        wnan = where(isnan(q))
                        if size(wnan) > 1:
                            rr = (x-xstar)**2 + (y-ystar)**2 + (z-zstar)**2
                            print("radii of NaNs = ", sqrt(rr[wnan].min()), '..', sqrt(rr[wnan].max()))
                    else:
                        print("level = ", levels[k],': <beta> = ',q.min(),'..',q.max())
                if domainnet:
                    plot([y.min(), y.max()], [z.min(), z.min()], 'g:')
                    plot([y.min(), y.max()], [z.max(), z.max()], 'g:')
                    plot([y.min(), y.min()], [z.min(), z.max()], 'g:')
                    plot([y.max(), y.max()], [z.min(), z.max()], 'g:')
    if ifcbar:
        cb = colorbar(mappable=pc)
        cb.set_label(r' '+qua)
    plot([ystar-dy/2., ystar+dy/2.], [0., 0.], ':k')
    plot([ystar, ystar], [-dz/2., dz/2.], ':k')

    xlim(ystar-dy, ystar+dy)
    ylim(-dz, dz)
    xlabel(r'$Y$, $R_\odot$', fontsize = 12*figscale)  ;  ylabel(r'$Z$, $R_\odot$', fontsize=12*figscale)

    if addtitle:
        title(r'$t = '+str(round((data['Time']+tcor)*tscale/24.))+'$d \n $X = '+str(round(xstar))+'R_\odot$', fontsize = 14*figscale)
    # show()
    if ifcbar:
        fig.set_size_inches(12. * figscale, 11. * dz/dy *figscale)
    else:
        fig.set_size_inches(11. * figscale, 11. * dz/dy * figscale)

    savefig(ddir+'/arawYZ'+'{:05d}'.format(nfile)+modifier+'.png')
    show()
    # close('all')
    
    if qua == 'beta':
        clf()
        # print(size(rlist))
        # ii = input('list')
        #for k in arange(size(rlist)):
        scatter(rlist, plist, c = r0list)
        colorbar()
        xlabel(r'$R$') ; ylabel(r'$\beta_{\rm m}$')
        yscale('log')
        ylim(1.2,1e8)
        savefig('betam.png')
        
        print("estimating the mean beta values")
        w = (data['r0'] > 0.5)
        beta = (data['press']/(data['Bcc1']**2+data['Bcc2']**2+data['Bcc3']**2))
        betamin = beta[w].min()
    #         betastd = beta[w].std()
        print("minimal beta = ", betamin)
        return betamin

def cumass(nfile, ddir = 'GT'):
    '''
    cumulative mass distribution
    '''
    filename = ddir+'/pois.out1.'+'{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, quantities = ['rho', 'r0'], raw = True)
    
    levels = data['Levels']
    print("reading", filename)
    print("maximal level is ", levels.max())
    nlevels=size(levels)

    tstar = sqrt(rper**3/addmass) * 2.*pi

    tper = t0
    
    print("T = ", data['Time']-tper, '; t_* = ', tstar)
    
    nr = 100
    rmin = 10.
    rmax = 1000.
    
    radmesh = (rmax/rmin)**(arange(nr+1)/double(nr))*rmin
    
    mass = zeros(nr)  ; mass_star = zeros(nr) 
    cmass = zeros(nr)  ; cmass_star = zeros(nr) 
    
    for k in arange(nlevels):
        x = data['x1v'][k,:] 
        y = data['x2v'][k,:] 
        z = data['x3v'][k,:] 
        dx = x[1] - x[0]  ;  dy = y[1] - y[0] ; dz = z[1] - z[0]
        dv = dx * dy * dz
        
        rho = data['rho'][k,:,:,:]
        r0 = data['r0'][k,:,:,:]
        
        z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
        
        r = sqrt(x3**2+y3**2+z3**2)
        # print(str(k)+" domains out of "+str(nlevels)+"\n")
        for q in arange(nr):
            mass[q] += (rho * (r > radmesh[q]) * (r < radmesh[q+1])).sum() * dv
            mass_star[q] += (rho * r0 * (r > radmesh[q]) * (r < radmesh[q+1])).sum() * dv
            cmass[q] += (rho * (r < radmesh[q+1])).sum() * dv
            cmass_star[q] += (rho * r0 * (r < radmesh[q+1])).sum() * dv
         
        rc = (radmesh[1:]+radmesh[:-1])/2. ; rs = (radmesh[1:]-radmesh[:-1])/2.

        
    clf()
    errorbar(rc, mass*1e-3, xerr = rs, fmt='.k')
    errorbar(rc, mass_star*1e-3, xerr = rs, fmt='.r')
    yscale('log')
    xscale('log')
    xlabel(r'$R$, R$_\odot$')    
    ylabel(r'$M$, M$_\odot$')    
    title(r'$t = '+str((round(data['Time']-tper)/tstar))+'t_*$')    
    savefig(filename+'_dmass.png')
    
    clf()
    errorbar(radmesh[1:], cmass/cmass_star[-1], xerr = rs, fmt='.k')
    errorbar(radmesh[1:], cmass_star/cmass_star[-1], xerr = rs, fmt='.r')
    yscale('log')
    xscale('log')
    ylim(1e-9, 3.)
    xlabel(r'$R$, R$_\odot$')    
    ylabel(r'$M$, M$_\odot$')    
    title(r'$t = '+str(round((data['Time']-tper)/tstar,1))+'t_*$')    
    savefig(filename+'_cumass.png')
    
    print('total mass = ', cmass[-1]*1e-3, '(', cmass_star[-1]*1e-3, ')')
        
# MF energy 
def Bene(nfile, ddir, rthresh = 0.0, zslice = None, tcor = 0.0, Bfig = False, prefix = 'from_array.prim'):
    '''
    calculates total mass and magnetic energy within a r0 cut-off
    
    '''
    filename = ddir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, quantities = ['Bcc1', 'Bcc2', 'Bcc3', 'r0', 'rho', 'press'], raw = True)
    
    levels = data['Levels']
    # first coordinate is everywhere the number of the volume   
    nlevels = size(levels)
    
    E1 = 0. ; E2 = 0. ; E3 = 0.; masstot = 0. ; massstar = 0. ; eth = 0.
    
    if zslice is not None:
        phibz = 0.
        # we need a mesh for the slice:
        x = data['x1v']
        y = data['x2v'] 
        nxslice = 1024 ; nyslice = 1024
        dxslice = (x.max() - x.min()) / double(nxslice-1)
        dyslice = (y.max() - y.min()) / double(nyslice-1)
        xslice = (x.max() - x.min()) * arange(nxslice)/double(nxslice-1) + x.min()
        yslice = (y.max() - y.min()) * arange(nyslice)/double(nyslice-1) + y.min()
        xslice2, yslice2 = meshgrid(xslice, yslice)
        Bzslice = zeros([nxslice, nyslice])
    
    for k in arange(nlevels):
        x = data['x1v'][k,:] 
        y = data['x2v'][k,:] 
        z = data['x3v'][k,:] 
        z3, y3, x3 = meshgrid(z, y, x, indexing = 'ij')
        r3 = sqrt(x3**2+y3**2+z3**2)
        dx = x[1] - x[0]  ;  dy = y[1] - y[0] ; dz = z[1] - z[0]
        dv = dx * dy * dz
        
        Br = (data['Bcc1'][k,:,:,:] * x3 + data['Bcc2'][k,:,:,:] * y3) / r3
        Bphi = (-data['Bcc1'][k,:,:,:] * y3 + data['Bcc2'][k,:,:,:] * x3) / r3
        
        b1sq = Br**2
        b2sq = Bphi**2
        b3sq = data['Bcc3'][k,:,:,:]**2
        
        rho = data['rho'][k,:,:,:]
        press = data['press'][k,:,:,:]
        r0 = data['r0'][k,:,:,:]
        
        E1 += (b1sq*r0)[r0 > rthresh].sum()  * dv  
        E2 += (b2sq*r0)[r0 > rthresh].sum()  * dv
        E3 += (b3sq*r0)[r0 > rthresh].sum()  * dv
        
        massstar += (rho*r0)[r0 > rthresh].sum()  * dv
        masstot += rho.sum()  * dv
        eth += (press*r0)[r0 > rthresh].sum() * dv
        
        if zslice is not None:
            if (z.min() <= zslice+dz) & (z.max() >= zslice-dz):
                kzslice = abs(z-zslice).argmin()
                Bz = data['Bcc3'][k,kzslice,:,:]
                wbz = (xslice2 <= (x.max()+dx)) & (xslice2 >= (x.min()-dx)) & (yslice2 <= (y.max()+dy)) & (yslice2 >= (y.min()-dy)) 
                Bzslice[wbz] = griddata((x3[kzslice,:,:].flatten(), y3[kzslice,:,:].flatten()), Bz.flatten(), (xslice2[wbz], yslice2[wbz]), method = 'nearest')
                # phibz += (maximum(Bz*(r0>rthresh), 0.)[kzslice, :, :]).sum() * dx * dy
        
    E1 /= 2. ; E2 /= 2. ; E3 /= 2.    
        
    eth /= 1./(gad-1.)
        
    t = data['Time']    
    
    if zslice is not None:
        if Bfig:
            clf()
            fig = figure()
            pcolormesh(xslice, yslice, Bzslice, vmin = quantile(Bzslice, 0.0), vmax = quantile(Bzslice, 1.0))
            xlabel(r'$X$, $R_\odot$')   ;   ylabel(r'$Y$, $R_\odot$')
            title(r'$t = '+str(round((data['Time']+tcor)*tscale/24.,2))+'$d')
            fig.set_size_inches(8. * (xslice.max()-xslice.min())/(yslice.max()-yslice.min()), 8.)
            savefig('Bzmap.png')
            show()
        
        phibz = maximum(Bzslice,0.).sum() * dxslice * dyslice 
        
    # print(E2-E3, "DE")
    # ii  = input("E")
        
        return t+tcor, massstar, masstot, E1, E2, E3, phibz, eth    
    else:
        return t+tcor, massstar, masstot, E1, E2, E3

def mbeneplot(ddirs = ['D3', 'tintoD3d', 'tintoD3_omega', 'tintoD3_high600', 'tintoD3_high600_zoomin'], massboost = None):
    
    clf()
    fig, ax = subplots()
    
    # for non-linear t scale
    tflyby = tscale/24. * sqrt(rper**3/addmass) * 2.*pi
    func1 = lambda x: tflyby * (exp(x/tflyby) - 1.)
    func2 = lambda x: tflyby * log(1. + x/tflyby)    
    
    ctr = 0
    ndir = size(ddirs)
    msscale = 5
    
    for ddir in ddirs:
        l = loadtxt(ddir+'/mbene.dat')
        t = l[:,0]  # time in days
        
        nonlinear_time = func2(t-t0 * tscale/24.)
        
        er = l[:,1] ; ephi = l[:,2]  ; ez = l[:,3] ; eth = l[:,4]
        if massboost is not None:
            er /= (massboost[ctr]) ; ephi /= (massboost[ctr]) ; ez /= (massboost[ctr])
            eth /= (massboost[ctr])
        plot(nonlinear_time, (er+ephi+ez)/eth, '.k', label = 'B^2/2U', ms = (ndir - ctr)*msscale)
        plot(nonlinear_time, er/eth, 'xr', label = r'$B_r^2/2U$', ms = (ndir - ctr)*msscale)
        plot(nonlinear_time, ephi/eth, 'vg', label = r'$B_\varphi^2/2U$', ms = (ndir - ctr)*msscale)
        plot(nonlinear_time, ez/eth, '+b', label = r'$B_z^2/2U$', ms = (ndir - ctr)*msscale)
   
        # exponential growth stage:
        tfilter = (t > 60.) * (t < 150.)    
        if tfilter.sum() > 3:
            pfit, pcov = polyfit(t[tfilter], log(ez/eth)[tfilter], 1, cov = True)
            print(pfit, pcov)
            print(pfit[0], '+/-', sqrt(pcov[0,0]))
            print(pfit[1], '+/-', sqrt(pcov[1,1]))
            print("exponential growth time scale = ", pfit[0]**(-1.), "+/-", sqrt(pcov[0,0])/pfit[0]**2)
            plot(nonlinear_time[tfilter], exp(pfit[0]*t[tfilter]+pfit[1]), 'c-')        
        ctr+=1 
        
    ax.get_xaxis().set_ticks([])
    xax1 = ax.secondary_xaxis('bottom', functions = (func1, func2), transform=ax.transData)
    majticks = [-1.5, -1.0, 0., 1.0, 5., 10., 20., 50., 100., 200., 500.]
    nmajticks = size(majticks)
    print((arange(nmajticks*5)-1)/5.)
    tickfun = interp1d(arange(nmajticks), majticks, kind='linear', bounds_error=False, fill_value='extrapolate')
    xax1.set_ticks(tickfun((arange(nmajticks*5)-1)/5.), minor = True)
    xax1.set_ticks(majticks)
    ax.tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    ax.tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    xax1.tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    xax1.tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    # legend()
    yscale('log')
    # xlabel(r'$t$, d')  
    xax1.set_xlabel(r'$t$, d', fontsize=16)
    ax.set_ylabel(r'$E_{\rm M} / U$', fontsize=16)
    fig.set_size_inches(15.,6.)
    savefig(ddir+'/embene.png')
    savefig(ddir+'/embene.pdf')
    savefig('embene.pdf')
        
    
def mBene(narr, ddir = 'GT', tcor = 0.0, prefix = 'from_array.prim', rthresh = 0.5):
    
    nnarr = size(narr)
    
    tlist = [] ;  belist = [] ;  belist1 = [] ;  belist2 = [] ;  belist3 = [] ; masstot = [] ; massstar = []
    phibz = [] ;  ethlist = []
    
    fout = open(ddir+'/mbene.dat', 'w')
    fout.write('# t[d]  Er  Ephi  Ez U \n')
    fout_m = open(ddir+'/mms.dat', 'w')
    
    for k in arange(nnarr):
        filename = ddir+'/'+prefix+'.'+'{:05d}'.format(narr[k])+'.athdf'
        if exists(filename):
            t, m1, m2, e1, e2, e3, phiz, eth = Bene(narr[k], ddir, rthresh = rthresh, zslice = 0.1, tcor = tcor, 
                                                    Bfig = False, prefix=prefix)
            tlist.append(t * tscale/24.)
            phibz.append(phiz)
            belist.append(e1+e2+e3)
            belist1.append(e1) ;  belist2.append(e2) ;  belist3.append(e3)  
            ethlist.append(eth)
            masstot.append(m2)    ;   massstar.append(m1)
            fout.write(str(t * tscale/24.)+' '+str(e1)+' '+str(e2)+' '+str(e3)+' '+str(eth)+'\n')
            print(str(t * tscale/24.)+' '+str(e1)+' '+str(e2)+' '+str(e3)+'\n')
            fout_m.write(str(t * tscale/24.)+' '+str(m2)+' '+str(m1)+'\n')
            print(str(t * tscale/24.)+' '+str(m2)+' '+str(m1)+'\n')
            print("phiz = ", phiz)
        else:
            print('no file '+filename)
    fout.flush()
    fout.close()
    fout_m.flush()
    fout_m.close()
    
    masstot = asarray(masstot)   ;   massstar = asarray(massstar)
    
    tlist = asarray(tlist) ; ethlist = asarray(ethlist) 
    belist1 = asarray(belist1) ; belist2 = asarray(belist2) ; belist3 = asarray(belist3) 
    
    # exponential growth stage:
    tfilter = (tlist > 70.) * (tlist < 150.)    
    if tfilter.sum() > 3:
        pfit, pcov = polyfit(tlist[tfilter], log(belist3)[tfilter], 1, cov = True)
        print(pfit, pcov)
        print(pfit[0], '+/-', sqrt(pcov[0,0]))
        print(pfit[1], '+/-', sqrt(pcov[1,1]))
    
    clf()
    fig = figure()
    plot(tlist, belist, '.k', label = 'total')
    plot(tlist, belist1, 'xr', label = r'$B_r^2$')
    plot(tlist, belist2, 'vg', label = r'$B_\varphi^2$')
    plot(tlist, belist3, '+b', label = r'$B_z^2$')
    plot(tlist, ethlist, 'c', label='r$U$')
    if tfilter.sum() > 3:
        plot(tlist[tfilter], exp(pfit[0]*tlist[tfilter]+pfit[1]), 'c-')
    legend()
    yscale('log')
    xlabel(r'$t$, d')  ; ylabel(r'$B^2/2$')
    fig.set_size_inches(12.,8.)
    savefig(ddir+'/mbene.png')
    savefig('mbene.pdf')
    show()
    
    clf()
    fig = figure()
    plot(tlist, belist/ethlist, '.k', label = 'total')
    plot(tlist, belist1/ethlist, 'xr', label = r'$B_r^2$')
    plot(tlist, belist2/ethlist, 'vg', label = r'$B_\varphi^2$')
    plot(tlist, belist3/ethlist, '+b', label = r'$B_z^2$')
    legend()
    yscale('log')
    xlabel(r'$t$, d')  ; ylabel(r'$B^2/2 E_{\rm th}$')
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    fig.set_size_inches(15.,8.)
    savefig(ddir+'/embene.png')
    savefig(ddir+'/embene.pdf')
    show()
    
    # fields in the disc
    tfilter = (tlist > 400.) * (tlist < 500.)    
    if tfilter.sum() > 3:
        print("time range = ", tlist[tfilter].min(), " - ", tlist[tfilter].max(), "d")
        print(tfilter.sum(), " frames")
        print("mean radial field energy ", (belist1/eth)[tfilter].mean(), "+/-",  (belist1/eth)[tfilter].std())
        print("mean toroidal field energy ", (belist2/eth)[tfilter].mean(), "+/-",  (belist2/eth)[tfilter].std())
        print("mean vertical field energy ", (belist3/eth)[tfilter].mean(), "+/-",  (belist3/eth)[tfilter].std())
    
    clf()
    fig = figure()
    plot(tlist, masstot, '.k')
    plot(tlist, massstar, '*r')
    plot(tlist, masstot-massstar, 'dg')
    yscale('log')
    xlabel(r'$t$, d')  ; ylabel(r'$M$')
    fig.set_size_inches(12.,6.)
    savefig(ddir+'/mms.png')
    show()
    
    clf()
    fig = figure()
    plot(tlist, phibz, '.k')
    yscale('log')
    xlabel(r'$t$, d')  ; ylabel(r'$\Phi_z$')
    fig.set_size_inches(12.,6.)
    savefig(ddir+'/phibz.png')
    show()
    
    
def nvvarplot(ddirs, tper = t0):
    
    formatsequence = ['ok', 'xr', 'dg']
    
    ndirs = size(ddirs)
    
    clf()
    fig = figure()
    
    for k in arange(ndirs):
        filename = ddirs[k]+'/nvvar.dat'
        print(filename)
        lines = loadtxt(filename)
        t = lines[:,0] ; r = lines[:,1]  ; o = lines[:,2]
        if k == 0:
            # ylim(sqrt(addmass/r**3).min() / tscale, sqrt(addmass/r**3).max() / tscale)
            omin = sqrt(o[1:]).min() ; omax = sqrt(o[1:]).max()
            plot(t[1:] * tscale, sqrt(o[1:]) / tscale, formatsequence[k])
            ttar = t
            rtar = r
        else:
            omin = min(sqrt(o[1:]).min(),omin) ; omax = max(sqrt(o[1:]).max(), omax)
            plot((t[1:]-t0+tper) * tscale, sqrt(o[1:]) / tscale, formatsequence[k]) # shifting the global runs in time to match the pericentre passage point
            ttar = concatenate([ttar,t])
            rtar = concatenate([rtar,r])
    
    rtar = rtar[ttar.argsort()]
    ttar = ttar[ttar.argsort()]
    #ttar = unique(ttar)
    #rtar = unique(rtar)
    # print(ttar)
    ntmp = 1000
    ttmp = (ttar.max()/ttar[1].min())**(arange(ntmp)/double(ntmp-1))*ttar[1].min()
    rtmp = copy(ttmp)
    for k in arange(size(ttmp)):
        xs, ys = star_coords(ttmp[k])
        rtmp[k] = sqrt(xs**2+ys**2)
    # rfun = interp1d(ttar,rtar, bounds_error=False, fill_value='extrapolate')
    # print(rfun(ttar))
    
    
    plot(ttmp * tscale, sqrt(addmass/rtmp**3) / tscale, 'b-')    

    xlabel(r'$t$, h') ; ylabel(r'$\omega_{\rm RMS},$ h$^{-1}$')
    plot([tper * tscale,tper * tscale], [omin / tscale, omax / tscale], 'k:')

    # xlim(1.,300.)
    # ylim(1e-5,1.)
    yscale('log')  ; xscale('log')
    fig.set_size_inches(10.,4.)
    savefig('Odg.png')
    savefig('Odg.pdf')
        
def nvort(narr, ddir = 'GT', recalc = True, prefix = 'from_array.prim'):
    
    if recalc:
        nnarr = size(narr)   
        tarr = zeros(nnarr)
        rarr = zeros(nnarr)
        oarr = zeros(nnarr)
    
        fout = open(ddir+'/nvvar.dat', 'w+')
    
        for k in arange(nnarr):
            filename = ddir+'/'+prefix+'.'+'{:05d}'.format(narr[k])+'.athdf'
            if exists(filename):
                t, r, osq = vorticity(narr[k], ddir = ddir, rthresh = 0.5)
                tarr[k] = t ; rarr[k] = r
                oarr[k] = osq
                fout.write(str(t)+' '+str(r)+' '+str(osq)+'\n')  
            else:
                tarr[k] = sqrt(-1) ; rarr[k] = sqrt(-1)
                oarr[k] = sqrt(-1)
        fout.flush()
        fout.close()
    else:
        lines = loadtxt(ddir+'/nvvar.dat')
        tarr = lines[:,0] ; rarr = lines[:,1]  ; oarr = lines[:,2]
        
    clf()
    plot(tarr, sqrt(oarr), '.k', label=r'$\Delta v $')
    plot(tarr, sqrt(addmass/rarr**3), 'b--', label=r'$\langle v \rangle$')
    xlabel(r'$t$') ; ylabel(r'$\sqrt{\langle\left(\nabla \times v\right)^2 \rangle}$')
    yscale('log') ; xscale('log')
    savefig(ddir+'/dv.png')
    

def vorticity(nfile, ddir = 'tintoD3_high600', prefix = 'from_array.prim', rthresh = 0.5, rhothresh = 1e-6, ifplot = False, zslice = 0.0, figscale = 2, xrange = None, yrange = None):
    '''
    estimates the mean vorticity of the flow
    '''
    filename = ddir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, quantities = ['vel1', 'vel2', 'vel3', 'r0'], raw = True) 
    levels = data['Levels']
    print("reading", filename)
    print("maximal level is ", levels.max())
    nlevels=size(levels)
    print(nlevels, " blocks in total")
    
    cmap = 'viridis'
  
    mo1 = 0.  ;  mo2 = 0. ; mo3 = 0.
    # dv1 = 0.  ;  dv2 = 0. ; dv3 = 0.
    norm = 0.
    osq = 0.
    
    time = data['Time']   
    xstar, ystar = star_coords(time) 
    rstar = sqrt(xstar**2+ystar**2)
    
    vstar = sqrt(2. * addmass / rstar)
    ddx, ddy = tangent(xstar, ystar)
    vxstar = vstar * ddx ; vystar = vstar * ddy
    
    if ifplot:
        clf()
        fig = figure()
        
        if xrange is None:
            xmin = data['x1v'].min() ; xmax = data['x1v'].max()
        else:
            xmin = xrange[0]   ;   xmax = xrange[1]
            
        if yrange is None:
            ymin = data['x2v'].min() ; ymax = data['x2v'].max()        
        else:
            ymin = yrange[0]   ;   ymax = yrange[1]
    
    for k in arange(nlevels):
        x = data['x1v'][k,:] 
        y = data['x2v'][k,:] 
        z = data['x3v'][k,:] 
        # xf = data['x1f'][k,:] 
        # yf = data['x2f'][k,:] 
        # zf = data['x3f'][k,:] 
        dx = x[1]-x[0]
        dy = y[1]-y[0] # data['x2f'][k,1]-data['x2f'][k,0]
        dz = z[1]-z[0] #data['x3f'][k,1]-data['x3f'][k,0]
        dv = dx * dy * dz
    
        r0 = data['r0'][k,:,:,:]
        w = (r0 > rthresh)
        if w.sum():
            rho = data['rho'][k,:,:,:]
            vel1 = data['vel1'][k,:,:,:]
            vel2 = data['vel2'][k,:,:,:]
            vel3 = data['vel3'][k,:,:,:]
            
            # mv1 += (rho * r0 * vel1)[w].sum() * dv
            # mv2 += (rho * r0 * vel2)[w].sum() * dv
            # mv3 += (rho * r0 * vel3)[w].sum() * dv
            # dv1 += (rho * r0 * vel1**2)[w].sum() * dv
            # dv2 += (rho * r0 * vel2**2)[w].sum() * dv
            # dv3 += (rho * r0 * vel3**2)[w].sum() * dv
            norm += (rho * r0)[w].sum() * dv
            
            # z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
            
            # omega1 = copy(r0)*0. ; omega2 = copy(r0)*0. ; omega3 = copy(r0)*0.
            
            # xstar, ystar 
            
            # curl v:
            omega1, omega2, omega3 = curl(vel1, vel2, vel3, [dx,dy,dz])
            
            mo1 += (rho * r0 * omega1)[w].sum() * dv
            mo2 += (rho * r0 * omega2)[w].sum() * dv
            mo3 += (rho * r0 * omega3)[w].sum() * dv
            # print(shape(omega1))
            # print(shape(omega2))
            # print(shape(omega3))
            
            osq += (rho * r0 * (omega1**2+omega2**2+omega3**2))[w].sum() * dv
            
            if ifplot:
                if (z.max() >= (zslice-dz))*(z.min() <= (zslice+dz)):
                    w1 = z>zslice
                    w2 = z<zslice
                    if (w1.sum()>0) and (w2.sum()>0):
                        kzslice2 = (z[w1]-zslice).argmin()
                        kzslice1 = (z[w2]-zslice).argmax()
                        kzslice2 = maximum(kzslice2, kzslice1+1)
                    else:
                        if w1.sum()>0:
                            kzslice1 = (z[w1]-zslice).argmin()
                            kzslice2 = kzslice1 + 1
                        else:
                            kzslice2 = (z[w2]-zslice).argmax()
                            kzslice1 = kzslice2 - 1
                    
                    # print("omega1 = ", shape(omega1))
                    # print("x = ", shape(x))
                    q = sqrt(omega1**2 + omega2**2 + omega3**2)
                    q = ma.masked_array(q, mask = (r0<rthresh) | (rho < rhothresh))
                    q = (q[kzslice2,:,:]-q[kzslice1, :, :]) * (zslice-z[kzslice1]) / (z[kzslice2]-z[kzslice1]) + q[kzslice1, :, :]
                    # q = squeeze(q[kzslice1, :, :])
                    y2, x2 = meshgrid(y, x, indexing = 'ij')
                    r2 = sqrt(x2**2+y2**2+zslice**2)
                    qK = sqrt(addmass / r2**3)
                    pc = pcolormesh(x, y, log10(q/qK), vmin=-3, vmax=2, cmap = cmap)
            # alias = 5
            
            # scatter(z3[::alias,::alias,::alias], vel3[::alias,::alias,::alias], c = r0[::alias,::alias,::alias], s = ',')
            
    # xlabel(r'$z$') ; ylabel(r'$v_z$')
    # savefig('zvar.png')
    if ifplot:
        xlim(xmin, xmax)   ;   ylim(ymin, ymax)
        cb = colorbar(pc)
        cb.set_label(r'$\omega / \Omega_{\rm K}$')
        xlabel(r'$X$, $R_\odot$')  ; ylabel(r'$Y$, $R_\odot$')
        fig.set_size_inches(2.*5.* figscale,2.*4.5 * (ymax-ymin)/(xmax-xmin) * figscale)
        show()
    
    mo1 /= norm  ;    mo2 /= norm ;     mo3 /= norm
    # dv1 = dv1/norm - mv1**2  ;    dv2 = dv2/norm - mv2**2 ;     dv3 = dv3/norm - mv3**2
    osq = osq/norm - (mo1**2+mo2**2+mo3**3)
    
    return time, rstar, osq
    
    
def slicetest(nfile, qua='Bcc1', dir = 'T3M'):
    filename = dir+'/pois.out1.'+'{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, quantities = [qua], raw = True)
    
    levels = data['Levels']
    nlevels=size(levels)

    kzslice = 0 ; kyslice = 0
    
    colorsequence = ['k', 'r', 'b', 'g', 'm']
    
    clf()
    
    for k in arange(nlevels):
        x = data['x1v'][k,:] 
        z = data['x3v'][k,:] 
        y = data['x2v'][k,:] 
        
        if (y.max() < 20.) and (y.min() > -20.) and (z.max() < 20.) and (z.min() > -20.):
            q = data[qua][k,kzslice, kyslice, :]
        # print("x shape = ", shape(x))
        # print("q shape = ", shape(q))
            # scatter(x.flatten(), q.flatten(), s = 0.5, c=colorsequence[k % 5])
            plot(x, q, c=colorsequence[k % 5])
    xlabel(r'X')
    ylabel(r' '+qua)
    xlim(580., 620.)
    savefig('slicetest.png')
    
# spatial spread routines:    
    
def spreadshow(dirs, tco = 20.):
    '''
    reads some eigenvalue arrays, plots them, compares to power laws
    '''
    
    ndirs = size(dirs)
        
    for k in arange(ndirs):
        lines = loadtxt(dirs[k]+'/nspreads_eig.dat')
        if k == 0:
            time = lines[:,0] ; rad = lines[:,1]
            eig1 = lines[:,2] ; eig2 = lines[:,3] ; eig3 = lines[:,4] 
        else:
            time = concatenate([time, lines[:,0]])
            rad = concatenate([rad, lines[:,1]])
            eig1 = concatenate([eig1, lines[:,2]]) 
            eig2 = concatenate([eig2, lines[:,3]]) 
            eig3 = concatenate([eig3, lines[:,4]])
            
    trescaled = (time-t0)*tscale
    wfit = trescaled > 10.
    pfit, cov = polyfit(log(rad[wfit]), 0.5*log(eig1*eig2*eig3)[wfit], 1, cov=True) 
        
    print("slope ", pfit[0], "+/-", cov[0,0])
        
    clf()
    fig = figure()
    plot(rad, sqrt(eig1), 'k-')
    plot(rad, sqrt(eig2), 'r--')
    plot(rad, sqrt(eig3), 'g:')
    xscale('log')  ; yscale('log')
    plot(rad[wfit], (rad[wfit])**(1.), 'b-.')
    plot(rad[wfit], (rad[wfit])**(.5), 'b-.')
    xlabel(r'$R$') ; ylabel(r'sizes')
    fig.set_size_inches(12.,6.)
    savefig('Rspreadshow.png')
    
    clf()
    plot(rad, sqrt(eig1*eig2*eig3), 'k.')
    plot(rad[wfit], exp(pfit[0]*log(rad[wfit])+pfit[1]), 'r-')
    xscale('log')  ; yscale('log')
    xlabel(r'$R$') ; ylabel(r'estimated volume')
    savefig('Rspreadshow_v.png')
    
    tper = t0
    print("pericenter passage at ", tper)
    
    clf()
    fig = figure()
    plot((time-tper)*tscale, sqrt(eig1), 'k:')
    plot((time-tper)*tscale, sqrt(eig2), 'r--')
    plot((time-tper)*tscale, sqrt(eig3), 'g-.')
    # plot([0.,0.], [0.,sqrt(eig3.max())], 'k-')
    # xscale('log')  ; yscale('log')
    xlim(-5.531845761552401, 18.771020992600413) ; ylim( -0.9939800183821086, 60.69559183282121)
    xlabel(r'$t$, h') ; ylabel(r'sizes, R$_\odot$')
    fig.set_size_inches(12.,3.)
    savefig('Tspreadshow.png')

       
def nspreads(n1, n2, ddir = 'Tsq2D_light'):
    
    xsizes = []
    ysizes = []
    zsizes = []
    t = []
    
    vals1 = [] ; vals2 = []  ; vals3 = []
    
    fout = open(ddir+'/nspreads.dat', 'w')
    fout.write('#  time  Xsize  Ysize  Zsize\n')
    foutv = open(ddir+'/nspreads_eig.dat', 'w')
    foutv.write('#  time R val1 val2 val3 \n')
    
    for k in arange(n2-n1)+n1:
        time, dx, dy, dz, eigval, eigvec = spreads(k, minlev = 0, ddir = ddir, qt=0.0, qcutoff=0.5, disp=True)
        xstar, ystar = star_coords(time)
        rad = sqrt(xstar**2 + ystar**2)
        # print(k, ": xsize = ", xrange[1]-xrange[0])
        xsizes.append(sqrt(dx))   # xrange[1]-xrange[0])
        ysizes.append(sqrt(dy))   # yrange[1]-yrange[0])
        zsizes.append(sqrt(dz))   # zrange[1]-zrange[0])
        t.append(time)
        fout.write(str(time)+' '+str(dx)+' '+str(dy)+' '+str(dz)+'\n')
        # order of eigenvectors:
        i3 = abs(eigvec[:][2]).argmax()
        dx, dy = tangent(xstar, ystar)
        tangebility = abs(eigvec[:][0] * dx + eigvec[:][1]*dy)
        i1 = tangebility.argmax()
        i2 = third(i1, i3)
        print("k = ", k)
        print("i1 = ", i1, "; i2 = ", i2, "; i3 = ", i3)

        '''
        if k<=n1:
            i1 = 0 ; i2 = 1 ; i3 = 2
        else:
            eigvec0 = asarray([abs((eigvec[0] * eigvec_prev[0]).sum()), abs((eigvec[0] * eigvec_prev[1]).sum()),abs((eigvec[0] * eigvec_prev[2]).sum())])
            i1 = (eigvec0).argmax()
            eigvec1 = asarray([abs((eigvec[1] * eigvec_prev[0]).sum()), abs((eigvec[1] * eigvec_prev[1]).sum()),abs((eigvec[1] * eigvec_prev[2]).sum())])
            i2 = (eigvec1).argmax()
            eigvec2 = asarray([abs((eigvec[2] * eigvec_prev[0]).sum()), abs((eigvec[2] * eigvec_prev[1]).sum()),abs((eigvec[2] * eigvec_prev[2]).sum())])
            i3 = (eigvec2).argmax()
        '''
        vals1.append(sqrt(eigval[i1])) ; vals2.append(sqrt(eigval[i2])) ; vals3.append(sqrt(eigval[i3]))
        foutv.write(str(time)+' '+str(rad)+' '+str(eigval[i1])+' '+str(eigval[i2])+' '+str(eigval[i3])+'\n')
        eigvec_prev = eigvec
    
    fout.flush()
    fout.close()
    foutv.flush()
    foutv.close()
    
    clf()
    plot(t, xsizes, ':r', label='X')
    plot(t, ysizes, ':g', label='Y')
    plot(t, zsizes, ':b', label='Z')
    plot(t, vals1, '-r', label='Eig1')
    plot(t, vals2, '-g', label='Eig2')
    plot(t, vals3, '-b', label='Eig3')
    
    legend()
    xlabel(r'$t$')
    ylabel(r'linear size')
    savefig('nspreads.png')
    
def spreads(nfile, minlev = 0, ddir = 'Tsq2D_light', angles = False, qt = 0., qcutoff = 0.5, disp = True, dispshow = True, rspan=50.):
    '''
    outputs the spatial sizes (X, Y, Z) of the region with tracer > 1/2
    qt is quantile for the distribution, 0 corresponds to min/max values
    quantile does not work correctly, only qt=0!
    disp makes the code calculate dispersions instead
    '''
    filename = ddir+'/pois.out1.'+'{:05d}'.format(nfile)+'.athdf'
    qua = 'r0'
    data = athena_read.athdf(filename, quantities = [qua], raw = True)

    time = data['Time']
    print("T = ", time-t0)
    
    levels = data['Levels']
    nlevels = size(levels)
    
    normq = 0.
    meanx = 0. ; meany = 0. ; meanz = 0.
    dispx = 0. ; dispy = 0. ; dispz = 0.
    covxy = 0. ; covyz = 0. ; covzx = 0.

    xstar, ystar = star_coords(data['Time'])
    
    ctr = 0
    
    if dispshow:
        dxstar, dystar = tangent(xstar, ystar)
        clf()
        fig, (ax_xy, ax_xz) = subplots(2, 1)
        # ax_xy.set_title('XY')
        # ax_yz.set_title('YZ')
        # ax_xz.set_title('ZX')
        ax_xy.set_xlabel('X') ;   ax_xy.set_ylabel('Y')
        # ax_yz.set_xlabel('Y') ;   ax_yz.set_ylabel('Z')
        ax_xz.set_xlabel('Z') ;   ax_xz.set_ylabel('X')

    for k in arange(nlevels):
        if (levels[k]>=minlev):
            x = data['x1v'][k,:]
            y = data['x2v'][k,:] 
            z = data['x3v'][k,:] 
            dx = x[1]-x[0] ; dy = y[1]-y[0] ; dz = z[1]-z[0]
            q = data[qua][k,:]
            z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
    #            dx, dy = tangent(x3,y3)
    #            xpar = x3 * dx + y3 * dy
    #            ypar = x3 * dy - y3 * dx
            w = (q>qcutoff)
            if angles:
                r = sqrt(x3**2+y3**2+z3**2)
                x3 /= r
                y3 /= r
                z3 /= r
            if w.sum()>0:
                
                if (z.min()<=rspan) and (z.max() >= (-rspan)) and (x.min() <= (xstar+rspan)) and (x.max() >=(xstar-rspan)) and (y.min() <= (ystar+rspan)) and (y.max() >= (ystar-rspan)):
                    kzslice = int(rint(-z.min()/dz))
                    if (kzslice>=0) and (kzslice < size(z)): 
                        pxy = ax_xy.pcolormesh(x3[kzslice,:,:], y3[kzslice,:,:], q[kzslice,:,:], vmin=0., vmax=1.)
                    # kxslice = int(rint((xstar-x.min())/dx))
                    # if (kxslice>=0) and (kxslice < size(x)): 
                    #     pyz = ax_yz.pcolormesh(y3[:,:,kxslice], z3[:,:,kxslice], q[:,:,kxslice], vmin=0., vmax=1.)
                    kyslice = int(rint((ystar-y.min())/dy))
                    if (kyslice>=0) and (kyslice < size(y)): 
                        pzx = ax_xz.pcolormesh(x3[:,kyslice,:], z3[:,kyslice,:], q[:,kyslice,:], vmin=0., vmax=1.)
                if (ctr==0):
                    xmin = quantile(x3[w], qt)
                    ymin = quantile(y3[w], qt)
                    zmin = quantile(z3[w], qt)
                    xmax = quantile(x3[w], 1.-qt)
                    ymax = quantile(y3[w], 1.-qt)
                    zmax = quantile(z3[w], 1.-qt)
                    meanx = (q*x3)[w].sum()
                    meany = (q*y3)[w].sum()
                    meanz = (q*z3)[w].sum()
                    dispx = ((q*x3**2)[w]).sum()
                    dispy = ((q*y3**2)[w]).sum()
                    dispz = ((q*z3**2)[w]).sum()
                    covxy = ((q*x3*y3)[w]).sum()
                    covyz = ((q*y3*z3)[w]).sum()
                    covzx = ((q*z3*x3)[w]).sum()
                    normq = q[w].sum()
                else:
                    xmin = minimum(quantile(x3[w], qt), xmin)
                    ymin = minimum(quantile(y3[w], qt), ymin)
                    zmin = minimum(quantile(z3[w], qt), zmin)
                    xmax = maximum(quantile(x3[w], 1.-qt), xmax)
                    ymax = maximum(quantile(y3[w], 1.-qt), ymax)
                    zmax = maximum(quantile(z3[w], 1.-qt), zmax)
                    meanx += (q*x3)[w].sum()
                    meany += (q*y3)[w].sum()
                    meanz += (q*z3)[w].sum()
                    dispx += ((q*x3**2)[w]).sum()
                    dispy += ((q*y3**2)[w]).sum()
                    dispz += ((q*z3**2)[w]).sum()
                    covxy += ((q*x3*y3)[w]).sum()
                    covyz += ((q*y3*z3)[w]).sum()
                    covzx += ((q*z3*x3)[w]).sum()
                    normq += q[w].sum()
                ctr+=1
     
    meanx /= normq ; meany /= normq ; meanz /= normq 
    dispx = (dispx / normq - meanx**2)
    dispy = (dispy / normq - meany**2)
    dispz = (dispz / normq - meanz**2)
    covxy = covxy/normq - meanx * meany ; covyz = covyz / normq - meany * meanz ; covzx = covzx / normq -  meanz * meanx

    acov = diag((dispx, dispy, dispz))
    acov[0,1] = covxy ; acov[1,0] = covxy
    acov[2,1] = covyz ; acov[1,2] = covyz
    acov[0,2] = covzx ; acov[2,0] = covzx

    eigval, eigvec = linalg.eig(acov)

    print("acov = ", acov)
    
    print("eigenvalues = ", eigval)
    print("eigenvectors = ", eigvec)

    if dispshow:
        dx, dy = tangent(xstar,ystar)
        ax_xy.plot([xstar,xstar+dx*rspan/2.], [ystar,ystar+dy*rspan/2.], 'm--')
        ax_xy.plot([xstar, xstar+sqrt(eigval[0])*eigvec[0][0]], [ystar, ystar+sqrt(eigval[0])*eigvec[0][1]], 'k-')
        ax_xy.plot([xstar, xstar+sqrt(eigval[1])*eigvec[1][0]], [ystar, ystar+sqrt(eigval[1])*eigvec[1][1]], 'r-')
        ax_xy.plot([xstar, xstar+sqrt(eigval[2])*eigvec[2][0]], [ystar, ystar+sqrt(eigval[2])*eigvec[2][1]], 'b-')
        # ax_yz.plot([ystar, ystar+sqrt(eigval[0])*eigvec[0][1]], [0, sqrt(eigval[0])*eigvec[0][2]], 'k-')
        # ax_yz.plot([ystar, ystar+sqrt(eigval[1])*eigvec[1][1]], [0, sqrt(eigval[1])*eigvec[1][2]], 'r-')
        # ax_yz.plot([ystar, ystar+sqrt(eigval[2])*eigvec[2][1]], [0, sqrt(eigval[2])*eigvec[2][2]], 'b-')
        ax_xz.plot([xstar, xstar+sqrt(eigval[0])*eigvec[0][0]], [0., sqrt(eigval[0])*eigvec[0][2]], 'k-')
        ax_xz.plot([xstar, xstar+sqrt(eigval[1])*eigvec[1][0]], [0., sqrt(eigval[1])*eigvec[1][2]], 'r-')
        ax_xz.plot([xstar, xstar+sqrt(eigval[2])*eigvec[2][0]], [0., sqrt(eigval[2])*eigvec[2][2]], 'b-')    
        ax_xy.set_xlim(xstar-rspan, xstar+rspan) ;    ax_xy.set_ylim(ystar-rspan, ystar+rspan)
        # ax_yz.set_xlim(ystar-rspan, ystar+rspan) ;    ax_yz.set_ylim(-rspan, rspan)
        ax_xz.set_ylim(-rspan, rspan) ;    ax_xz.set_xlim(xstar-rspan, xstar+rspan)

        fig.set_size_inches(4.,10.)
        savefig(filename+'_eig.png')
    if disp:
        return time, dispx, dispy, dispz, eigval, eigvec
    else:
        return time, [xmin, xmax], [ymin, ymax], [zmin, zmax]
    
def tovolume(ar):
    '''
    takes a 3D array and interpolates at half-steps in all the three coords
    makes a Nx X Ny X Nz -> (Nx-1) X (Ny-1) X (Nz-1) 
    '''
    return (ar[1:,1:,1:]+ar[1:,1:,:-1]+ar[1:,:-1,1:]+ar[1:,:-1,:-1]+
            ar[:-1,1:,1:]+ar[:-1,1:,:-1]+ar[:-1,:-1,1:]+ar[:-1,:-1,:-1])/8.
    
def allcurrents_dyntest(narr, ddir = 'tintoD3_high600', prefix = 'from_array.prim', tcor = 0., xrange = [-1000,2500], yrange = [-1500,1500], nx = 100, ny = 100, zslice = 0., ifcalc = True):
    
    
    if ifcalc:
        nnarr = size(narr)
    
        tar = [] # zeros(nnarr)
        uvb1mean = [] # zeros(nnarr)
        uvb2mean = [] #  zeros(nnarr)
        fout = open(ddir+'/uvb.dat', 'w+')
        fout.write('#  t[d]  <uvb>  D(uvb)')
    
        for k in arange(nnarr):
            filename = ddir+'/'+prefix+'.'+'{:05d}'.format(narr[k])+'.athdf'
            if exists(filename):
                t, uvb1, uvb2 = currents(narr[k], ddir = ddir, prefix = 'from_array.prim', zslice = zslice, togrid = False, xrange = xrange, yrange = yrange, nx = nx, ny = ny, tcor=tcor, dynamotest = True)
                tar.append(t) ; uvb1mean.append(uvb1); uvb2mean.append(uvb2)
            print(t, uvb1, uvb2)
            fout.write(str(t)+' '+str(uvb1)+' '+str(uvb2)+'\n')
        close('all')

        tar = asarray(tar) ;  uvb1mean = asarray(uvb1mean) ;  uvb2mean = asarray(uvb2mean)
        
        fout.flush()
        fout.close()
    else:
        lines = loadtxt(ddir+'/uvb.dat')
        tar = lines[:,0]  ; uvb1mean = lines[:,1]  ; uvb2mean = lines[:,2]
    
    clf()
    fig = figure()
    plot(tar, uvb1mean, 'k.', mfc='none')
    plot(tar, -uvb1mean, 'k.')
    plot(tar, uvb2mean, 'rx')
    plot(tar, tar*0. + 1./9., 'g--')
    ylim(1e-3, 1.0)
    yscale('log')
    xlabel(r'$t$, d', fontsize=16) ; ylabel(r'$\langle \mathbf{v} \cdot \mathbf{j} \times \mathbf{B}\rangle / \langle v j B\rangle$', fontsize=16)
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    fig.set_size_inches(6.,8.)
    show()
        
    
def currents(nfile, minlev = 0, ddir = 'tintoD3_high600', prefix = 'from_array.prim', vrange = [-10., 0.], ifcbar=True, zslice = 0., component = None, togrid = False, xrange = [-1000,2500], yrange = [-1500,1500], nx = 100, ny = 100, tcor=0., dynamotest = False):
    '''
    calculates currents as MF curls and makes helicity and statistics
    '''
    filename = ddir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'
    
    if dynamotest:
        data = athena_read.athdf(filename, quantities = ['Bcc1', 'Bcc2', 'Bcc3', 'vel1', 'vel2', 'vel3', 'r0'], raw = True)
        anglesum = 0. ; anglenorm = 0.
        uvb1sum = 0.; uvb1norm = 0.
        uvb2sum = 0.; uvb2norm = 0.
    else:
        data = athena_read.athdf(filename, quantities = ['Bcc1', 'Bcc2', 'Bcc3'], raw = True)
        
    time = data['Time']
    
    levels = data['Levels']
    nlevels = size(levels)
    levrange = levels.max()-minlev+1 # number of AMR levels analysed
    
    lcount = zeros(levrange)
    
    nhist = 20 # number of hystogram bins
    nF = 21 # number of Fourier bins
    ldist = zeros([levrange, nhist])
    lscalear = zeros(levrange)
    bins = (64.) ** (arange(nhist+1)/double(nhist)) 
    binF = (64.) ** (arange(nF+1)/double(nF))/2.  # real frequency is binF/lscale[ksize]
    binF[0] = 0.
    
    ifpds = False
    
    pds = zeros([levrange, nF])
    dpds = zeros([levrange, nF])
    npoints = zeros([levrange, nF])
    
    vctr = 0 # counter for visualized regions
    
    if togrid:
        # remap to a regular XY mesh
        xreg = (xrange[1]-xrange[0]) * arange(nx)/double(nx) + xrange[0]
        yreg = (yrange[1]-yrange[0]) * arange(ny)/double(ny) + yrange[0]
        yreg2, xreg2 = meshgrid(yreg, xreg, indexing = 'ij')
        jreg = zeros([ny, nx])
        if dynamotest:
            vjcorreg = zeros([ny, nx])
            vjnormreg = zeros([ny, nx])
            r0reg = zeros([ny, nx])
            helreg = zeros([ny, nx])
            helnorm = zeros([ny, nx])
            uvbreg = zeros([ny, nx])
    
    clf()
    fig = figure()

    for k in arange(nlevels):
        if (levels[k]>=minlev):        
            x = data['x1v'][k,:] 
            y = data['x2v'][k,:] 
            z = data['x3v'][k,:] 
            dx = data['x1f'][k,1]-data['x1f'][k,0]
            dy = data['x2f'][k,1]-data['x2f'][k,0]
            dz = data['x3f'][k,1]-data['x3f'][k,0]
            dv = dx * dy * dz
            ksize = levels[k]-minlev
            lscalear[ksize] = (x.max() - x.min())
            lcount[ksize] += 1
            
            bcc3 = data['Bcc3'][k,:]
            bcc2 = data['Bcc2'][k,:]  
            bcc1 = data['Bcc1'][k,:]
            
            if dynamotest:
                vel3 = data['vel3'][k,:]
                vel2 = data['vel2'][k,:]  
                vel1 = data['vel1'][k,:]
                r0 = data['r0'][k,:]
                                           
            if ifpds:
                # Fourier spectra:
                Fbcc3 = fft.fftn(bcc3) # B^2 per unit minimal frequency (\nu_min = 2/dx = 2/dy = 2/dz)
            
                # frequency meshes:
                lfreq_x = fft.fftfreq(size(x), dx) 
                lfreq_y = fft.fftfreq(size(y), dy)
                lfreq_z = fft.fftfreq(size(z), dz)
            
                lx3, ly3, lz3 = meshgrid(lfreq_x, lfreq_y, lfreq_z)
            
                # print("frequencies ", lfreq_x.min(),"..", lfreq_x.max())
                # print("bin frequencies ", binF.min()/lscalear[ksize],"..", binF.max()/lscalear[ksize])
                for kF in arange(nF):
                    lfreqsq = lx3**2+ly3**2+lz3**2
                    w = (lfreqsq >= (binF[kF]/lscalear[ksize])**2) * (lfreqsq < (binF[kF+1]/lscalear[ksize])**2)
                    # print(w.sum())
                    if(w.sum()>0):
                        norm = 4.*pi/3. * (binF[kF+1]**3-binF[kF]**3) / (binF[kF+1]-binF[kF]) / lscalear[ksize]**2
                        pds[ksize, kF] += ((Fbcc3.real**2+Fbcc3.imag**2)[w]).mean() * norm
                        dpds[ksize, kF] += ((Fbcc3.real**2+Fbcc3.imag**2)[w]).std() * norm
                        npoints[ksize, kF] += w.sum()
                    
            # spatial variation analysis
            
            jx1 = (bcc3[:,1:,:]-bcc3[:,:-1,:])/dy # Nx, Ny-1, Nz
            jx2 = (bcc2[1:,:,:]-bcc2[:-1,:,:])/dz # Nx, Ny, Nz-1
            jy1 = (bcc1[1:,:,:]-bcc1[:-1,:,:])/dz 
            jy2 = (bcc3[:,:,1:]-bcc3[:,:,:-1])/dx
            jz1 = (bcc2[:,:,:-1]-bcc2[:,:,:-1])/dx 
            jz2 = (bcc1[:,1:,:]-bcc1[:,:-1,:])/dy
            
            jx = (jx1[1:,:,1:]+jx1[1:,:,:-1]+jx1[:-1,:,1:]+jx1[:-1,:,:-1])/4. + (jx2[:,1:,1:]+jx2[:,1:,:-1]+jx2[:,:-1,1:]+jx2[:,:-1,:-1])/4. # Nx-1, Ny-1, Nz-1
            jy = (jy1[:,1:,1:]+jy1[:,1:,:-1]+jy1[:,:-1,1:]+jy1[:,:-1,:-1])/4. + (jy2[1:,1:,:]+jy2[1:,:-1,:]+jy2[:-1,1:,:]+jy2[:-1,:-1,:])/4.
            jz = (jz1[1:,1:,:]+jz1[1:,:-1,:]+jz1[:-1,1:,:]+jz1[:-1,:-1,:])/4. + (jz2[1:,:,1:]+jz2[1:,:,:-1]+jz2[:-1,:,1:]+jz2[:-1,:,:-1])/4.
            # (staggered grid)
            
            jx = tovolume(jx) ; jy = tovolume(jy) ; jz = tovolume(jz) 
            
            hel = bcc1[1:-1,1:-1,1:-1] * jx + bcc2[1:-1,1:-1,1:-1] * jy + bcc3[1:-1,1:-1,1:-1] * jz # helicity
            b = sqrt(bcc1[1:-1,1:-1,1:-1]**2+bcc2[1:-1,1:-1,1:-1]**2+bcc3[1:-1,1:-1,1:-1]**2)
            j = sqrt(jx**2+jy**2+jz**2) 
            
            if dynamotest:
                vjcor = vel1[1:-1,1:-1,1:-1] * jx + vel2[1:-1,1:-1,1:-1] * jy + vel3[1:-1,1:-1,1:-1] * jz
                anglesum += (vjcor).sum() * dv 
                anglenorm += sqrt((jx**2+jy**2+jz**2)*(vel1**2+vel2**2+vel3**2)[1:-1,1:-1,1:-1]).sum() * dv
                v = sqrt(vel1**2+vel2**2+vel3**2)[1:-1,1:-1,1:-1]
                
                # print(shape(vel1), shape(bcc1), shape(jx))
                # ii = input("shapes")
                
                uvb = mixed([vel1[1:-1,1:-1,1:-1], vel2[1:-1,1:-1,1:-1], vel3[1:-1,1:-1,1:-1]], 
                            [bcc1[1:-1,1:-1,1:-1], bcc2[1:-1,1:-1,1:-1], bcc3[1:-1,1:-1,1:-1]], 
                            [jx, jy, jz])
                
                uvb1sum += (uvb*r0[1:-1,1:-1,1:-1] * (r0[1:-1,1:-1,1:-1]>0.9)).sum() * dv
                uvb2sum += (uvb**2*r0[1:-1,1:-1,1:-1] * (r0[1:-1,1:-1,1:-1]>0.9)).sum() * dv
                uvb1norm += ((b * j * v) *r0[1:-1,1:-1,1:-1] * (r0[1:-1,1:-1,1:-1]>0.9)).sum() * dv
                uvb2norm += ((b * j * v)**2 *r0[1:-1,1:-1,1:-1] * (r0[1:-1,1:-1,1:-1]>0.9)).sum() * dv
                
                uvb /= b * j * v
            
            if j.max()>0.:  
                jfloor = j[j>0.].min()
                lscale = b / maximum(j, jfloor) 
                lscale = ma.masked_array(lscale, mask = (j<=0.))
            else:
                lscale = b * 0.
            # 8. / (j[1:,1:,1:]+j[1:,1:,:-1]+j[1:,:-1,1:]+j[1:,:-1,:-1]+
            #        j[:-1,1:,1:]+j[:-1,1:,:-1]+j[:-1,:-1,1:]+j[:-1,:-,:-1])
            
            for q in arange(nhist):
                w = (lscale >= (bins[q]*lscalear[ksize])) * (lscale < (bins[q+1]*lscalear[ksize]))
                ldist[ksize, q] += w.sum() / dv
                
            ## visualization:
            if (z.max() >= (zslice-dz)) and (z.min() < (zslice+dz)):
                kzslice = abs(z[1:-1]-zslice).argmin()
                if component == None:
                    jslice = j[kzslice,:,:] 
                    pc = pcolormesh(x[1:-1], y[1:-1], log10(jslice), vmin = vrange[0], vmax = vrange[1])
                else:
                    if component == 'z':
                        jslice = jz[kzslice,:,:]
                    if component == 'x':
                        jslice = jx[kzslice,:,:]
                    if component == 'y':
                        jslice = jy[kzslice,:,:]
                    pc = pcolormesh(x[1:-1], y[1:-1], jslice, vmin = vrange[0], vmax = vrange[1])
                        
                if togrid:
                    y2, x2 = meshgrid(y[1:-1], x[1:-1], indexing = 'ij')
                    w =  (xreg2 >= (x.min()-dx*1.)) & (xreg2 <= (x.max()+dx*1.)) &  (yreg2 >= (y.min()-dy*1.)) & (yreg2 <= (y.max()+dy*1.))
                    if w.sum() > 0:
                        # print(w.sum(), "points")
                        # print(shape(x2), shape(y2), shape(jslice))
                        jreg[w] = griddata((y2.flatten(), x2.flatten()), jslice.flatten(), (yreg2[w], xreg2[w]), method = 'nearest', fill_value = 0.)   
                        if dynamotest:
                            vjcorreg[w] = griddata((y2.flatten(), x2.flatten()), vjcor[kzslice,:,:].flatten(), (yreg2[w], xreg2[w]), method = 'nearest', fill_value = 0.)
                            vjnormreg[w] = griddata((y2.flatten(), x2.flatten()), sqrt(vel1**2+vel2**2+vel3**2)[kzslice,1:-1,1:-1].flatten() * sqrt(jx**2+jy**2+jz**2)[kzslice,:,:].flatten(), (yreg2[w], xreg2[w]), method = 'nearest', fill_value = 0.)
                            r0reg[w] = griddata((y2.flatten(), x2.flatten()), r0[kzslice,1:-1,1:-1].flatten(), (yreg2[w], xreg2[w]), method = 'nearest', fill_value = 0.)
                            helreg[w] = griddata((y2.flatten(), x2.flatten()), hel[kzslice,:,:].flatten(), (yreg2[w], xreg2[w]), method = 'nearest', fill_value = 0.)
                            helnorm[w] = griddata((y2.flatten(), x2.flatten()), (j*b)[kzslice,:,:].flatten(), (yreg2[w], xreg2[w]), method = 'nearest', fill_value = 0.)
                            uvbreg[w] = griddata((y2.flatten(), x2.flatten()), uvb[kzslice,:,:].flatten(), (yreg2[w], xreg2[w]), method = 'nearest', fill_value = 0.)
                    
                if((jslice>0).sum() > 0):
                    y2, x2 = meshgrid(y[1:-1], x[1:-1], indexing='ij')
                    if (vctr==0):
                        xmin = x2[jslice>0.].min()
                        xmax = x2[jslice>0.].max()
                        ymin = y2[jslice>0.].min()
                        ymax = y2[jslice>0.].max()
                    else:
                        xmin = minimum(x2[jslice>0.].min(), xmin)
                        xmax = maximum(x2[jslice>0.].max(), xmax)
                        ymin = minimum(y2[jslice>0.].min(), ymin)
                        ymax = maximum(y2[jslice>0.].max(), ymax)
                    vctr += 1
    xlim(xmin, xmax)
    ylim(ymin, ymax)
    if ifcbar:
        cb = colorbar(mappable=pc)
        if component == None:
            cb.set_label(r'$\log_{10}j$')
        else:
            cb.set_label(r'$j_'+component+'$')
    title(r't = '+str(round(data['Time']))+', '+'z = '+str(zslice))

    xlim(xrange[0], xrange[1])  ; ylim(yrange[0], yrange[1])
    
    if ifcbar:
        fig.set_size_inches(10.,8. * (ymax-ymin)/(xmax-xmin))
        # fig.set_size_inches(7.,6. * (ymax-ymin)/(xmax-xmin))
    else:
        fig.set_size_inches(9.,7.5 * (ymax-ymin)/(xmax-xmin))

    
    if component == None:
        savefig(ddir+'/arawXY'+'{:05d}'.format(nfile)+'_j.png', DPI=500)
    else:
        savefig(ddir+'/arawXY'+'{:05d}'.format(nfile)+'_j'+component+'.png', DPI=500)
    # show()
    
    if togrid:
        clf()
        fig =figure()
        if component is None:
            pc = pcolormesh(xreg, yreg, log10(jreg), vmin = vrange[0], vmax = vrange[1])
        else:
            pc = pcolormesh(xreg, yreg, jreg, vmin = vrange[0], vmax = vrange[1])
        title(r't = $'+str(round((data['Time']+tcor)*tscale/24.))+'$d, '+'z = '+str(zslice))
    
        xlim(xrange[0], xrange[1])  ; ylim(yrange[0], yrange[1])
        
        if ifcbar:
            cb = colorbar(mappable=pc)
            if component == None:
                cb.set_label(r'$\log_{10}j$')
            else:
                cb.set_label(r'$j_'+component+'$')
            fig.set_size_inches(12.,12. * (ymax-ymin)/(xmax-xmin))
            # fig.set_size_inches(7.,6. * (ymax-ymin)/(xmax-xmin))
        else:
            fig.set_size_inches(12.,11. * (ymax-ymin)/(xmax-xmin))
        show()
        if dynamotest:
            #            vjcorreg = ma.masked_array(vjcorreg, r0reg < 0.9)
            clf()
            fig =figure()
            pc = pcolormesh(xreg, yreg, uvbreg, vmin = -1, vmax = 1)
            title(r't = $'+str(round((data['Time']+tcor)*tscale/24.))+'$d, '+'z = '+str(zslice))
    
            xlim(xrange[0], xrange[1])  ; ylim(yrange[0], yrange[1])
        
            if ifcbar:
                cb = colorbar(mappable=pc)
                cb.set_label(r'$\mathbf{v} \cdot \mathbf{j} \times \mathbf{B} / vjB$')
                # cb.set_label(r'$\mathbf{j} \cdot \mathbf{v} / |\mathbf{j}| |\mathbf{v}|$')
                fig.set_size_inches(12.,12. * (ymax-ymin)/(xmax-xmin))
                # fig.set_size_inches(7.,6. * (ymax-ymin)/(xmax-xmin))
            else:
                fig.set_size_inches(12.,11. * (ymax-ymin)/(xmax-xmin))
            savefig(ddir+'/arawXY'+'{:05d}'.format(nfile)+'_uvB.png')
            show()
            clf()
            fig =figure()
            pc = pcolormesh(xreg, yreg, vjcorreg/vjnormreg, vmin = -1, vmax = 1)
            title(r't = $'+str(round((data['Time']+tcor)*tscale/24.))+'$d, '+'z = '+str(zslice))
    
            xlim(xrange[0], xrange[1])  ; ylim(yrange[0], yrange[1])
        
            if ifcbar:
                cb = colorbar(mappable=pc)
                cb.set_label(r'$\cos \mathbf{j} \wedge \mathbf{v}$')
                # cb.set_label(r'$\mathbf{j} \cdot \mathbf{v} / |\mathbf{j}| |\mathbf{v}|$')
                fig.set_size_inches(12.,12. * (ymax-ymin)/(xmax-xmin))
                # fig.set_size_inches(7.,6. * (ymax-ymin)/(xmax-xmin))
            else:
                fig.set_size_inches(12.,11. * (ymax-ymin)/(xmax-xmin))
            savefig(ddir+'/arawXY'+'{:05d}'.format(nfile)+'_vj.png')
            show()
            clf()
            fig =figure()
            pc = pcolormesh(xreg, yreg, helreg/helnorm, vmin = -1, vmax = 1)
            title(r't = $'+str(round((data['Time']+tcor)*tscale/24.))+'$d, '+'z = '+str(zslice))
    
            xlim(xrange[0], xrange[1])  ; ylim(yrange[0], yrange[1])
        
            if ifcbar:
                cb = colorbar(mappable=pc)
                cb.set_label(r'$\mathbf{j} \cdot \mathbf{B} / jB$')
                # cb.set_label(r'$\mathbf{j} \cdot \mathbf{v} / |\mathbf{j}| |\mathbf{v}|$')
                fig.set_size_inches(12.,12. * (ymax-ymin)/(xmax-xmin))
                # fig.set_size_inches(7.,6. * (ymax-ymin)/(xmax-xmin))
            else:
                fig.set_size_inches(12.,11. * (ymax-ymin)/(xmax-xmin))
            savefig(ddir+'/arawXY'+'{:05d}'.format(nfile)+'_hel.png')
            show()
            
            # helicity distribution:
            nhel = 10
            helbins = arange(nhel+1)/double(nhel)*2.-1.
            heldist = zeros(nhel) ; dheldist = zeros(nhel)
            
            for q in arange(nhel):
                w = ((helreg/helnorm) > helbins[q]) & ((helreg/helnorm) <= helbins[q+1])
                heldist[q] = w.sum() #(helreg/helnorm)[w].mean()
                dheldist[q] = sqrt(w.sum())# (helreg/helnorm)[w].std()
                
            helbins_c = (helbins[1:]+helbins[:-1])/2.
            helbins_s = (helbins[1:]-helbins[:-1])/2.

            clf()
            errorbar(helbins_c, heldist/helbins_s, xerr = helbins_s, yerr = dheldist, fmt = '.k')
            xlabel(r'$h = \mathbf{j} \cdot \mathbf{B} / jB$') ; ylabel(r'${\rm d}N/{\rm d}h$')
            show()
        
    if ifpds:
        for k in arange(levrange):
            pds[k,:] /= lcount[k]
            dpds[k,:] /= lcount[k] * sqrt(npoints[k,:]-1.)
        # dpds = sqrt(dpds / npoints - (pds/npoints)**2)
        dpds[npoints<=1] = 0.
    
        binF_c = (binF[1:]+binF[:-1])/2.
        binF_d = (binF[1:]-binF[:-1])/2.
    
        bin_c = (bins[1:]+bins[:-1])/2.
        bin_d = (bins[1:]-bins[:-1])/2.

        nmax = 0
    
        p = 4.
    
        clf()
        fig, ax = subplots()
        bintmp = arange(1000) * 10.+1.
    
        ax.plot(bintmp, 1.e5*(bintmp/10.)**(-2), 'r-')
        ax.plot(bintmp, 1.e5*(bintmp/10.)**(-p), 'g:')
        for k in arange(levrange):
            # ax.plot(bin_c*lscalear[k], ldist[k,:], 'ok')
            ax.errorbar(bin_c*lscalear[k], ldist[k,:]/bin_d/lscalear[k], xerr = bin_d*lscalear[k], yerr = sqrt(ldist[k,:])/bin_d/lscalear[k], fmt = 'ok', markersize = k, linewidth = k)
            nmax = maximum(nmax, (ldist[k,:]/bin_d/lscalear[k]).max())
        ax.tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
        ax.tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
        ylim(0.1, nmax)
        xlabel(r'$l = B/j$') ; ylabel(r'$dN/dl$')
        xscale('log') ; yscale('log')
        savefig('lscales.png')
    
        print(dpds.max())
    
        clf()
        fig, ax = subplots()
        for k in arange(levrange):
            if lcount[k]>0:
                ax.plot([1./lscalear[k],1./lscalear[k]], [(pds/npoints).max()*1e-8, (pds/npoints).max()*2.], 'r:')
                # ax.plot(bin_c*lscalear[k], ldist[k,:], 'ok')
                ax.errorbar(binF_c/lscalear[k], pds[k,:], xerr = binF_d/lscalear[k], yerr = dpds[k,:], fmt = 'ok', markersize = k, linewidth = k/levrange)
                # nmax = maximum(nmax, (ldist[k,:]/bin_d/lscalear[k]).max())
        ax.tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
        ax.tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
        xlim((binF_c[0]-binF_d[0]/2.)/lscalear[0], binF[-1]/lscalear[-1])
        ylim(pds.max()*1e-8, pds.max()*2.)
        xlabel(r'$k$') ; ylabel(r'$dP/dk$')
        xscale('log') ; yscale('log')
        savefig('B3F.png')
        
    if dynamotest:
        return (data['Time']+tcor)*tscale/24., uvb1sum / uvb1norm, sqrt(uvb2sum / uvb2norm- (uvb1sum / uvb1norm)**2) # anglesum/anglenorm
    
def torflux(narr, ddir = 'tintoD3_omega2', prefix = 'from_array.prim'):
    nnarr = size(narr)
    existential = []
    
    massboost = 1e3
    
    ctr = 0
    
    for kfile in arange(nnarr):
        filename = ddir+'/'+prefix+'.{:05d}'.format(narr[kfile])+'.athdf'
        if exists(filename+'_phit.dat'):
            lines = loadtxt(filename+'_phit.dat')
            ttmp = lines[0,0] ; phitmp = lines[1:,0] ; fluxtmp = lines[1:,1]
            if ctr == 0:
                lshape = shape(lines)
                nphi = lshape[0]-1
                tar = zeros(nnarr) ; phitar = concatenate([phitmp,phitmp+2.*pi]) ;  fluxtar = zeros([nnarr, nphi*2])
                
            tar[kfile] = ttmp
            fluxtar[kfile,:] = concatenate([fluxtmp, fluxtmp])
            existential.append(kfile)
            ctr += 1

    existential = asarray(existential)
    nexist = size(existential)
        
    if nexist < nnarr:
        # print(existential)
        print(nexist, ' files exist out of ', nnarr)
        fluxtar_new = zeros([nexist, 2*nphi])
        tar = tar[existential]
        ctr = 0
        for kfile in arange(nexist):
            fluxtar_new[kfile, :] = fluxtar[existential[kfile], :]
            fluxtar_new[kfile, :] = fluxtar[existential[kfile], :]
        fluxtar = copy(fluxtar_new)
        print(shape(fluxtar), shape(tar))
        nnarr = nexist
        
    fluxtar_norm = copy(fluxtar)
    fluxtar_azav = zeros(nnarr)  ;  fluxtar_azd = zeros(nnarr)
    fluxtar_min = fluxtar.min(axis=1)  ;  fluxtar_max = fluxtar.max(axis=1)
    
    for kfile in arange(nnarr):
        fluxtar_azav[kfile] = fluxtar[kfile, :].mean()
        fluxtar_azd[kfile] = fluxtar[kfile, :].std()
        
        fluxtar_norm[kfile, :] /= fluxtar[kfile, :].mean()
        
    
    # reading Phiz for comparison
    l = loadtxt(ddir+'/phibz.dat')
    print(shape(l))
    tz = l[:,0] - t0 * tscale/24. ; phiz = l[:,1]

    '''
    clf()
    fig =figure()
    pcolormesh(tar, phitar * 180./pi, log10(transpose(fluxtar) * phiscale/ sqrt(massboost)), vmin = -1, vmax = 2)
    cb = colorbar()
    cb.set_label(r'$\log_{10}\Phi_{\rm t}$ [$10^{28}$Mx]')
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    xlabel(r'$t$, d', fontsize=16)  ;  ylabel(r'$\varphi$, deg', fontsize=16)
    plot(tar, tar*0.+180., 'w:')
    plot(tar, tar*0.+180.+360., 'w:')
    plot(tar+50., (tar-tar.mean()) * sqrt(addmass / (rper)**3) * 24. / tscale * (180./pi), 'w--')
    plot(tar+50., (tar-tar.mean()) * sqrt(addmass / (5.*rper)**3) * 24. / tscale * (180./pi), 'w--')
    ylim(0.,720.)   ; xlim(tar.min(),tar.max())
    # set_title(r'$t = '+str(round(t, 2))+'$d')
    fig.set_size_inches(15, 5.)
    savefig("PhiT.png")
    savefig("PhiT.pdf")
    show()
    clf()
    fig =figure()
    pcolormesh(tar, phitar * 180./pi, transpose(fluxtar_norm))
    cb = colorbar()
    cb.set_label(r'$\Phi_{\rm t}/\langle\Phi_{\rm t}\rangle_t$')
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    xlabel(r'$t$, d', fontsize=16)  ;  ylabel(r'$\varphi$, deg', fontsize=16)
    plot(tar, tar*0.+180., 'w:')
    plot(tar, tar*0.+180.+360., 'w:')
    plot(tar+50., (tar-tar.mean()) * sqrt(addmass / (rper)**3) * 24. / tscale * (180./pi), 'w--')
    plot(tar+50., (tar-tar.mean()) * sqrt(addmass / (5.*rper)**3) * 24. / tscale * (180./pi), 'w--')
    ylim(0.,720.)   ; xlim(tar.min(),tar.max())
    # set_title(r'$t = '+str(round(t, 2))+'$d')
    fig.set_size_inches(15, 5.)
    savefig("PhiTn.png")
    savefig("PhiTn.pdf")
    show()
    
    clf()
    fig = figure()
    # errorbar(tar, fluxtar_azav, yerr = fluxtar_azd, fmt = 'ko')
    plot(tar, fluxtar_min, 'k:')
    plot(tar, fluxtar_max, 'k:')
    plot(tz, phiz * phiscale / sqrt(massboost), 'r-')
    fig.set_size_inches(15, 5.)
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    xlabel(r'$t$, d', fontsize=16) ; ylabel(r'$\Phi_{\rm t}$ [$10^{28}$Mx]')
    yscale('log')
    fig.set_size_inches(15, 5.)
    savefig("PhiTav.png")
    savefig("PhiTav.pdf")
    show()
    '''
    
    # compound picture:
    clf()
    fig = figure(figsize=(15,15))
    gs = gridspec.GridSpec(3, 30) 
    ax0 = subplot(gs[0,:-2])
    cbax0 = subplot(gs[0,-1])
    
    pc0 = ax0.pcolormesh(tar, phitar * 180./pi, log10(transpose(fluxtar) * phiscale/ sqrt(massboost)), vmin = 0, vmax = 3, shading='gouraud')
    cb = colorbar(pc0, cax = cbax0)
    cb.set_label(r'$\log_{10}\Phi_{\rm t}$ [$10^{28}$Mx]', fontsize=14)
    ax0.tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    ax0.tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    ax0.set_xlabel(r'$t$, d', fontsize=16)  ;  ax0.set_ylabel(r'$\varphi$, deg', fontsize=16)
    ax0.plot(tar, tar*0.+180., 'w:')
    ax0.plot(tar, tar*0.+180.+360., 'w:')
    ax0.plot(tar+50., (tar-tar.mean()) * sqrt(addmass / (rper)**3) * 24. / tscale * (180./pi), 'w--')
    ax0.plot(tar+50., (tar-tar.mean()) * sqrt(addmass / (5.*rper)**3) * 24. / tscale * (180./pi), 'w--')
    ax0.set_ylim(0.,720.)   ;   ax0.set_xlim(tar.min(),tar.max())
    
    ax1 = subplot(gs[1,:-2])
    cbax1 = subplot(gs[1,-1])
    pc1 = ax1.pcolormesh(tar, phitar * 180./pi, transpose(fluxtar_norm), shading='gouraud')
    cb = colorbar(pc1, cax = cbax1)
    cb.set_label(r'$\Phi_{\rm t}/\langle\Phi_{\rm \varphi}\rangle_t$', fontsize=14)
    ax1.tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    ax1.tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    ax1.set_xlabel(r'$t$, d', fontsize=16)  ;  ax1.set_ylabel(r'$\varphi$, deg', fontsize=16)
    ax1.plot(tar, tar*0.+180., 'w:')
    ax1.plot(tar, tar*0.+180.+360., 'w:')
    ax1.plot(tar+50., (tar-tar.mean()) * sqrt(addmass / (rper)**3) * 24. / tscale * (180./pi), 'w--')
    ax1.plot(tar+50., (tar-tar.mean()) * sqrt(addmass / (5.*rper)**3) * 24. / tscale * (180./pi), 'w--')
    ax1.set_ylim(0.,720.)   ; ax1.set_xlim(tar.min(),tar.max())
    
    ax2 = subplot(gs[2,:-2])
    ax2.plot(tar, fluxtar_min, 'k:')
    ax2.plot(tar, fluxtar_max, 'k:')
    ax2.plot(tz, phiz * phiscale / sqrt(massboost), 'r-')
    # fig.set_size_inches(15, 5.)
    ax2.tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    ax2.tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    ax2.set_xlabel(r'$t$, d', fontsize=16) ; ax2.set_ylabel(r'$\Phi_{\rm t}$ [$10^{28}$Mx]', fontsize=16)
    ax2.set_xlim(tar.min(),tar.max())   ;ax2.set_yscale('log')
    ax2.set_ylim
    savefig("Phi3.png")
    savefig("Phi3.pdf")
    show()
    
    
def azcross(nfile, ddir = 'tintoD3_omega2', prefix = 'from_array.prim', zrange=[-100.,100.], rmax=1000., naz = 3, azshift = 0., phiar = None, qua = 'rho', nr = 100, nz = 101, dphi = 0.1, ifeq = False, vrange = None, zslice = 0., tcor = 0., xrange=None, yrange = None, tracercutoff = 0.0, iflog = False):
    '''
    azimuthal cross-sections from raw data
    '''
    filename = ddir+'/'+prefix+'.{:05d}'.format(nfile)+'.athdf'
    
    print("reading ", filename)
    
    if qua=='b':
        data = athena_read.athdf(filename, quantities = ['Bcc1', 'Bcc2', 'r0'], raw = True)
    else:
        data = athena_read.athdf(filename, quantities = qua, raw = True)

    levels = data['Levels']
    nlevels = size(levels)
    t = (data['Time']+tcor)*tscale/24.

    qar = zeros([nr, nz]) # it will be re-used for all the azimuths
    r0ar = zeros([nr, nz]) # it will be re-used for all the azimuths
    
    npoints = zeros([nr, nz])
    
    
    if phiar is None:
        phiar = 2.*pi*arange(naz) / double(naz) + azshift
    else:
        naz = size(phiar)
    
    if qua=='b':
        Phit = zeros(naz)

    
    rmin = 10.
    
    zbins = arange(nz+1)/double(nz) * (zrange[1]-zrange[0])+zrange[0]
    # rbins = (rmax / rmin)**(arange(nr+1)/double(nr))*rmin
    rbins = arange(nr+1)/double(nr) * rmax
    
    dzar = (zrange[1]-zrange[0]) /double(nz)
    drar = rmax/double(nr)
    
    zbinc = (zbins[1:]+zbins[:-1])/2.
    rbinc = (rbins[1:]+rbins[:-1])/2.
    
    zbins2, rbins2 = meshgrid(zbins, rbins, indexing = 'ij')
    
    clf()
    fig, ax = subplots(naz, 1, gridspec_kw={'height_ratios': [1] * naz})
    
    for kaz in arange(naz):
    # loop in azimuthals
        npoints *= 0. ; qar *= 0.
        for k in arange(nlevels):
            x = data['x1v'][k,:]
            y = data['x2v'][k,:]
            z = data['x3v'][k,:]
            dx = x[1]-x[0] ; dy = y[1]-y[0] ; dz = z[1]-z[0]
            z3, y3, x3 = meshgrid(z, y, x, indexing = 'ij')
            r3 = sqrt(x3**2+y3**2)

            if qua=='b':
                q = (data['Bcc2'][k,:,:,:] * x3 - data['Bcc1'][k,:,:,:] * y3 ) / r3
                r0 = data['r0'][k,:,:,:]
            else:
                q = data[qua][k,:]

            phi = arctan2(y3, x3)
            phidiff = (phi-phiar[kaz]) % (2.*pi)
            w = (abs(phidiff) < dphi) & (r3 < rmax)
            if (w.sum() > 0): #  & (dz < dzar) & (dx < drar):
                # plot it in Rz plane somehow...
                for kr in arange(nr):
                    for kz in arange(nz):
                        wl = (abs(phidiff) < dphi) & (z3 <= zbins[kz+1]+dzar/2.) & (z3 >= zbins[kz]-dzar/2.) & (r3 < rbins[kr+1]) & (r3 >= rbins[kr])
                        if wl.sum() > 0:
                            qar[kr, kz] += q[wl].sum()
                            if qua=='b':
                                r0ar[kr, kz] += r0[wl].sum()
                            npoints[kr, kz] += wl.sum()
                            
        qar = ma.masked_array(qar, npoints <= 0)
        if iflog: 
            pcc = ax[kaz].pcolormesh(rbinc, zbinc, transpose(log10(qar/double(npoints))), vmin = vrange[0], vmax = vrange[1]) 
        else:
            pcc = ax[kaz].pcolormesh(rbinc, zbinc, transpose((qar/double(npoints))), vmin = vrange[0], vmax = vrange[1]) #, shading='flat')
        ax[kaz].contour(rbinc, zbinc, transpose((r0ar/double(npoints))), levels = [0.5,0.9, 0.95,0.99], colors = 'w', linestyles=['-.','--', ':', '-'])
        ax[kaz].set_ylabel(r'$Z$, $R_\odot$', fontsize=16)
        ax[kaz].set_title(r'$\varphi = '+str(round(phiar[kaz]*180./pi,2))+'^\circ$', fontsize=16)        
        ax[kaz].tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
        ax[kaz].tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
        
        if kaz == (naz-1):
            ax[kaz].set_xlabel(r'$\varpi$, $R_\odot$', fontsize=16)
        else:
            ax[kaz].get_xaxis().set_ticks([])
        print("phi = ", phiar[kaz], " finished")
        
        if qua=='b':
            Phit[kaz] = (maximum(qar,0.)*(r0ar/double(npoints) > tracercutoff)/double(npoints)).sum() * drar * dzar      
        
    fig.set_size_inches(12.*rmax/naz /(zrange[1]-zrange[0]), 12.)
    savefig('azcross.png')
    show()
    
    if qua=='b':
        # ASCII output:
        fout = open(filename+'_phit.dat', 'w+')
        fout.write('# time time [d]\n')
        fout.write('# phi Phit\n')
        
        fout.write(str(t)+' '+str(t)+'\n')
        for kaz in arange(naz):
            fout.write(str(phiar[kaz])+' '+str(Phit[kaz])+'\n')
            
        fout.flush()
        fout.close()
    
    
    if ifeq:
        clf()
        fig, ax = subplots(1)
        
        for k in arange(nlevels):
            x = data['x1v'][k,:]
            y = data['x2v'][k,:]
            z = data['x3v'][k,:]
            # print("z = ", z.min(), z.max())
            # print("nz = ", size(z))
            dx = x[1]-x[0] ; dy = y[1]-y[0] ; dz = z[1]-z[0]
            z3, y3, x3 = meshgrid(z, y, x, indexing = 'ij')
            r3 = sqrt(x3**2+y3**2)
            
            
            if qua=='b':
                q = (data['Bcc2'][k,:,:,:] * x3 - data['Bcc1'][k,:,:,:] * y3 ) / r3
            else:
                q = data[qua][k,:]
            
            if (z.min()<=(zslice+dz)) and (z.max()>=(zslice-dz)):
                kzsort = abs(z-zslice).argsort()
                kzslice1 = kzsort[0]
                kzslice2 = kzsort[1]
                q1 = q[kzslice1,:,:]
                q2 = q[kzslice2,:,:]
                q = (zslice-z[kzslice1]) * (q2-q1) / (z[kzslice2]-z[kzslice1])+q1
            
                wout = ((q-q1)*(q-q2)) > 0. # in case interpolation goes wrong
                if wout.sum() > 0:
                    q[wout] = maximum(minimum(maximum(q1[wout], q2[wout]), q[wout]), minimum(q1[wout], q2[wout]))
             
                if iflog:
                    pc=ax.pcolormesh(x, y, log10(q), vmin = vrange[0], vmax = vrange[1], cmap = 'viridis')
                else:
                    pc=ax.pcolormesh(x, y, (q), vmin = vrange[0], vmax = vrange[1], cmap = 'viridis')
            
        cb = colorbar(pc, orientation='vertical')
    
        if qua=='press':
            if iflog:
                cb.set_label(r'$\log_{10}P$', fontsize=14)
            else:
                cb.set_label(r'$P$', fontsize=14)
        elif qua=='rho':
            cb.set_label(r'$\rho$', fontsize=14)
        elif qua=='b':
            cb.set_label(r'$B_\varphi$', fontsize=14)
        else:
            cb.set_label(qua)
 
        for kaz in arange(naz):
            plot([0., rmax * cos(phiar[kaz])], [0., rmax * sin(phiar[kaz])], 'w:')
        
        if xrange is None:
            ax.set_xlim(data['x1v'].min(), data['x1v'].max())
        else:
            ax.set_xlim(xrange[0], xrange[1])
        if yrange is None:
            ax.set_ylim(data['x2v'].min(), data['x2v'].max())
        else:
            ax.set_ylim(yrange[0], yrange[1])            
            ax.set_xlabel(r'$X$, $R_\odot$', fontsize=16)  
        ax.set_ylabel(r'$Y$, $R_\odot$', fontsize=16)
        ax.set_title(r'$t = '+str(round(t, 2))+'$d')
        tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
        tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
        fig.set_size_inches(12., 12.)
        ax.set_aspect('equal')
        savefig('azcross_eq.png')
        show()
    
    if qua=='b':
        for k in arange(naz):
            print(phiar[k], " ", Phit[k])
        return t, Phit
    
def azav(nfile, minlev = 0, ddir = 'tintoD4', prefix = 'from_array.prim', zrange=[-100.,100.], rmax=1000., nr=100, nz=101, qua_array = ['r0','rho','Bcc1', 'Bcc2', 'Bcc3', 'vel1', 'vel2', 'vel3', 'press'], ifalpha = True, tcor = 0.):
    '''
    plots azimuthally averaged Rz plot
    '''
    filename = ddir+'/'+prefix+'.{:05d}'.format(nfile)+'.athdf'
    
    print("reading ", filename)
    
    nqua = size(qua_array)
    data = athena_read.athdf(filename, quantities = qua_array, raw = True)

    time = data['Time']
    
    levels = data['Levels']
    nlevels = size(levels)
 
    zarray = (zrange[1]-zrange[0]) * arange(nz+1)/double(nz)+zrange[0]
    rarray = rmax * arange(nr+1)/double(nr)
     
    npoints = zeros([nr,nz])
    qs = zeros([nqua,nr,nz])
    dqs = zeros([nqua,nr,nz]) # dispersions
    
    brphi = zeros([nr, nz])
    brz = zeros([nr, nz])
    bphiz = zeros([nr, nz])
    
    Rrphi = zeros([nr, nz])
    Rrz = zeros([nr, nz])
    Rphiz = zeros([nr, nz])
    
    vrs = zeros([nr, nz])
    vphis = zeros([nr, nz])
    vzs = zeros([nr, nz])
    
    press_int = zeros([nr, nz])
       
    for k in arange(nlevels):
        if (levels[k]>=minlev):
            x = data['x1v'][k,:] 
            y = data['x2v'][k,:] 
            z = data['x3v'][k,:] 
            dx = data['x1f'][k,1]-data['x1f'][k,0]
            dy = data['x2f'][k,1]-data['x2f'][k,0]
            dz = data['x3f'][k,1]-data['x3f'][k,0]
            dv = dx * dy * dz
            z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
            r = sqrt(x3**2+y3**2)
            
            w = (r <= rmax) * (z3 >= zrange[0]) * (z3 <= zrange[1])
            
            if w.sum()>0:
                # print("block N ", k, " out of ", nlevels)
                for kr in arange(nr):
                    for kz in arange(nz):
                        w1 = (r>=rarray[kr]) * (r<=rarray[kr+1]) * (z3 >= zarray[kz]) * (z3 <= zarray[kz+1])
                        if w1.sum()>0:
                            npoints[kr,kz] += w1.sum() * dv
                            for kq in arange(nqua):
                                qua = qua_array[kq]
                                if (qua == 'Bcc1'): # rcyl component
                                    q = (data['Bcc1'][k,:] * x3 + data['Bcc2'][k,:] * y3 )/ r 
                                    br = q
                                elif (qua == 'Bcc2'): # phi component
                                    q = (-data['Bcc1'][k,:] * y3 + data['Bcc2'][k,:] * x3 )/ r 
                                    bphi = q
                                elif (qua == 'Bcc3'):
                                    q = data['Bcc3'][k,:]
                                    bz = data['Bcc3'][k,:]
                                elif (qua == 'press'):
                                    q = data[qua][k,:]
                                    press = q
                                elif (qua == 'vel1'): # rcyl component
                                    q = (data['vel1'][k,:] * x3 + data['vel2'][k,:] * y3 )/ r 
                                    vr = q                                    
                                elif (qua == 'vel2'): # phi component
                                    q = (-data['vel1'][k,:] * y3 + data['vel2'][k,:] * x3 )/ r 
                                    vphi = q
                                elif (qua == 'vel3'):
                                    q = data['vel3'][k,:]
                                    vz = data['vel3'][k,:]
                                elif (qua == 'rho'):
                                    q = data[qua][k,:]
                                    rho = q
                                else:
                                    # print("what is this quantity??")
                                    q = data[qua][k,:]
                                    # print(qua)
                                    
                                qs[kq, kr,kz] += q[w1].sum() * dv
                                dqs[kq, kr,kz] += (q[w1]**2).sum() * dv
                                
                            brphi[kr,kz] += (br * bphi)[w1].sum() * dv                           
                            brz[kr,kz] += (br * bz)[w1].sum() * dv
                            bphiz[kr,kz] += (bphi * bz)[w1].sum() * dv
                            
                            # Reynolds stress:
                            Rrphi[kr,kz] += (rho * vr * vphi)[w1].sum() * dv
                            Rrz[kr,kz] += (rho * vr * vz)[w1].sum() * dv
                            Rphiz[kr,kz] += (rho * vphi * vz)[w1].sum() * dv
                            
                            # modified velocity components
                            vrs[kr, kz] += (sqrt(rho) * vr)[w1].sum() * dv
                            vphis[kr, kz] += (sqrt(rho) * vphi)[w1].sum() * dv
                            vzs[kr, kz] += (sqrt(rho) * vz)[w1].sum() * dv
                            
                            press_int[kr, kz] +=press[w1].sum() * dv
                            
    # should make a hdf:
    hfile = h5py.File(filename+'_rphi.hdf5', 'w')
    glo = hfile.create_group('globals')
    glo.attrs['Time'] = data['Time']+tcor # code units here
    # glo.attrs['xstar'] = xstar
    # glo.attrs['ystar'] = ystar

    geom = hfile.create_group('geometry')
    geom.create_dataset("r", data=rarray)
    geom.create_dataset("z", data=zarray)
    
    hfile.flush()
    
    for kq in arange(nqua):
        qua = qua_array[kq]                     
        print("writing ",qua)
        qm = qs[kq,:,:]/npoints
        dq = dqs[kq,:,:]/npoints - qm**2
        qm[npoints<=0] = 0.                     
        qgroup = hfile.create_group(qua)
        qgroup.create_dataset(qua, data=qm)
        qgroup.create_dataset("D"+qua, data=dq)  # dispersion
        if qua == 'Bcc1':
            br = qm
        if qua == 'Bcc3':
            bz = qm
        if qua == 'Bcc2':
            bphi = qm

    vrs /= npoints ; vphis /= npoints ; vzs /= npoints
            
    # MF correlations:
    qgroup = hfile.create_group("BB")
    qgroup.create_dataset("rphi", data=brphi/npoints - br * bphi)
    qgroup.create_dataset("rz", data=brz/npoints - br * bz)
    qgroup.create_dataset("phiz", data=bphiz/npoints - bz * bphi)
    
    # Reynolds stress:
    qgroup = hfile.create_group("Rey")
    qgroup.create_dataset("rphi", data=Rrphi/npoints - vrs * vphis)
    qgroup.create_dataset("rz", data=Rrz/npoints - vrs * vzs)
    qgroup.create_dataset("phiz", data=Rphiz/npoints - vzs * vphis)
    qgroup.create_dataset("vrs", data=vrs)
    qgroup.create_dataset("vphis", data=vphis)
    qgroup.create_dataset("vzs", data=vzs)
    
    qgroup_n = hfile.create_group('npoints')
    qgroup_n.create_dataset('npoints', data=npoints)

    hfile.flush()
    hfile.close()

    # plotting:
    clf()
    fig=figure()
    
    press = None
    
    for kq in arange(nqua):
        qua = qua_array[kq]                     
        print("plotting ",qua)
    
        qm = ma.masked_array(squeeze(qs[kq,:,:])/npoints, mask = (npoints<=0.))
        subplot(nqua,1,kq+1)               
        
        if qua == 'press':
            z2, r2 = meshgrid(zarray, rarray, indexing = 'ij')
            pc = pcolormesh(rarray, zarray, log10(transpose(qm)/r2[1:,1:]**2))
        elif qua == 'rho':
            pc = pcolormesh(rarray, zarray, log10(transpose(qm)))
        else:    
            pc = pcolormesh(rarray, zarray, transpose(qm))
        xlabel(r'$R$') ; ylabel(r'$z$') 
        colorbar()
        if qua == 'press':
            # press = qm
            title(r' $P R^2$')
        if qua == 'Bcc1':
            title(r' $B_\varpi$')
        elif qua == 'Bcc2':
            print(shape(rarray), shape(bz))
            s = streamplot(rarray[1:], zarray[1:], transpose(br), transpose(bz), color = transpose(log10(br**2+bz**2+bphi**2))*0.5, cmap = 'hot_r')
            c1 = colorbar()
            c1.set_label(r'$\log_{10} B$')
            title(r' $B_\varphi$')
        elif qua == 'Bcc3':
            title(r' $B_z$')
        else:
            title(r' '+qua)
    fig.set_size_inches(8, 8*nqua)
    savefig('azav.png')
    show()
    
    clf()
    fig=figure()
    if not(ifalpha):
        pc = pcolormesh(rarray, zarray, transpose(brphi))
        title(r'$\langle \Delta B_\varphi \Delta B_r \rangle$')
    else:
        pc = pcolormesh(rarray, zarray, np.log10(-transpose(brphi/press_int)), vmin = -3, vmax = 0)
        title(r'$\alpha$')
    xlabel(r'$R$') ; ylabel(r'$z$') 
    cb =  colorbar()
    cb.set_label(r'$\log_{10}\alpha$')
    fig.set_size_inches(5, 5)
    savefig('azav_bphi.png')
    show()
        
    clf()
    fig=figure()
    if not(ifalpha):
        pc = pcolormesh(rarray, zarray, transpose(Rrphi))
        title(r'$\langle \Delta \rho v_\varphi \Delta v_r \rangle$')
    else:
        pc = pcolormesh(rarray, zarray, np.log10(-transpose(Rrphi/press_int)))#, vmin = -3, vmax = 0)
        title(r'$\alpha_{\rm R}$')
    xlabel(r'$R$') ; ylabel(r'$z$') 
    cb =  colorbar()
    cb.set_label(r'$\log_{10}\alpha$')
    fig.set_size_inches(5, 5)
    savefig('azav_Rphi.png')
    show()
    
    print(shape(z2))
    print(shape(brphi), shape(Rrphi))
    
    clf()
    scatter(brphi/press_int, Rrphi/press_int)
    xlabel(r'$\alpha_{\rm M}$') ; ylabel(r'$\alpha_{\rm R}$')
    fig.set_size_inches(5, 5)
    savefig('azav_alphalpha.png')
    show()
    
    

def angleplot(ddir = 'GT', nth = 30):
    
    th = arange(nth)/double(nth-1)*pi
    
    tau = zeros(nth)
    taumax = zeros(nth)
    taumin = zeros(nth)
    
    for k in arange(nth):
        tautmp = taver_tau(th[k], ddir = ddir)
        tau[k] = tautmp[0]
        taumin[k] = tautmp[1]
        taumax[k] = tautmp[2]
    
    clf()
    plot(th * 180./pi, tau, 'k-')
    plot(th * 180./pi, taumin, 'r:')
    plot(th * 180./pi, taumax, 'r:')
    yscale('log')
    ylabel(r'$\tau$')
    xlabel(r'$\theta$, deg')
    savefig('angleplot.png')
    
def taver_tau(th0, ddir = 'GT'):
    hfile = h5py.File(ddir+'/tazav.hdf5', 'r')
    
    geom=hfile["geometry"]        
    glo=hfile["globals"]
    # t=glo.attrs["Time"]
    r = geom['r'][:] ; z = geom['z'][:] 
    r0 = hfile['r0']['mean'][:]
    rho = hfile['rho']['mean'][:]
    drho = hfile['rho']['rms'][:]
    rhomin = hfile['rho']['min'][:]
    rhomax = hfile['rho']['max'][:]
    
    # print(shape(r), shape(z))
    # print(shape(rho))
    
    rc = (r[1:]+r[:-1])/2. ; zc = (z[1:]+z[:-1])/2.
    
    sple = scipy.interpolate.RectBivariateSpline(rc, zc, (rho))
    dsple = scipy.interpolate.RectBivariateSpline(rc, zc, (drho))
    sple1 = scipy.interpolate.RectBivariateSpline(rc, zc, (rhomin))
    sple2 = scipy.interpolate.RectBivariateSpline(rc, zc, (rhomax))
    
    nl = size(r)
    
    if th0 <= 0.:
        lmax = z.max()
    elif th0 == pi/2.:
        lmax = r.max()
    else:
        lmax = minimum(z.max()/abs(cos(th0)), r.max()/sin(th0))
    
    l = lmax * arange(nl)/double(nl-1)
    
    rhoslice = sple.ev(l*sin(th0), l*cos(th0))
    drhoslice = dsple.ev(l*sin(th0), l*cos(th0))
    rhoslice1 = sple1.ev(l*sin(th0), l*cos(th0))
    rhoslice2 = sple2.ev(l*sin(th0), l*cos(th0))
    
    tau = trapz(rhoslice, x=l) * 1.4372e+08 # assuming masses are in 1e-3 Msun, distances in Rsun, kappa=0.35cm^2/g
    tau1 = trapz(rhoslice1, x=l) * 1.4372e+08 # assuming masses are in 1e-3 Msun, distances in Rsun, kappa=0.35cm^2/g
    tau2 = trapz(rhoslice2, x=l) * 1.4372e+08 # assuming masses are in 1e-3 Msun, distances in Rsun, kappa=0.35cm^2/g
    lcorr = 1.0
    
    # dtau = sqrt(trapz(drhoslice**2, x=l) * lcorr ) * 1.4372e+08
    
    clf()
    plot(l, rhoslice, 'k-')
    plot(l, rhoslice1, 'r:')
    plot(l, rhoslice2, 'r:')
    yscale('log')
    xlabel(r'$l$, $R_\odot$') ; ylabel(r'$\rho$, $10^{-3}M_\odot/R_\odot^3$')
    savefig('lslice.png')
    
    return tau, tau1, tau2
    
def azav_taver(nlist, ddir = 'GT', prefix = 'from_array.prim'):
    '''
    picks a number of snapshots (given by nlist) and makes plots averaged in time and phi
    '''
    
    ctr = 0
    
    times = zeros(size(nlist)) ; exe = zeros(size(nlist), dtype=bool)
    
    for k in arange(size(nlist)):
        filename = ddir+'/'+prefix+'.'+'{:05d}'.format(nlist[k])+'.athdf'
        print(filename)
        if exists(filename+'_rphi.hdf5'):
            exe[k] = True
            hfile = h5py.File(filename+'_rphi.hdf5', 'r')
            geom=hfile["geometry"]
            
            glo=hfile["globals"]
            times[k]=glo.attrs["Time"]
            r = geom['r'][:] ; z = geom['z'][:] # shd be identical for all the snapshots
            r0 = hfile['r0']['r0'][:]
            rho = hfile['rho']['rho'][:]
            press = hfile['press']['press'][:]
            npoints = hfile['npoints']['npoints'][:]
            # print("npoints = ", npoints.max())
            # ii = input("N")
            B1 = ma.masked_array(hfile['Bcc1']['Bcc1'][:], mask = (npoints<=0))
            B2 = ma.masked_array(hfile['Bcc2']['Bcc2'][:], mask = (npoints<=0))
            B3 = ma.masked_array(hfile['Bcc3']['Bcc3'][:], mask = (npoints<=0))
            dB1 = ma.masked_array(hfile['Bcc1']['DBcc1'][:], mask = (npoints<=0))
            dB2 = ma.masked_array(hfile['Bcc2']['DBcc2'][:], mask = (npoints<=0))
            dB3 = ma.masked_array(hfile['Bcc3']['DBcc3'][:], mask = (npoints<=0))
            
            Brphi1 = ma.masked_array(hfile['BB']['rphi'][:], mask = (npoints<=0))
            Brz1 = ma.masked_array(hfile['BB']['rz'][:], mask = (npoints<=0))
            Bphiz1 = ma.masked_array(hfile['BB']['phiz'][:], mask = (npoints<=0))
            
            vrs1 = ma.masked_array(hfile['Rey']['vrs'][:], mask = (npoints<=0))
            vphis1 = ma.masked_array(hfile['Rey']['vphis'][:], mask = (npoints<=0))
            vzs1 = ma.masked_array(hfile['Rey']['vzs'][:], mask = (npoints<=0))
            Rrphi1 = ma.masked_array(hfile['Rey']['rphi'][:], mask = (npoints<=0))
            Rrz1 = ma.masked_array(hfile['Rey']['rz'][:], mask = (npoints<=0))
            Rphiz1 = ma.masked_array(hfile['Rey']['phiz'][:], mask = (npoints<=0))
            
            print("Rrphi = ", Rrphi1.min(), Rrphi1.max())
            
            if ctr == 0:
                b1m = B1 ; b2m = B2 ; b3m = B3
                b1d = B1**2+dB1 ; b2d = B2**2+dB2 ; b3d = B3**2+dB3
                Brphi = B1 * B2 + Brphi1
                Brz = B1 * B3 + Brz1
                Bphiz = B2 * B3 + Bphiz1
                Rrphi = Rrphi1 + vrs1 * vphis1 
                Rrz = Rrz1 +  vrs1 * vzs1
                Rphiz = Rphiz1 + vphis1 * vzs1
                vrs = vrs1 ; vphis = vphis1 ; vzs = vzs1
                
                r0m = r0 ; rhom = rho
                r0d = r0**2 ; rhod = rho**2
                rhomin = rho ; rhomax = rho
                npointstot = npoints
            else:
                b1m += B1 ; b2m += B2 ; b3m += B3
                b1d += B1**2+dB1 ; b2d += B2**2+dB2 ; b3d += B3**2+dB3
                Brphi += Brphi1 + B1 * B2
                Brz += Brz1  + B1 * B3
                Bphiz += Bphiz1  + B2 * B3
                Rrphi += Rrphi1  + vrs1 * vphis1 
                Rrz += Rrz1 + vrs1 * vzs1
                Rphiz += Rphiz1 + vphis1 * vzs1
                vrs += vrs1 ; vphis += vphis1 ; vzs += vzs1
                
                r0m += r0 ; rhom += rho
                r0d += r0**2 ; rhod += rho**2
                rhomin = minimum(rho, rhomin) ; rhomax = maximum(rho, rhomax)
                npointstot += npoints
            ctr += 1
            print(ctr, "files read")
        
    b1m /= double(ctr) ;   b2m /= double(ctr) ;   b3m /= double(ctr)
    r0m /= double(ctr) ; rhom /= double(ctr)
    vrs /= double(ctr) ; vphis /= double(ctr) ; vzs /= double(ctr)
    
    b1d = sqrt(b1d/double(ctr)-b1m**2) ; b2d = sqrt(b2d/double(ctr)-b2m**2) ; b3d = sqrt(b3d/double(ctr)-b3m**2) 
    Brphi = Brphi / double(ctr) - b1m * b2m
    Brz = Brz / double(ctr) - b1m * b3m
    Bphiz = Bphiz / double(ctr) - b2m * b3m

    Rrphi = Rrphi / double(ctr) -  vrs * vphis
    Rphiz = Rphiz / double(ctr) -  vzs * vphis
    Rrz = Rrz / double(ctr) -  vzs * vrs
    
    r0d = sqrt(r0d-r0m**2) ; rhod = sqrt(rhod-rhom**2) 
    
    bmin = b2m.min() ; bmax = b2m.max()
    
    rc = (r[1:]+r[:-1])/2. ; zc = (z[1:]+z[:-1])/2.
    
    z2, r2 = meshgrid(zc,rc)
    
    # HDF5 output:
    hfile = h5py.File(ddir+'/tazav.hdf5', 'w')
    glo = hfile.create_group('globals')
    glo.attrs['Time1'] = times[exe].min()
    glo.attrs['Time2'] = times[exe].max()
    print((times[exe].min() + 1630.)*tscale/24., " to ", (times[exe].max() + 1630.)*tscale/24., " days")
    geom = hfile.create_group('geometry')
    geom.create_dataset("r", data=r)
    geom.create_dataset("z", data=z)
    qgroup = hfile.create_group("mean B")
    qgroup.create_dataset("Br", data=b1m)
    qgroup.create_dataset("Bphi", data=b2m)
    qgroup.create_dataset("Bz", data=b3m)
    qgroup = hfile.create_group("cov B")
    qgroup.create_dataset("dBr", data=b1d**2)
    qgroup.create_dataset("dBphi", data=b2d**2)
    qgroup.create_dataset("dBz", data=b3d**2)
    qgroup.create_dataset("dBrBphi", data=b1d**2)
    qgroup.create_dataset("Brphi", data=Brphi)
    qgroup.create_dataset("Brz", data=Brz)
    qgroup.create_dataset("Bphiz", data=Bphiz)
    
    qgroup_n = hfile.create_group('npoints')
    qgroup_n.create_dataset('npoints', data=npointstot)

    qgroup_rho = hfile.create_group("rho")
    qgroup_rho.create_dataset("mean", data=rhom)
    qgroup_rho.create_dataset("rms", data=rhod)
    qgroup_rho.create_dataset("min", data=rhomin)
    qgroup_rho.create_dataset("max", data=rhomax)
    
    qgroup_tracer = hfile.create_group("r0")
    qgroup_tracer.create_dataset("mean", data=r0m)
    qgroup_tracer.create_dataset("rms", data=r0d)

    hfile.flush()
    hfile.close()    
    
    clf()
    fig=figure()
    subplot(121)
    dmin = (rhom).min()
    dmax = (rhom).max()
    
    pc = pcolormesh(r, z, log10(transpose(rhom)), vmin = log10(dmin), vmax = log10(dmax)) 
                    # 0.5*log10(transpose(B1**2+B2**2+B3**2)))
    xlabel(r'$R$') ; ylabel(r'$z$') ; title(r'$\log_{10}\langle \rho\rangle$')
    colorbar()
    subplot(122)
    pc = pcolormesh(r, z, log10(transpose(rhod/rhom))) # , vmin = log10(dmin), vmax = log10(dmax)) 
                    # 0.5*log10(transpose(B1**2+B2**2+B3**2)))
    xlabel(r'$R$, $R_\odot$') ; ylabel(r'$z$, $R_\odot$') ; title(r'$\log_{10}\Delta \rho/\langle\rho\rangle$')
    colorbar()
    fig.set_size_inches(12., 5.)
    savefig('azav_taver_rho.png')
    show()
    
    clf()
    fig=figure()
    subplot(121)
    dmin = ((rhom)*r2**1.5).min()
    dmax = ((rhom)*r2**1.5).max()
    
    pc = pcolormesh(r, z, transpose(r0m), vmin = 0., vmax = 0.01) 
                    # 0.5*log10(transpose(B1**2+B2**2+B3**2)))
    xlabel(r'$R$, $R_\odot$') ; ylabel(r'$z$, $R_\odot$') ; title(r'$\langle R_0\rangle$')
    colorbar()
    subplot(122)
    pc = pcolormesh(r, z, transpose(r0d), vmin = 0., vmax = 0.01) 
                    # 0.5*log10(transpose(B1**2+B2**2+B3**2)))
    xlabel(r'$R$, $R_\odot$') ; ylabel(r'$z$, $R_\odot$') ; title(r'$\Delta R_0$')
    colorbar()
    fig.set_size_inches(12., 5.)
    savefig('azav_taver_r0.png')
    show()
    
    clf()
    fig=figure()
    subplot(121)
    pcm = pcolormesh(r, z, transpose(b2m), vmin = bmin, vmax = bmax) 
                    # 0.5*log10(transpose(B1**2+B2**2+B3**2)))
    streamplot(transpose(r2), transpose(z2), transpose(b1m), transpose(b3m), color = 'w', density = .5)
    xlabel(r'$R$') ; ylabel(r'$z$') ; title(r'$\langle B_\varphi\rangle$')
    colorbar(pcm)
    subplot(122)
    pcd = pcolormesh(r, z, log10(transpose(b2d))) 
                    # 0.5*log10(transpose(B1**2+B2**2+B3**2)))
    xlabel(r'$R$, $R_\odot$') ; ylabel(r'$z$, $R_\odot$') ; title(r'$\log_{10}\Delta B_\varphi$')
    colorbar(pcd)
    fig.set_size_inches(12., 5.)
    savefig('azav_taver_Bphi.png')
    show()
    
    clf()
    fig=figure()
    subplot(121)
    pc = pcolormesh(r, z, transpose(b1m), vmin = bmin, vmax = bmax) 
                    # 0.5*log10(transpose(B1**2+B2**2+B3**2)))
    xlabel(r'$R$, $R_\odot$') ; ylabel(r'$z$, $R_\odot$') ; title(r'$\langle B_r\rangle$')
    colorbar()
    subplot(122)
    pc = pcolormesh(r, z, log10(transpose(b1d))) 
                    # 0.5*log10(transpose(B1**2+B2**2+B3**2)))
    xlabel(r'$R$, $R_\odot$') ; ylabel(r'$z$, $R_\odot$') ; title(r'$\log_{10}\Delta B_r$')
    colorbar()
    fig.set_size_inches(12., 5.)
    savefig('azav_taver_Br.png')
    show()
    
    clf()
    fig=figure()
    subplot(121)
    pc = pcolormesh(r, z, transpose(b3m), vmin = bmin, vmax = bmax) 
                    # 0.5*log10(transpose(B1**2+B2**2+B3**2)))
    xlabel(r'$R$') ; ylabel(r'$z$') ; title(r'$\langle B_z\rangle$')
    colorbar(pc)
    subplot(122)
    pc = pcolormesh(r, z, log10(transpose(b3d))) 
                    # 0.5*log10(transpose(B1**2+B2**2+B3**2)))
    xlabel(r'$R$, $R_\odot$') ; ylabel(r'$z$, $R_\odot$') ; title(r'$\log_{10}\Delta B_z$')
    colorbar()
    fig.set_size_inches(12., 5.)
    savefig('azav_taver_Bz.png')
    show()
    
    clf()
    fig=figure()
    scatter(b3m, b2m, c=b1m)
    colorbar()
    xlabel(r'$\langle B_\varphi\rangle$') ; ylabel(r'$\langle B_z\rangle$')
    savefig('azav_BB.png')
    show()
    
    clf()
    fig=figure()
    pc = pcolormesh(r, z, (transpose(Brphi)))
    xlabel(r'$R$, $R_\odot$') ; ylabel(r'$z$, $R_\odot$') ; title(r'$\langle \Delta B_r \Delta B_\varphi\rangle$')
    colorbar(pc)
    fig.set_size_inches(5., 5.)
    savefig('azav_taver_BrBphi.png')
    show()
    
    # ranges for alpha
    vmin_a = quantile(Brphi/press, 0.01) 
    vmax_a = quantile(Brphi/press, 0.99) 
    
    clf()
    fig=figure()
    pc = pcolormesh(r, z, (transpose(Brphi/press)), vmin = vmin_a, vmax = vmax_a)
    xlabel(r'$\varpi$, $R_\odot$', fontsize=16) ; ylabel(r'$z$, $R_\odot$', fontsize=16) # ; title(r'$\langle \Delta B_r \Delta B_\varphi\rangle/\langle P \rangle$')
    cb = colorbar(pc)
    cb.set_label(r'$\alpha_{\varpi\varphi}$', fontsize=14)
    # cb.set_label(r'$\langle \Delta B_r \Delta B_\varphi\rangle/\langle P \rangle$')
    print(shape(r), shape(z), shape(rhom))
    contour(r[1:], z[1:], transpose(log10(rhom)), levels=[log10(rhom.max()*0.5)], colors='w')
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    fig.set_size_inches(6.0, 5.)
    fig.tight_layout()
    savefig('azav_taver_alpha.png')
    savefig('azav_taver_alpha.pdf')
    show()
    
    clf()
    fig=figure()
    pc = pcolormesh(r, z, (transpose(Rrphi/press))) #, vmin = vmin_a, vmax = vmax_a)
    xlabel(r'$R$, $R_\odot$') ; ylabel(r'$z$, $R_\odot$') # ; title(r'$\langle \rho \Delta v_r \Delta v_\varphi\rangle/\langle P \rangle$')
    cb = colorbar(pc)
    cb.set_label(r'$\langle \Delta B_r \Delta B_\varphi\rangle/\langle P \rangle$')
    fig.set_size_inches(6.0, 5.)
    fig.tight_layout()
    savefig('azav_taver_Ralpha.png')
    savefig('azav_taver_Ralpha.pdf')
    show()

    clf()
    fig=figure()
    scatter(Brphi/press, Rrphi/press, c=log10(press))
    colorbar()
    xlabel(r'$\langle \Delta B_r \Delta B_\varphi\rangle$') ; ylabel(r'$\langle \rho \Delta v_r \Delta v_\varphi \rangle$')
    # ylim(-0.1, 0.1)
    fig.set_size_inches(6.0, 5.)
    savefig('alphalpha.png')
    show()
    
    
    vmin_b = quantile(Brz/press, 0.01) 
    vmax_b = quantile(Brz/press, 0.99) 

    clf()
    fig=figure()
    pc = pcolormesh(r, z, (transpose(Brz/press)), vmin = vmin_b, vmax = vmax_b)
    xlabel(r'$R$, $R_\odot$') ; ylabel(r'$z$, $R_\odot$') # ; title(r'$\langle \Delta B_r \Delta B_z\rangle / \langle P \rangle$')
    cb = colorbar(pc)
    cb.set_label(r'$\langle \Delta B_r \Delta B_z\rangle/\langle P \rangle$')
    fig.set_size_inches(6.0, 5.)
    fig.tight_layout()
    savefig('azav_taver_alpharz.png')
    savefig('azav_taver_alpharz.pdf')
    show()
    
    vmin_c = quantile(Bphiz/press, 0.01) 
    vmax_c = quantile(Bphiz/press, 0.99) 
    clf()
    fig=figure()
    pc = pcolormesh(r, z, (transpose(Bphiz/press)), vmin = vmin_c, vmax = vmax_c)
    xlabel(r'$\varpi$, $R_\odot$', fontsize=16) ; ylabel(r'$z$, $R_\odot$', fontsize=16) # ; title(r'$\langle \Delta B_\varphi \Delta B_z\rangle / \langle P \rangle$')
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    cb = colorbar(pc)
    # cb.set_label(r'$\langle \Delta B_z \Delta B_\varphi\rangle/\langle P \rangle$')
    cb.set_label(r'$\alpha_{z\varphi}$', fontsize=14)
    contour(r[1:], z[1:], transpose(log10(rhom)), levels=[log10(rhom.max()*0.5)], colors='w')
    fig.set_size_inches(6., 5.)
    fig.tight_layout()
    savefig('azav_taver_alphaphiz.png')
    savefig('azav_taver_alphaphiz.pdf')
    
    # mean values:
    wdisc = (r2 > 20.) * (r2 < 80.) * (z2 < r2) * (r0m > 0.001)
    print("Br dispersion = ", sqrt(b1d[wdisc]).mean(), sqrt(b1d[wdisc]).std()/sqrt(wdisc.sum()))
    print("Bphi dispersion = ", sqrt(b2d[wdisc]).mean(), sqrt(b2d[wdisc]).std()/sqrt(wdisc.sum()))
    print("Bz dispersion = ", sqrt(b3d[wdisc]).mean(), sqrt(b3d[wdisc]).std()/sqrt(wdisc.sum()))
    
    
def azavplot(nfile, ddir = 'Tsq3T_light'):
        
    filename = ddir+'/pois.out1.'+'{:05d}'.format(nfile)+'.athdf'
    hfile = h5py.File(filename+'_rphi.hdf5', 'r')
    
    geom=hfile["geometry"]
    # glo=hfile["globals"]
    r = geom['r'][:] ; z = geom['z'][:]

    print(filename)
    # print(hfile[qua][qua])
    
    r0 = hfile['r0']['r0'][:]
    npoints = hfile['npoints']['npoints'][:]
    B1 = ma.masked_array(hfile['Bcc1']['Bcc1'][:], mask = (npoints<=0))
    B2 = ma.masked_array(hfile['Bcc2']['Bcc2'][:], mask = (npoints<=0))
    B3 = ma.masked_array(hfile['Bcc3']['Bcc3'][:], mask = (npoints<=0))
  
    b = sqrt(B1**2+B2**2+B3**2)

    bmin = quantile(b, 0.1)
    bmax = quantile(b, 0.9)
    
    n = hfile['npoints']['npoints'][:]
    hfile.close()
    
    clf()
    # fig=figure()
    pc = pcolormesh(r, z, transpose(B2), vmin = bmin, vmax = bmax) 
                    # 0.5*log10(transpose(B1**2+B2**2+B3**2)))
    xlabel(r'$R$') ; ylabel(r'$z$') ; title(r'$B_\varphi$')
    colorbar()
    rc = (r[1:]+r[:-1])/2. ; zc = (z[1:]+z[:-1])/2.
    contour(rc,zc, transpose(r0), colors='k', levels=[0.01,0.05])
    r2, z2 = meshgrid(rc, zc)
    # print(shape(r2), shape(z2), shape(B1), shape(B3))
    streamplot(r2, z2, transpose(B1), transpose(B3), color = 'w', density = .5)
    savefig(filename+'_azav_Bphi.png')
    
    clf()
    # fig=figure()
    pc = pcolormesh(r, z, transpose(B1), vmin = bmin, vmax = bmax) 
                    # 0.5*log10(transpose(B1**2+B2**2+B3**2)))
    xlabel(r'$R$') ; ylabel(r'$z$') ; title(r'$B_r$')
    colorbar()
    # rc = (r[1:]+r[:-1])/2. ; zc = (z[1:]+z[:-1])/2.
    contour(rc,zc, transpose(r0), colors='k', levels=[0.01,0.05])
    # r2, z2 = meshgrid(rc, zc)
    # print(shape(r2), shape(z2), shape(B1), shape(B3))
    # streamplot(r2, z2, transpose(B1), transpose(B3), color = 'w', density = .5)
    savefig(filename+'_azav_Br.png')

    clf()
    # fig=figure()
    pc = pcolormesh(r, z, transpose(B3), vmin = bmin, vmax = bmax) 
                    # 0.5*log10(transpose(B1**2+B2**2+B3**2)))
    xlabel(r'$R$') ; ylabel(r'$z$') ; title(r'$B_z$')
    colorbar()
    # rc = (r[1:]+r[:-1])/2. ; zc = (z[1:]+z[:-1])/2.
    contour(rc,zc, transpose(r0), colors='k', levels=[0.01,0.05])
    # r2, z2 = meshgrid(rc, zc)
    # print(shape(r2), shape(z2), shape(B1), shape(B3))
    # streamplot(r2, z2, transpose(B1), transpose(B3), color = 'w', density = .5)
    savefig(filename+'_azav_Bz.png')
 
    clf()
    # fig=figure()
    pc = pcolormesh(r, z, transpose(log10(npoints))) 
    xlabel(r'$R$') ; ylabel(r'$z$') ; title(r'$\log_{10}N$')
    colorbar()
    savefig(filename+'_azav_N.png')
    close()
    
    
# raw plots in eqplane        
        
def rawset(ddir = 'T1C', narr = [0], qua = 'rho', tcor = 0., xrange = None, yrange = None, figscale = 2, phirad = None, zslice = None):

    nnarr = size(narr)
    
    phiBz = zeros(nnarr)
    dvz = zeros(nnarr)
    eb = zeros(nnarr)
    ecc = zeros(nnarr)
    decc = zeros(nnarr)
    
    necbins = 55
    m2ebins = zeros([necbins, nnarr])
    
    t = zeros(nnarr)
    found = zeros(nnarr, dtype=bool)
    
    if qua == 'bernoulli':
        eg = zeros(nnarr)
        ek = zeros(nnarr)
        rstar = zeros(nnarr)
    
    rstar = zeros(nnarr)
    if (qua == 'Bcc3') or (qua == 'b'):
        fout = open(ddir+'/phibz.dat', 'w')
        fout.write('# t  PhiBz\n')
    if qua == 'vel3':
        fout = open(ddir+'/dvz.dat', 'w')
        fout.write('# t  Dvz\n')
    if qua == 'bernoulli':
        fout = open(ddir+'/etest.dat', 'w')
        fout.write('# t  Eg Ek\n')       
    if qua == 'ecc':
        fout = open(ddir+'/eccout.dat', 'w')
        fout.write('# t  e \n')        
    if qua == 'rho':
        fout = open(ddir+'/rhomean.dat', 'w')
        fout.write('# t r rho \n')
        
    for k in arange(nnarr):
        filename = ddir+'/from_array.prim.'+'{:05d}'.format(narr[k])+'.athdf' 
        if exists(filename):
            found[k] = True
            print(ddir+'/from_array.prim.'+'{:05d}'.format(narr[k])+'.athdf')
            if qua == 'Bcc3':
                t[k], phiBz[k] = rawplot(narr[k], qua = 'Bcc3', minlev = 0, maxlev = 6, dir = ddir, vrange = [-1.e-6, 1.e-6], starwindow = False, ifcbar = True, starwindowsize=300., usebarycenter=False, tcor=tcor, figscale=figscale, addtitle=1, xrange = xrange, yrange = yrange, phirad=phirad, zslice = zslice)
                # rawplot(k, qua = 'rho', minlev = 3, maxlev = 5, zslice = 1., dir = 'T1M', vrange = [-14.,-6.], starwindow = True, ifcbar = True)
                print(str(t[k])+' '+str(phiBz[k])+'\n')
                fout.write(str(t[k])+' '+str(phiBz[k])+'\n')
            elif qua == 'vel3':
                t[k], dvz[k] = rawplot(narr[k], qua = qua, minlev = 0, maxlev = 5, zslice = 0., dir = ddir, vrange = [-1.,1.], starwindow = True, ifcbar = True, starwindowsize=100.+3.5*double(k), usebarycenter=False, tcor=tcor, addtitle=1, figscale=figscale)
                print("t -- Vz: ", str(t[k])+' '+str(dvz[k])+'\n')
                fout.write(str(t[k])+' '+str(dvz[k])+'\n')
                xstar, ystar = star_coords(t[k])
                rstar[k] = sqrt(xstar**2+ystar**2)
            elif qua == 'r0':
                rawplot(narr[k], qua = qua, minlev = 0, maxlev = 5, zslice = 0., dir = ddir, vrange = [0.,0.1], starwindow = False, xrange=[-600,600], yrange=[-1500,200], ifcbar = True, starwindowsize=100.+3.5*double(k), usebarycenter=False, tcor=tcor, addtitle=1, figscale=figscale)
            elif qua == 'b':
                t[k], phiBz[k] = rawplot(narr[k], qua = qua, minlev = 0, maxlev = 5, zslice = 0., dir = ddir, vrange = [-3e-7,3e-7], starwindow = False, starwindowsize=400., ifcbar = True, iflinear = True, usebarycenter=False, tcor=tcor, figscale=figscale, addtitle=1)
            elif qua == 'bernoulli':
                t[k], eg[k], ek[k] = rawplot(narr[k], qua = qua, minlev = 0, maxlev = 6, zslice = 0., dir = ddir, vrange = [-8,-3], ifcbar = True, iflinear = False, addtitle = True, iflog = True, usebarycenter=False, figscale=figscale, domainnet = False, tcor=tcor)
                fout.write(str(t[k])+' '+str(eg[k])+' '+str(ek[k])+'\n')
                xstar, ystar = star_coords(t[k]+t0)
                rstar[k] = sqrt(xstar**2+ystar**2)
            elif qua == 'ecc':
                t[k], ecc[k], decc[k], ebins, mebins = rawplot(narr[k], qua = qua, minlev = 0, maxlev = 6, zslice = 0., dir = ddir, vrange = [0,1], ifcbar = True, iflinear = True, addtitle = True, iflog = False, usebarycenter=False, figscale=figscale, domainnet = False, tcor=tcor, necbins = necbins)
                m2ebins[:, k] = mebins
                # it should also create a distribution in e
                fout.write(str(t[k]+tcor)+' '+str(ecc[k])+' '+str(decc[k])+'\n')
                print(t[k]+tcor, ecc[k], decc[k])
                # ii = input('I')
            elif qua == 'press':
                rawplot(narr[k], qua=qua, dir=ddir, vrange=[-10,-4], zslice=0.1,iflog=True, iflinear=True,ifcbar=True, figscale=figscale, tcor=tcor, domainnet = False, ifplotorbit=False, addtitle=True, xrange=[-300,300], yrange=[-300,300])   
            else:
                rawplot(narr[k], qua = qua, minlev = 0, maxlev = 6, zslice = 0., dir = ddir, vrange = [-10,-5], 
                        ifcbar = True, iflinear = True, addtitle = True, iflog = True, starwindow=False, starwindowsize=1000.,
                        usebarycenter=False, domainnet = True, tcor=tcor, figscale=figscale, xrange = xrange, yrange = yrange)
            if (qua == 'Bz') or (qua == 'b'):
                fout.write(str(t[k])+' '+str(phiBz[k])+'\n')
        else:
            print(filename, ' not found')
        close('all')

    nfound = (found).sum()
        
    t = t[found]
    ecc = ecc[found]
    decc = decc[found]
    phiBz = phiBz[found]
    
    if qua == 'ecc':
        m2ebins_cleaned = zeros([necbins, nfound])
        for kk in arange(necbins):
            m2ebins_cleaned[kk, :] = m2ebins[kk, found]
        
        m2ebins = m2ebins_cleaned
        
    if (qua == 'vel3') or (qua == 'Bcc3') or (qua == 'b') or (qua == 'ecc'):
        fout.flush()
        fout.close()
       
    if qua == 'Bcc3' or (qua == 'b'):
        clf()
        plot(t, phiBz, '.k')
        yscale('log')
        xlabel(r'$t$') ; ylabel(r'$\Phi_{\rm z}$')
        savefig(ddir+'/phiz.png')
    if qua == 'vel3':
        clf()
        plot(t, dvz, 'k.')
        plot(t, sqrt(addmass / rstar), 'r-')
        yscale('log')
        xlabel(r'$t$') ; ylabel(r'$\Delta v_z$')
        savefig(ddir+'/dvz.png')   
    if qua == 'bernoulli':
        clf()
        plot(t, eg, 'k.')
        plot(t, ek, 'b+')
        plot(t, addmass / rstar, 'r:')
        xlabel(r'$t$') ; ylabel(r'$E$')
        savefig(ddir+'/etest.png')   
        
    if qua == 'ecc':
        
        # saving ASCII
        fout = open(ddir+'/eccdist.dat', 'w')

        fout.write('# t  e1 e2 dM/de\n')
        
        for kt in arange(nfound):
            for kb in arange(necbins):
                fout.write(str(t[kt])+' '+str(ebins[kb])+' '+str(ebins[kb+1])+' '+str(m2ebins[kb,kt])+'\n')
                print(str(t[kt])+' '+str(ebins[kb])+' '+str(ebins[kb+1])+' '+str(m2ebins[kb,kt])+'\n')
                
        fout.flush()
        fout.close()
        
        clf()
        plot((t+tcor) * tscale /24., ecc, 'k.')
        errorbar((t+tcor) * tscale /24., ecc, decc, fmt = 'k.', mfc = 'none')
        ylim(0.,1.2)
        xlabel(r'$t$, d') ; ylabel(r'$e$')
        savefig(ddir+'/ecc.png')
        
        ebins_c = (ebins[1:]+ebins[:-1])/2.
        clf()
        fig = figure()
        pcolormesh((t+tcor) * tscale / 24., ebins_c, m2ebins)
        xlabel(r'$t$, d') ; ylabel(r'$e$')
        fig.set_size_inches(8.,10.)
        savefig(ddir+'/ecc_distr.png')
        show()

def edist_show(ddir = 'tintoD3_high600', tcor = 1630.):
    filename = ddir + '/eccdist.dat'
    
    lines = loadtxt(filename)
    t = lines[:,0] ; e1 = lines[:,1] ; e2 = lines[:,2] ; m = lines[:,3]
    
    nt = size(unique(t)) ; nb = size(unique(e1))
    
    m = reshape(m, [nt, nb])
    tar = reshape(t, [nt, nb])
    ear1 = reshape(e1, [nt, nb])  ; ear2 = reshape(e2, [nt, nb]) 
    
    emean = (m*(ear1+ear2)/2.).mean(axis=1)/m.mean(axis=1)
    estd = sqrt((m*((ear1+ear2)/2.)**2).mean(axis=1)/m.mean(axis=1)-emean**2)
    
    print(shape(emean), shape(estd))
    
    ebins = zeros(nb+1)
    ebins[:-1] = unique(e1) 
    ebins[-1] = e2.max()
    
    for kt in arange(nt):
        m[kt, :] /= trapezoid(squeeze(m[kt,:]),  x=(ear1+ear2)[kt,:]/2.)
    
    vmin = quantile(m, 0.2)  ; vmax = m.max()
    
    clf()
    fig = figure()
    pcolormesh((tar+tcor) * tscale / 24., (ear1+ear2)/2., log10(m), vmin = log10(vmin), vmax = log10(vmax), cmap='jet')
    xlabel(r'$t$, d') ; ylabel(r'$e$')
    cb = colorbar()
    cb.set_label(r'$\log_{10} {\rm d}M/{\rm d}e$')
    errorbar((unique(tar)+tcor) * tscale / 24., emean, yerr=estd, fmt='k.')
    fig.set_size_inches(14.,3.)
    fig.tight_layout()
    savefig(ddir+'/ecc_distr.png')
    savefig(ddir+'/ecc_distr.pdf')
    show()

    
    
def rawplot(nfile, maxlev = 10, minlev = 0, qua = 'rho', zslice = 1., dir = 'T1H', xrange = None, yrange = None, vrange = None, starwindow = False, starwindowsize = 200., usebarycenter = False, ifcbar = False, ifrhotracer = False, ifmass = False, domainnet = True, iflinear = True, iflog=False, figscale=1., addtitle=None, ifprofile = False, tcor = 0., ifplotorbit = True, necbins = 10, phirad = None):
    '''
    plots a 2D slice of a 3D AMR simulation
    
    starwindow overrides all the boxes and shows the 20X20 (or starwindowsizeXstarwindowsize) vicinity of the star
    
    nebars has effect if qua = 'ecc'. Then, it is the number of eccentricity bins
    '''
    
    filename = dir+'/from_array.prim.'+'{:05d}'.format(nfile)+'.athdf'
    if qua == 'bernoulli' or qua == 'akin' or qua == 'mach' or qua == 'ecc':
        data = athena_read.athdf(filename, quantities = ['vel1', 'vel2', 'vel3', 'rho', 'press', 'r0'], raw = True) # self-gravity assumed to be off
    elif qua == 'entropy':
        data = athena_read.athdf(filename, quantities = ['rho', 'press', 'r0'], raw = True)
    elif qua == 'v':
        data = athena_read.athdf(filename, quantities = ['vel1', 'vel2'], raw = True)
    elif qua == 'db':
        data = athena_read.athdf(filename, quantities = ['rho', 'Bcc1', 'Bcc2', 'Bcc3'], raw = True)
    elif qua == 'b':
        data = athena_read.athdf(filename, quantities = ['r0', 'Bcc1', 'Bcc2', 'Bcc3'], raw = True)        
    elif qua == 'beta':
        data = athena_read.athdf(filename, quantities = ['press', 'Bcc1', 'Bcc2'], raw = True)
        minbeta = 1e6
    else:              
        if ifrhotracer or ifmass or (qua == 'vel3') or (qua == 'Bcc3'):
            data = athena_read.athdf(filename, quantities = [qua, 'r0'], raw = True)
            if (qua == 'vel3') or (qua == 'Bcc3'):
                vdisp = 0.
                vctr = 0
        else:
            if ifmass:
                data = athena_read.athdf(filename, quantities = ['rho', 'r0'], raw = True)
            data = athena_read.athdf(filename, quantities = [qua], raw = True)
    print('time = ', data['Time'])

    if qua == 'Bcc3' or qua == 'b':
        phiBz = 0.
        
    if vrange is None:
        if qua == 'b':
            vrange = zeros(2)
            vrange[0] = data['Bcc3'].min()
            vrange[1] = data['Bcc3'].max()
        
        if qua=='ecc' or qua=='r0':
            vrange = [0.,1.]
    # print(data['VariableNames'])
    # ii=input('v')
    levels = data['Levels']
    # first coordinate is everywhere the number of the volume
    
    if ifmass:
        masses = [] # stellar masses
        masses_raw = [] # total masses
    
    nlevels = size(levels)
    
    xmin = None  ;  xmax = None  ;   ymin = None  ;  ymax = None
    
    print("maximal level is ", levels.max())
    print(nlevels, " blocks in total")
    
    print("resolution: ")
    x = data['x1v'] ; y = data['x2v'] ; z = data['x3v']
    print(shape(x))
    print("dx = ", (x[:,1]-x[:,0]).min(), "..", (x[:,1]-x[:,0]).max())
    print("dy = ", (y[:,1]-y[:,0]).min(), "..", (y[:,1]-y[:,0]).max())
    print("dz = ", (z[:,1]-z[:,0]).min(), "..", (z[:,1]-z[:,0]).max())

    modifier = '_'+qua
    
    xstar, ystar = star_coords(data['Time']+tcor)
    dxstar, dystar = tangent(xstar, ystar)
    
    print("coordinates: ", xstar, ystar)
    
    vadd = sqrt(2.*addmass/sqrt(xstar**2+ystar**2))
    vxstar = vadd * dxstar ; vystar = vadd * dystar
    
    print("velocity ", dxstar * vadd, dystar * vadd)  
        
    if qua=='bernoulli':
        egrav = 0.
        ekin  = 0.
        eth   = 0.
        mass  = 0.
        vxav  = 0.
        vyav  = 0.

    if qua=='akin':
        minakin=1e10
        r0lim = 0.5
            
    if qua == 'ecc':
        discmass = 0.
        discecc = 0. 
        discdisp = 0.
        r0cutoff = 0.5
        radcutoff = 2500.
        
        eccmin = 0. ; eccmax = 1.2
        ecbins = arange(necbins+1)/double(necbins)*(eccmax-eccmin)+eccmin
        decc = (eccmax-eccmin) / double(necbins)
        mecbins = zeros(necbins) 
                
    rlist = [] ; plist = [] ; r0list = []
    
    if usebarycenter:
        barycenter = zeros(2)
        barycenter_norm = 0.
        
    print(data.keys())
        
    if qua in data.keys():
        print("minimum = ", data[qua][isfinite(data[qua])].min())
        print("maximum = ", data[qua][isfinite(data[qua])].max())
        print(isnan(data[qua]).sum(), " NaN points")
        print(isinf(data[qua]).sum(), " inf points")
            
    dxmin = data['x1v'].max()
                
    clf()
    fig = figure()
    gs = gridspec.GridSpec(1, 2, width_ratios=[0.945,0.045])
    ax = subplot(gs[0])
    
    for k in arange(nlevels):
        if (levels[k]>=minlev) * (levels[k]<=maxlev):
            x = data['x1v'][k,:] 
            y = data['x2v'][k,:] 
            z = data['x3v'][k,:] 
            dz = z[1]-z[0] ; dx = x[1] - x[0] ; dy = y[1] - y[0]
           
            dxmin = minimum(dx, dxmin)
            
            if ifmass:
                r0 = data['r0'][k,:,:,:]
                if r0.max() > 0.01:
                    rho = data['rho'][k,:,:,:]
                    rhostar = rho * r0
                    dx = x[1]-x[0] ; dy = y[1]-y[0]
                    masses.append(rhostar.sum()*dx*dy*dz)
                    masses_raw.append(rho.sum()*dx*dy*dz)
            
            if (z.max() >= (zslice-dz/2.))*(z.min() <= (zslice+dz/2.)):
                if iflinear:
                    w1 = z>zslice
                    w2 = z<zslice
                    if (w1.sum()>0) and (w2.sum()>0):
                        kzslice1 = (z[z>zslice]-zslice).argmin()
                        kzslice2 = (z[z<zslice]-zslice).argmax()
                    else:
                        kzslice1 = abs(z[:-1]-zslice).argmin()
                        kzslice2 = kzslice1+1
                else:
                    kzslice = abs(z-zslice).argmin()
                
                x2, y2 = meshgrid(x-xstar,y-ystar)
                r = sqrt(x2*x2+y2*y2+zslice**2)
                # kzslice = int(floor((zslice-z.min())/(z.max()-z.min()) * double(size(z))))
                # print("kzslice = ", kzslice)
                if qua == 'beta':
                    if iflinear:
                        q1 = (data['Bcc1'][k,kzslice1,:,:]**2+data['Bcc2'][k,kzslice1,:,:]**2+data['Bcc3'][k,kzslice1,:,:]**2)/data['press'][k,kzslice1,:,:]
                        q2 = (data['Bcc1'][k,kzslice2,:,:]**2+data['Bcc2'][k,kzslice2,:,:]**2+data['Bcc3'][k,kzslice2,:,:]**2)/data['press'][k,kzslice2,:,:]
                        q = (zslice-z[kzslice1]) * (q2-q1) / (z[kzslice2]-z[kzslice1])+q1
                    else:
                        q = (data['Bcc1'][k,kzslice,:,:]**2+data['Bcc2'][k,kzslice,:,:]**2+data['Bcc3'][k,kzslice,:,:]**2)/data['press'][k,kzslice,:,:]
                    q = 2./q                    
                    wneg = (q<0.)
                    if False:
                        print("beta = ", q[wneg])
                        print("Bsq = ", data['Bcc1'][k,kzslice2,:,:]**2+data['Bcc2'][k,kzslice2,:,:]**2+data['Bcc3'][k,kzslice2,:,:]**2)
                        print("press = ", (data['press'][k,kzslice2,:,:])[wneg])
                        ii = input('Q<0')
                    
                    pc=ax.pcolormesh(x, y, log10(q), vmin = vrange[0], vmax = vrange[1], cmap = 'hot')
                    wpos = (q>0.)
                    if wpos.sum() > 0:
                        minbeta = minimum(minbeta, q[wpos].min())
                if (qua == 'press') or (qua == 'rho'):
                    if iflinear: # set this up for the other quantities, too!!!
                        q1 = data[qua][k,kzslice1,:,:]
                        q2 = data[qua][k,kzslice2,:,:]
                        q = (zslice-z[kzslice1]) * (q2-q1) / (z[kzslice2]-z[kzslice1])+q1
                        # wneg = (q <= 0.)
                        # q[wneg] = maximum(q1[wneg], q2[wneg])
                    else:    
                        q = data[qua][k,kzslice, :, :]
                    if iflog:
                        pc=ax.pcolormesh(x, y, log10(q), vmin = vrange[0], vmax = vrange[1], cmap = 'hot')
                    else:
                        pc=ax.pcolormesh(x, y, q, vmin = vrange[0], vmax = vrange[1], cmap = 'hot')
                    # print("max ", qua," = ", q.max())
                    dqx = abs(q[:,2:]/(q[:,1:-1]+1e-7)+q[:,:-2]/(q[:,1:-1]+1e-7)-2.*q[:,1:-1]/(q[:,1:-1]+1e-7))
                    dqy = abs(q[2:,:]/(q[1:-1,:]+1e-7)+q[:-2,:]/(q[1:-1,:]+1e-7)-2.*q[1:-1,:]/(q[1:-1,:]+1e-7))
                    # print("max ddq_y = ", minimum(dqx[1:-1,:],dqy[:,1:-1]).max())
                # print(q.min(), q.max())
                # eps = sqrt(((q[1:,:]-q[:-1,:])**2/(q[1:,:]+q[:-1,:])**2).max()+((q[:,1:]-q[:,:-1])**2/(q[:,1:]+q[:,:-1])**2).max())
                # print("max eps = ", eps)
                    
                    if levels[k]>1:
                        rlist.append(r)
                        plist.append(q)
                        if ifrhotracer:
                            if iflinear:
                                r01 = data['r0'][k,kzslice1, :, :]
                                r02 = data['r0'][k,kzslice2, :, :]
                                r0 = (zslice-z[kzslice1]) * (r02-r01) / (z[kzslice2]-z[kzslice1])+r01
                            else:
                                r0  = data['r0'][k,kzslice, :, :]
                            r0list.append(r0)
                if qua == 'entropy':
                    press1 = data['press'][k,kzslice1, :, :]
                    rho1 = data['rho'][k,kzslice1, :, :]
                    r01 = data['r0'][k,kzslice1, :, :]
                    press2 = data['press'][k,kzslice2, :, :]
                    rho2 = data['rho'][k,kzslice2, :, :]
                    r02 = data['r0'][k,kzslice2, :, :]
                    q1 = log10(press1) - gad * log10(rho1)
                    q2 = log10(press2) - gad * log10(rho2)
                    q = (zslice-z[kzslice1]) * (q2-q1) / (z[kzslice2]-z[kzslice1])+q1                     
                    pc = ax.pcolormesh(x, y, q, vmin=vrange[0], vmax=vrange[1])
                    
                if (qua == 'bernoulli') or (qua == 'akin') or (qua == 'mach') or (qua == 'ecc'):
                    y2, x2 = meshgrid(y,x, indexing='ij')
                    r2 = sqrt(x2**2+y2**2+zslice**2)[:,:]
                    if iflinear:
                        press1 = data['press'][k,kzslice1, :, :]
                        rho1 = data['rho'][k,kzslice1, :, :]
                        vx1 = data['vel1'][k,kzslice1, :, :]
                        vy1 = data['vel2'][k,kzslice1, :, :] 
                        vz1 = data['vel3'][k,kzslice1, :, :]
                        r01 = data['r0'][k,kzslice1, :, :]
                        press2 = data['press'][k,kzslice2, :, :]
                        rho2 = data['rho'][k,kzslice2, :, :]
                        vx2 = data['vel1'][k,kzslice2, :, :]
                        vy2 = data['vel2'][k,kzslice2, :, :] 
                        vz2 = data['vel3'][k,kzslice2, :, :]
                        r02 = data['r0'][k,kzslice2, :, :]
                        # if (qua=='akin'):
                        #    q1 = addmass / (2.*addmass/r2 - (vx1**2+vy1**2+vz1**2))
                        #    q2 = addmass / (2.*addmass/r2 - (vx2**2+vy2**2+vz2**2))
                        #    r0 = (zslice-z[kzslice1]) * (r02-r01) / (z[kzslice2]-z[kzslice1])+r01
                        # else:
                        # Bernoulli parameter
                        if qua=='bernoulli' or qua=='akin':
                            q1 = (vx1**2+vy1**2+vz1**2)/2. + gad / (gad-1.) * press1/rho1 * 0.  - addmass/r2
                            q2 = (vx2**2+vy2**2+vz2**2)/2. + gad / (gad-1.) * press2/rho2 * 0.  - addmass/r2
                        elif qua=='mach':
                            q1 = sqrt((vx1**2+vy1**2+vz1**2)*rho1/gad / press1)
                            q2 = sqrt((vx2**2+vy2**2+vz2**2)*rho2/gad / press2)
                        elif qua=='ecc':
                            vnr1 = (vx1 * x2 + vy1 * y2 + vz1 * zslice) / sqrt(r2*addmass) # normalized radial velocity 
                            vnsq1 = (vx1**2 + vy1**2 + vz1**2) * r2 / addmass # normalized velocity squared
                            q1 = sqrt((vnsq1 - 1.0)**2 + vnr1**2 * (2.-vnsq1)) # norm of eccentricity vector
                            vnr2 = (vx2 * x2 + vy2 * y2 + vz2 * zslice) / sqrt(r2*addmass) # normalized radial velocity 
                            vnsq2 = (vx2**2 + vy2**2 + vz2**2) * r2 / addmass # normalized velocity squared
                            q2 = sqrt((vnsq2 - 1.0)**2 + vnr2**2 * (2.-vnsq2)) # norm of eccentricity vector
                        else:
                            ii = input("desired quantity is "+qua)
                        q = (zslice-z[kzslice1]) * (q2-q1) / (z[kzslice2]-z[kzslice1])+q1              
                            
                        rho =  (zslice-z[kzslice1]) * (rho2-rho1) / (z[kzslice2]-z[kzslice1])+rho1
                        press =  (zslice-z[kzslice1]) * (press2-press1) / (z[kzslice2]-z[kzslice1])+press1
                        r0 = (zslice-z[kzslice1]) * (r02-r01) / (z[kzslice2]-z[kzslice1])+r01
                        vx = (zslice-z[kzslice1]) * (vx2-vx1) / (z[kzslice2]-z[kzslice1])+vx1
                        vy = (zslice-z[kzslice1]) * (vy2-vy1) / (z[kzslice2]-z[kzslice1])+vy1
                        vz = (zslice-z[kzslice1]) * (vz2-vz1) / (z[kzslice2]-z[kzslice1])+vz1                        
                    else:                   
                        press = data['press'][k,kzslice, :, :]
                        rho = data['rho'][k,kzslice, :, :]
                        vx = data['vel1'][k,kzslice, :, :]
                        vy = data['vel2'][k,kzslice, :, :] 
                        vz = data['vel3'][k,kzslice, :, :]
                        r0 = data['r0'][k,kzslice, :, :]
                        if qua=='bernoulli':
                            q = (vx**2+vy**2+vz**2)/2. + gad / (gad-1.) * press/rho  - addmass/r2
                        elif qua=='mach':
                            q = sqrt((vx**2+vy**2+vz**2)*rho/gad / press)
                            
                    if 'phi' in data.keys() and qua=='bernoulli':
                        phi = data['phi'][k,kzslice, :, :]
                        q += phi
                    if qua == 'akin':
                        q = -addmass/2./q # semimajor axis
                        
                    if iflog:
                        pc = pcolormesh(x, y, log10(q), vmin = log10(vrange[0]), vmax = log10(vrange[1]), cmap='hot')
                    else:
                        pc = pcolormesh(x, y, q, vmin = vrange[0], vmax = vrange[1])
                        
                    if qua=='bernoulli':
                        contour(x,y, q, colors='w', levels = [0.])
                        contour(x,y, rho, colors='r', levels = [0.01])
                        egrav += (addmass / r2 * rho * r0).sum()
                        ekin += (rho * r0 * (vx**2+vy**2+vz**2)/2.).sum()
                        eth += gad / (gad-1.) * (press * r0).sum()
                        mass += (rho * r0).sum()
                        vxav += (rho * vx).sum()
                        vyav += (rho * vy).sum()
                    elif qua=='akin':
                        contour(x,y, q-r2, colors='w', levels = [0.])
                    elif qua=='mach' or qua=='ecc' or qua=='entropy':
                        contour(x,y, r0, colors='w', levels = [0., 0.25, 0.5, 0.999])    
                    # print("max ", qua," = ", b.max())
                    # print("min ", qua," = ", b.min())
                    if qua=='akin':
                        wbound = (r0>r0lim) * (q > 0.)
                        if wbound.sum()>0:
                            minakin = minimum(minakin, q[wbound].min())
                            
                    if qua=='ecc':
                        # print(q1.min(), q2.min())
                        # if (q.min()< 0.):
                            # print(z[kzslice1], "<", zslice, "<", z[kzslice2])
                            # ii = input('Q')
                        # we need 3D-quantities:
                        z3, y3, x3 = meshgrid(z, y, x, indexing='ij')
                        r3 = sqrt(z3**2+y3**2+x3**2)
                        vx = data['vel1'][k,:,:,:] ; vy = data['vel2'][k,:,:,:] ; vz = data['vel3'][k,:,:,:]
                        rho = data['rho'][k,:,:,:] ; r0 = data['r0'][k,:,:,:]
                        vnr3 = (vx * x3 + vy * y3 + vz * z3) / sqrt(r3*addmass) # normalized radial velocity 
                        vnsq3 = (vx**2 + vy**2 + vz**2) * r3 / addmass # normalized velocity squared
                        ecc = sqrt((vnsq3 - 1.0)**2 + vnr3**2 * (2.-vnsq3)) # norm of eccentricity vector
                        # print("max e = ", ecc.max())
                        discmass += ((rho * r0)[(r0 > r0cutoff) * (r2 < radcutoff)]).sum() * dx * dy * dz
                        discecc += ((rho * r0 * ecc)[(r0 > r0cutoff) * (r2 < radcutoff)]).sum() * dx * dy * dz
                        discdisp += ((rho * r0 * ecc**2)[(r0 > r0cutoff) * (r2 < radcutoff)]).sum() * dx * dy * dz
                        # distrbution:
                        for qecc in arange(necbins):
                            w = (ecc >= ecbins[qecc]) & (ecc < ecbins[qecc+1])
                            if w.sum() > 0:
                                mecbins[qecc] += ((rho*r0)[w]).sum() * dx * dy * dz
                    
                if qua == 'v':
                    vx = data['vel1'][k,kzslice, :, :]
                    vy = data['vel2'][k,kzslice, :, :]
                    
                    # vxstar = vx[abs(x-xstar).argmin(), abs(y-ystar).argmin()]
                    # vystar = vy[abs(x-xstar).argmin(), abs(y-ystar).argmin()]
                    rstar = sqrt(xstar**2+ystar**2)
                    
                    vphistar = sqrt(2.*addmass*rper)/rstar
                    vrstar = sqrt(2.*addmass/rstar-vphistar**2)
                    if data['Time']<t0:
                        vrstar *= -1.
                    vxstar = vrstar * xstar/rstar - vphistar * ystar/rstar
                    vystar = vrstar * ystar/rstar + vphistar * xstar/rstar
                    # print("vstar = ", vxstar, vystar)
                    vx -= vxstar
                    vy -= vystar
                    
                    pc = ax.pcolormesh(x, y, sqrt(vx**2+vy**2), vmin = vrange[0], vmax = vrange[1])
                    alias = 1
                    streamplot(x[::alias], y[::alias], vx[::alias, ::alias], vy[::alias, ::alias], color = 'w', density = maximum(2.**(-2+minlev-double(levels[k])), 0.1))
                if (qua == 'db') or (qua == 'b'):
                    Bx1 = data['Bcc1'][k,kzslice1, :, :]
                    By1 = data['Bcc2'][k,kzslice1, :, :]
                    Bz1 = data['Bcc3'][k,kzslice1, :, :]
                    rho1 = data['rho'][k,kzslice1, :, :]
                    Bx2 = data['Bcc1'][k,kzslice2, :, :]
                    By2 = data['Bcc2'][k,kzslice2, :, :]
                    Bz2 = data['Bcc3'][k,kzslice2, :, :]
                    rho2 = data['rho'][k,kzslice2, :, :]
                    rho = (zslice-z[kzslice1]) * (rho2-rho1) / (z[kzslice2]-z[kzslice1])+rho1
                    Bx = (zslice-z[kzslice1]) * (Bx2-Bx1) / (z[kzslice2]-z[kzslice1])+Bx1
                    By = (zslice-z[kzslice1]) * (By2-By1) / (z[kzslice2]-z[kzslice1])+By1
                    Bz = (zslice-z[kzslice1]) * (Bz2-Bz1) / (z[kzslice2]-z[kzslice1])+Bz1
                    #    x2, y2 = meshgrid(x,y)
                    #                    b = log10(sqrt(Bx**2+By**2))
                    
                if qua == 'b':
                    pc = ax.pcolormesh(x, y, Bz, vmin = vrange[0], vmax = vrange[1])
                    alias = 1
                    streamplot(x[::alias], y[::alias], Bx[::alias, ::alias], By[::alias, ::alias], color = 'w', density = maximum(2.**(-2+minlev-double(levels[k])), 0.1))
                    phiBz += maximum(Bz,0.).sum() * dx * dy 
                    
                if qua == 'db':
                    dbx = (Bx[:,1:]-Bx[:,:-1])/dx
                    dby = (By[1:,:]-By[:-1,:])/dy 
                    dbz = (Bz2-Bz1)/dz
                    
                    db = (dbx[:1,:]+dbx[:-1,:])/2. + (dby[:,:-1]+dby[:,1:])/2. + (dbz[1:,1:]+dbz[1:,:-1]+dbz[:-1,1:]+dbz[:-1,:-1])/4.
                    
                    # dv = (x[1]-x[0]) * (y[1]-y[0]) * (z[1]-z[0])
                    # EB += (Bx**2 + By**2 +Bz**2)/2. * dv
                    # bphi = (By * x2 - Bx * y2) / sqrt(x2**2+y2**2)
                     # if (b.max() > vrange[0]) and (b.min() < vrange[1]):
                        # pc = pcolormesh(x, y, log10(sqrt(Bx**2+By**2)), vmin = vrange[0], vmax = vrange[1])
                    if iflog:
                        pc = ax.pcolormesh(x, y, log10(abs(db)), vmin = log10(vrange[0]), vmax = log10(vrange[1]))
                    else:
                        pc = ax.pcolormesh(x, y, db, vmin = (vrange[0]), vmax = (vrange[1]))
                    Bma = ma.masked_array((sqrt(Bx**2+By**2)), mask= isnan(Bx+By))
                    # if abs(db).max() > 1e-5:
                    #     print(qua," = ", db.min(), (db).max())
                    contour(x,y, Bz, colors='w', levels = [-10., -8., -6., -4.])
                    alias = 1
                    # streamplot(x[::alias], y[::alias], Bx[::alias, ::alias], By[::alias, ::alias], color = 'w', density = maximum(2.**(-2+minlev-double(levels[k])), 0.1)) # , cmap = 'Greys_r')
                    # phiBz += maximum(Bz,0.).sum() * dx * dy 

                if (qua == 'Bcc3') or (qua == 'Bcc1') or (qua == 'Bcc2') or (qua == 'vel1') or (qua == 'vel2') or (qua == 'vel3'):
                    # print(qua+" = ", data[qua][k,:,:,:].min(), '...', data[qua][k,:,:,:].max(), ';   level ', levels[k])
                    if iflinear: # set this up for the other quantities, too!!!
                        q1 = data[qua][k,kzslice1,:,:]
                        q2 = data[qua][k,kzslice2,:,:]
                        v = (zslice-z[kzslice1]) * (q2-q1) / (z[kzslice2]-z[kzslice1])+q1
                        r01 = data['r0'][k,kzslice1,:,:]
                        r02 = data['r0'][k,kzslice2,:,:]
                        r0 = (zslice-z[kzslice1]) * (r02-r01) / (z[kzslice2]-z[kzslice1]) + r01
                    else:    
                        v = data[qua][k,kzslice, :, :]
                        
                    # print(v.min(), v.max())
                    epsv = sqrt(((v[1:,:]-v[:-1,:])**2/(v[1:,:]+v[:-1,:])**2).max()+((v[:,1:]-v[:,:-1])**2/(v[:,1:]+v[:,:-1])**2).max())
                    # print("max eps = ", epsv)
                    if qua == 'Bcc3':
                        dx = x[1]-x[0] ; dy = y[1]-y[0]
                        if phirad is not None:
                            y2, x2 = meshgrid(y,x, indexing='ij')
                            r2 = sqrt(x2**2+y2**2+zslice**2)[:,:]
                            phiBz += maximum(v*(r2 < phirad)  * (r0 > 0.5),0.).sum() * dx * dy 
                        else:
                            phiBz += maximum(v  * (r0 > 0.5),0.).sum() * dx * dy 
                    if qua == 'vel3':
                        v = v * sqrt(r / addmass)
                        cmap = 'viridis'
                    else:
                        cmap = 'jet'
                    if vrange is None:
                        vmin = quantile(data[qua],0.01)  ; vmax = quantile(data[qua], 0.99)
                        pc = ax.pcolormesh(x, y, v, vmin=vmin, vmax=vmax)
                    else:
                        pc = ax.pcolormesh(x, y, v, vmin=vrange[0], vmax=vrange[1])
                    if (qua == 'vel3') or (qua == 'Bcc3'):
                        if iflinear: # set this up for the other quantities, too!!!
                            r01 = data['r0'][k,kzslice1,:,:]
                            r02 = data['r0'][k,kzslice2,:,:]
                            r0 = (zslice-z[kzslice1]) * (r02-r01) / (z[kzslice2]-z[kzslice1])+r01
                        else:    
                            r0 = data['r0'][k,kzslice, :, :]
                        # contour(x,y, r0, colors='w', levels = [0.01,0.1])
                        w0 = r0 > 0.5
                        if w0.sum() > 0:
                            vdisp += v[w0].std()**2 * double(w0.sum())
                        vctr += double(w0.sum())
                if (qua == 'r0') or (qua == 'phi'):
                    if iflinear: # set this up for the other quantities, too!!!
                        q1 = data[qua][k,kzslice1,:,:]
                        q2 = data[qua][k,kzslice2,:,:]
                        q = (zslice-z[kzslice1]) * (q2-q1) / (z[kzslice2]-z[kzslice1])+q1
                    else:    
                        q = data[qua][k,kzslice, :, :]
                    pc = ax.pcolormesh(x, y, q, vmin=vrange[0], vmax=vrange[1])
                if domainnet:
                    ax.plot([x.min(), x.max()], [y.min(), y.min()], 'g:')
                    ax.plot([x.min(), x.max()], [y.max(), y.max()], 'g:')
                    ax.plot([x.min(), x.min()], [y.min(), y.max()], 'g:')
                    ax.plot([x.max(), x.max()], [y.min(), y.max()], 'g:')
                if usebarycenter:
                    barycenter[0] += (q*x).sum()
                    barycenter[1] += (q*y).sum()
                    barycenter_norm += q.sum()

                if xmin is None:
                    xmin = x.min()
                else:
                    xmin = minimum(xmin, x.min())
                if xmax is None:
                    xmax = x.max()
                else:
                    xmax = maximum(xmax, x.max())
                if ymin is None:
                    ymin = y.min()
                else:
                    ymin = minimum(ymin, y.min())
                if ymax is None:
                    ymax = y.max()
                else:
                    ymax = maximum(ymax, y.max())
                       
    if ifcbar:
        cax = subplot(gs[1])
        cb = colorbar(mappable=pc, cax=cax)
        if qua == 'Bcc3' or qua == 'b':
            cb.set_label(r'$B_z$')
        elif qua=='mach':
            if iflog:
                cb.set_label(r'$\log_{10}{\cal M}$')
            else:
                cb.set_label(r'${\cal M}$')
        elif qua == 'rho':
            cb.set_label(r'$\log_{10}\rho$')
        elif qua == 'vel3':
            cb.set_label(r'$v_z / v_{\rm K}$')
        elif qua == 'beta':
            cb.set_label(r'$\log_{10}\beta_{\rm m}$')
        elif qua == 'entropy':
            cb.set_label(r'$\log_{10}P/\rho^\gamma$')
        elif qua == 'akin':
            if iflog:
                cb.set_label(r'$\log_{10}a$')
            else:
                cb.set_label(r'$a$')
        elif qua == 'ecc': 
            cb.set_label(r'$e$')
        else:
            cb.set_label(r'$q$')

    if (qua == 'bernoulli'):
        print('Vx, Vy = ', vxav/mass, vyav/mass)
        print('compare to ', vxstar, vystar)
        print('egrav = ', egrav / mass, '; compare to ', addmass/sqrt(xstar**2+ystar**2))
        print('ekin = ', ekin / mass)
        print('eth = ', eth / mass)
        print('Etot = ', (-egrav+ekin+eth)/mass)
        
    if qua=='akin':
        print('min(akin) = ', minakin)
    
    if qua=='beta':
        print('min(beta) = ', minbeta)
    
    if ifplotorbit:
        nphi = 1000
        phi0 = 0. # arccos(1.-2. * rper/rzero)
        phitmp = (arange(nphi)+0.5)/double(nphi) * 2.*pi
        rtmp = 2. * rper / (1.-cos(phitmp+phi0))
        ax.plot(rtmp * cos(phitmp), rtmp * sin(phitmp), 'w:')
        # plot(rtmp*0.+rzero, rzero * (phitmp-pi), 'w:')
        ytmp = arange(1000)
        # plot(rzero - ytmp * sqrt((rzero-rper)/rper), ytmp, 'w:')
        ax.plot([xstar], [ystar], 'kx')
        ax.plot([xstar, xstar+dxstar*100.], [ystar, ystar+dystar*100.], 'k-')
    if usebarycenter:
        xstar = barycenter[0] / barycenter_norm
        ystar = barycenter[1] / barycenter_norm
        print("barycenter position: ", xstar, ', ', ystar)
    #  plot([xstar,xstar+vxstar*100.], [ystar,ystar+vystar*100.], 'k-')
    
    ax.set_xlabel(r'$X$, $R_\odot$')  ;  ax.set_ylabel(r'$Y$, $R_\odot$')
   
    if xrange is not None:
        xmin = maximum(xmin, xrange[0])            
        xmax = minimum(xmax, xrange[1])            
    if starwindow:
        xmin = xstar-starwindowsize
        xmax = xstar+starwindowsize
            
    ax.set_xlim(xmin, xmax)
    if yrange is not None:
        ymin = maximum(ymin, yrange[0])            
        ymax = minimum(ymax, yrange[1])                    
    if starwindow:
        ymin = ystar-starwindowsize
        ymax = ystar+starwindowsize

    ax.set_ylim(ymin, ymax)

    if addtitle is not None:
        ax.set_title(r'$t = '+str(round((data['Time']+tcor)*tscale/24.,2))+'$d') # +', '+'z = '+str(zslice))
    # show()
    
    if ifcbar:
        fig.set_size_inches(5.*figscale,4. * (ymax-ymin)/(xmax-xmin)*figscale)
        # fig.set_size_inches(7.,6. * (ymax-ymin)/(xmax-xmin))
    else:
        fig.set_size_inches(5.*figscale,4.5 * (ymax-ymin)/(xmax-xmin)*figscale)
    #         fig.set_size_inches(5.5,6. * (ymax-ymin)/(xmax-xmin))
    
    # ax.axis('equal')
    ax.set_aspect('equal', 'box')
    fig.tight_layout()
    
    # title(r'z = '+str(zslice))
    savefig(dir+'/arawXY'+'{:05d}'.format(nfile)+modifier+'.png', DPI=1000)
    # close('all')

    print("dxmin = ", dxmin)
    
    if ifprofile :
        
        lines = loadtxt('emden1.5.dat')
        r1 = lines[:,1]
        rho1 = lines[:,2]
        # plot(lines[:,1], lines[:,2])        
        
        rscale = 10.
        clf()
        ctr = 0
        plistmax = 0.
        for rr in rlist:
            plot(rr, plist[ctr], 'k.')
            plistmax = max(plistmax, plist[ctr].max())
            ctr+=1
        rcutoff = 10. ; drscale=2.5
        rtmp = arange(199)/double(198) * (10.*rscale)
        # plot(rtmp, plistmax / (1.+(rtmp/rscale)**2/3.)**3, 'b-')
        plot(rtmp, plistmax *(1.+(rtmp/rscale)**2/3.)**(-2.5), 'b-')
        plot(r1*rscale, rho1*plistmax/rho1.max(), 'g')
        xscale('log')   
        yscale('log')
        # xlim(5., 7.) 
        # ylim(0.,plistmax)
        xlabel(r'$R$')  ; ylabel(r'$P$')
        savefig('rhorad.png')
    
    if (qua == 'Bcc3') or (qua == 'b'):
        return (data['Time'] + tcor) * tscale / 24., phiBz
    if qua == 'vel3':
        # vdisp = sqrt(vdisp / vctr)
        return data['Time'], sqrt(vdisp / vctr) # vertical velocity dispersion over the r0>0.5 points
    if ifmass:
        # print(masses)
        print("M* = ", asarray(masses).sum(), asarray(masses_raw).sum())
    
    if qua == 'bernoulli':
        return data['Time'], egrav/mass, ekin/mass
    
    if qua == 'ecc':
        if necbins is not None:
            
            clf()
            fig = figure()
            errorbar((ecbins[1:]+ecbins[:-1])/2., mecbins/decc, fmt = '.', xerr = (ecbins[1:]-ecbins[:-1])/2.)
            yscale('log')
            xlabel(r'$e$') ; ylabel(r'${\rm d} M / {\rm d}e$')
            ylim(mecbins[mecbins>0.].min()/decc, mecbins.max()*1.5/decc)
            fig.set_size_inches(5., 4.)
            show()
            return data['Time'], discecc/discmass, sqrt(discdisp/discmass - (discecc/discmass)**2), ecbins, mecbins/decc
        else:
            return data['Time'], discecc/discmass, sqrt(discdisp/discmass - (discecc/discmass)**2)
   

    ###########  maps with regular grids

def multimaps(narr, ddir = 'tintoD3_high600_zoomin', xrange = [-500,500], yrange = [-500,500], zrange = [-100.,100.], nx = 64, ny = 64, vrange = None, figscale=1., addtitle=None, tcor = 0., ifplotorbit = True, qua = 'Bcc3'):
    '''
    plots a map for some quantity averaged over multiple frames: mean and dispersion
    '''
    
    xreg = (xrange[1]-xrange[0]) * arange(nx)/double(nx) + xrange[0]
    yreg = (yrange[1]-yrange[0]) * arange(ny)/double(ny) + yrange[0]
    
    xreg2, yreg2 = meshgrid(xreg, yreg, indexing = 'ij')

    zmin = zrange[0] ; zmax = zrange[1]
    # z range is only used for averaging

    qmean = zeros([nx, ny]) ;  qstd = zeros([nx, ny])
    
    nnarr = size(narr)
    nfiles = 0
    
    for kfile in arange(nnarr):
        filename = ddir+'/from_array.prim.'+'{:05d}'.format(kfile)+'.athdf'
        if exists(filename):
            nfiles += 1 # the actual number of files
            data = athena_read.athdf(filename, quantities = [qua], raw = True) 
            
            levels = data['Levels']
            nlevels = size(levels)    
            
            for k in arange(nlevels):
                x = data['x1v'][k,:] 
                y = data['x2v'][k,:] 
                z = data['x3v'][k,:] 
                dz = z[1]-z[0] ; dx = x[1] - x[0] ; dy = y[1] - y[0]
                
                
                if (z.max() >= (zmin-dz/2.))*(z.min() <= (zmax+dz/2.)):
                    w = (xreg2 >= (x.min()-dx*0.)) & (xreg2 <= (x.max()+dx*1.)) &  (yreg2 >= (y.min()-dy*0.)) & (yreg2 <= (y.max()+dy*1.))
                    if w.sum() > 0:
                        x2, y2 = meshgrid(x, y, indexing = 'ij')
                        q = squeeze(data[qua][k,:,:,:])
                        qxy =  transpose(trapezoid(q[(z>=zmin)*(z<=zmax)], axis = 0, dx = dz))
                        q2xy =  transpose(trapezoid(q[(z>=zmin)*(z<=zmax)]**2, axis = 0, dx = dz))
                    
                        qmean[w] += griddata((x2.flatten(), y2.flatten()), qxy.flatten(), (xreg2[w], yreg2[w]), method = 'nearest', fill_value = 0.)
                        qstd[w] += griddata((x2.flatten(), y2.flatten()), q2xy.flatten(), (xreg2[w], yreg2[w]), method = 'nearest', fill_value = 0.)
                    
    qmean /= double(nfiles) * (zmax-zmin)
    qstd /= double(nfiles) * (zmax-zmin)
    
    qstd -= qmean**2

    if vrange is None:
        vrange = [sqrt(qstd[qstd>0.].min()), sqrt(qstd.max())]
        print(vrange)
    
    clf()
    fig = figure()
    pc = pcolormesh(xreg2, yreg2, log10(abs(qmean)), cmap = 'hot', vmin = log10(vrange[0]), vmax = log10(vrange[1]))
    cb = colorbar(pc)
    cb.set_label(r'$B_z$')
    xlabel(r'$X$, R$_\odot$') ; ylabel(r'$Y$, R$_\odot$') 
    fig.set_size_inches(10. * figscale, 9. * (yrange[1]-yrange[0])/(xrange[1]-xrange[0])*figscale)
    show()
    clf()
    fig = figure()
    pc = pcolormesh(xreg2, yreg2, 0.5*log10(qstd), cmap = 'hot', vmin = log10(vrange[0]), vmax = log10(vrange[1]))
    cb = colorbar(pc)
    cb.set_label(r'$\Delta B_z$')
    xlabel(r'$X$, R$_\odot$') ; ylabel(r'$Y$, R$_\odot$') 
    fig.set_size_inches(10. * figscale, 9. * (yrange[1]-yrange[0])/(xrange[1]-xrange[0])*figscale)
    show()
    
    
    
def eqmaps(nfile, maxlev = 10, minlev = 0, dir = 'tintoD3_high600', xrange = None, yrange = None, nx = 64, ny = 64, vrange = None, figscale=1., addtitle=None, tcor = 0., ifplotorbit = True, tracercut = 0.1):
    '''
    plots vertical optical depths and effective temperatures
    '''
    
    filename = dir+'/from_array.prim.'+'{:05d}'.format(nfile)+'.athdf'
    
    data = athena_read.athdf(filename, quantities = ['rho', 'press', 'r0'], raw = True) # self-gravity assumed to be off
    
    xreg = (xrange[1]-xrange[0]) * arange(nx)/double(nx) + xrange[0]
    yreg = (yrange[1]-yrange[0]) * arange(ny)/double(ny) + yrange[0]
    
    xreg2, yreg2 = meshgrid(xreg, yreg, indexing = 'ij')
    
    sigma = zeros([nx, ny])
    pie = zeros([nx, ny])
    npoints = zeros([nx, ny])
    
    i0 = zeros([nx, ny])   ;   i2 = zeros([nx, ny])
    
    levels = data['Levels']
    
    nlevels = size(levels)    
    
    clf()
    xpierce = -100. ; ypierce = 100. ; dxpierce = (xrange[1]-xrange[0]) /double(nx)
    
    for k in arange(nlevels):
        if (levels[k]>=minlev) * (levels[k]<=maxlev):
            x = data['x1v'][k,:] 
            y = data['x2v'][k,:] 
            z = data['x3v'][k,:] 
            dz = z[1]-z[0] ; dx = x[1] - x[0] ; dy = y[1] - y[0]
            
            r0 = squeeze(data['r0'][k,:,:,:])
            
            w = (xreg2 >= (x.min()-dx*1.)) & (xreg2 <= (x.max()+dx*1.)) &  (yreg2 >= (y.min()-dy*1.)) & (yreg2 <= (y.max()+dy*1.))
            
            if w.sum() > 0:
                x2, y2 = meshgrid(x, y, indexing = 'ij')
                z3, y3, x3 = meshgrid(z, y, x, indexing = 'ij')
                rho = squeeze(data['rho'][k,:,:,:])
                press = squeeze(data['press'][k,:,:,:])
                betarad1 = 1.-pbetafun(b.Fbeta_press(rho, press, betacoeff))
                ## exp(-5.31771 + 4.*log(press/rho/(gad-1.)) - log(press/(gad-1.)))
                # print("1-beta = ",betarad1.min(), "..", betarad1.max())
                # ii = input("be")
                r0 = squeeze(data['r0'][k,:,:,:])
                rho_xy =  transpose(trapezoid(rho*r0, axis = 0, dx = dz))
                # print(shape(rho_xy))
                press_xy = transpose((press*r0).sum(axis = 0) * dz)
                
                i0k = transpose( (squeeze(data['press'][k,:,:,:]) / (gad-1.) * betarad1* r0 ).sum(axis=0)) * dz
                i2k = transpose( (squeeze(data['press'][k,:,:,:]) * z3**2 / (gad-1.) * betarad1 * r0 ).sum(axis=0)) * dz
                
                wshow = ((x3-xpierce)**2+(y3-ypierce)**2) <= dxpierce**2
                if wshow.sum() > 0:
                    plot(z3[wshow], (squeeze(data['press'][k,:,:,:]) / (gad-1.) * betarad1* r0)[wshow], 'b.')
                
                # print(z3.std(axis=0))
                # ii = input()
                
                sigma[w] += griddata((x2.flatten(), y2.flatten()), rho_xy.flatten(), (xreg2[w], yreg2[w]), method = 'nearest', fill_value = 0.)
                pie[w] += griddata((x2.flatten(), y2.flatten()), press_xy.flatten(), (xreg2[w], yreg2[w]), method = 'nearest', fill_value = 0.)
                i0[w] += griddata((x2.flatten(), y2.flatten()), i0k.flatten(), (xreg2[w], yreg2[w]), method = 'nearest', fill_value = 0.)
                i2[w] += griddata((x2.flatten(), y2.flatten()), i2k.flatten(), (xreg2[w], yreg2[w]), method = 'nearest', fill_value = 0.)
                npoints[w] += 1
                                 
                     
    sigma[npoints > 0] = sigma[npoints > 0] /  npoints[npoints>0]
    
    umax = copy(i0) * 0.  ;  hest = copy(i0) * 0. ; betarad1 = copy(i0) * 0.
    # umax[npoints>0] = 0.75/sqrt(5.) * sqrt(i0[npoints>0]/i2[npoints>0]) * i0[npoints>0] /npoints[npoints>0]
    hest[npoints>0] = sqrt(5.*i2[npoints>0]/i0[npoints>0])
    umax[npoints>0] = 0.75 * i0[npoints>0] / hest[npoints>0]
    
    hestpierce = griddata((xreg2.flatten(), yreg2.flatten()), hest.flatten(), (xpierce, ypierce))
    umaxpierce = griddata((xreg2.flatten(), yreg2.flatten()), umax.flatten(), (xpierce, ypierce))
    print ("hestpierce = ", hestpierce)
    nztmp = 100
    ztmp = arange(nztmp) / double(nztmp) * hestpierce
        
    plot(ztmp, umaxpierce * (1.-ztmp**2/hestpierce**2), 'r')
        
    ylim(umaxpierce*1e-5, umaxpierce*10.)
    xlabel(r'$z$, $R_\odot$') ;     ylabel(r'$u_{\rm rad, *}$, code units')
    yscale('log')
    show()
    ii = input("pierce")
    
    # 1-beta in the assumption that beta << 1
    betarad1[npoints > 0] = exp(-40.9253 + 4.*log(pie[npoints > 0]/sigma[npoints > 0]) - log(umax[npoints > 0]))
    # exp(36.7708 - 2.*log(umax[npoints>0])+log(pie[npoints>0]/sigma[npoints>0])) # 2.**2.5/3**4 (m/k)**4 * sigmaSB / c * u^3 / rho
    # u = U/hest
    
    
    # ii = input("beta")
    
    # how to calculate the local flux and Teff?
    # Fvert = umax * c/ 3./tau 
    # code unit for radiation flux is Msun * (c/Rsun)^3 \simeq 1.58968e+32
    # need to find radiation beta
    
    tau = sigma * 1.4372e+11
    
    tau = ma.masked_array(tau, mask = (tau <= 1.))
    
    floc = 1.1061e21 * umax * betarad1 / sigma
    teff = 2.10157e6 * (umax * betarad1  / sigma)**0.25
    
    
    clf()
    fig = figure()
    pc = pcolormesh(xreg2, yreg2, log10(tau), cmap = 'hot')
    cb = colorbar(pc)
    cb.set_label(r'$\log_{10}\tau$')
    xlabel(r'$X$, R$_\odot$') ; ylabel(r'$Y$, R$_\odot$') 
    fig.set_size_inches(10. * figscale, 9. * (yrange[1]-yrange[0])/(xrange[1]-xrange[0])*figscale)
    show()
    clf()
    fig = figure()
    pc = pcolormesh(xreg2, yreg2, hest, cmap = 'hot')
    cb = colorbar(pc)
    cb.set_label(r'$H$, R$_\odot$')
    xlabel(r'$X$, R$_\odot$') ; ylabel(r'$Y$, R$_\odot$') 
    fig.set_size_inches(10. * figscale, 9. * (yrange[1]-yrange[0])/(xrange[1]-xrange[0])*figscale)
    show()
    clf()
    fig = figure()
    pc = pcolormesh(xreg2, yreg2, log10(umax), cmap = 'hot')
    cb = colorbar(pc)
    cb.set_label(r'$u_0$, code units')
    xlabel(r'$X$, R$_\odot$') ; ylabel(r'$Y$, R$_\odot$') 
    fig.set_size_inches(10. * figscale, 9. * (yrange[1]-yrange[0])/(xrange[1]-xrange[0])*figscale)
    show()
    clf()
    fig = figure()
    pc = pcolormesh(xreg2, yreg2, log10(betarad1), cmap = 'hot')
    cb = colorbar(pc)
    cb.set_label(r'$\log_{10}\left( 1- \beta \right)$')
    xlabel(r'$X$, R$_\odot$') ; ylabel(r'$Y$, R$_\odot$') 
    fig.set_size_inches(10. * figscale, 9. * (yrange[1]-yrange[0])/(xrange[1]-xrange[0])*figscale)
    show()
    clf()
    fig = figure()
    pc = pcolormesh(xreg2, yreg2, log10(teff), cmap = 'hot')
    cb = colorbar(pc)
    cb.set_label(r'$\log_{10}T_{\rm eff}$, K')
    xlabel(r'$X$, R$_\odot$') ; ylabel(r'$Y$, R$_\odot$') 
    fig.set_size_inches(10. * figscale, 9. * (yrange[1]-yrange[0])/(xrange[1]-xrange[0])*figscale)
    show()
    
    
# mass accretion rates:
            
def macc(nfile, ddir = 'tintoD3_high1', prefix = 'from_array.prim', r1 = 5.0, r2 = 500.0, nr = 11, tcor = 0.):
    
    filename = ddir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'
    print("reading ", filename)
    data = athena_read.athdf(filename, quantities = ['rho', 'vel1', 'vel2', 'vel3'], raw = True)
    rho = data['rho']
    vx = data['vel1'] ; vy = data['vel2']  ; vz = data['vel3']
    # x = data['x1v'] ; y = data['x2v']  ; z = data['x3v']

    # array of radii:
    brad = (r2/r1)**(arange(nr+1)/double(nr))*r1    
    brad_out = brad[1:] ;  brad_in = brad[:-1]
    brad_c = (brad_out+brad_in)/2. ; brad_s = (brad_out - brad_in)/2.
    mdotar = zeros(nr) ;     mdotar_in = zeros(nr) ;     mdotar_out = zeros(nr)
    npoints = zeros(nr)
    
    time = data['Time']+tcor
    
    levels = data['Levels']
    nlevels = size(levels)
        
    for q in arange(nr):
        for k in arange(nlevels):
            x = data['x1v'][k,:] 
            y = data['x2v'][k,:] 
            z = data['x3v'][k,:] 
            dx = data['x1f'][k,1]-data['x1f'][k,0]
            dy = data['x2f'][k,1]-data['x2f'][k,0]
            dz = data['x3f'][k,1]-data['x3f'][k,0]
            dv = dx * dy * dz
            x3, y3, z3 = meshgrid(x,y,z, indexing='ij')
            r = sqrt(x3**2+y3**2+z3**2)
        
            w = (r > brad_in[q]) * (r< brad_out[q])
            if w.sum() > 0.:
                rho = data['rho'][k,:,:,:]
                vx = data['vel1'][k,:,:,:]
                vy = data['vel2'][k,:,:,:]
                vz = data['vel3'][k,:,:,:]
                mdotar[q] += (rho * (vx * x3 + vy * y3 + vz * z3) / r)[w].sum() * 4. * pi * dv # we need a volume integral of rho v_r ; then, divide it by the thickness of the layer to get mdot
                mdotar_in[q] += (minimum(rho * (vx * x3 + vy * y3 + vz * z3) / r, 0.*r))[w].sum() * 4. * pi * dv
                mdotar_out[q] += (maximum(rho * (vx * x3 + vy * y3 + vz * z3) / r, 0.*r))[w].sum() * 4. * pi * dv
            npoints[q] += w.sum()
            
        if npoints[q]>0:
            mdotar[q] /= (brad_out - brad_in)[q]
            mdotar_in[q] /= (brad_out - brad_in)[q]
            mdotar_out[q] /= (brad_out - brad_in)[q]
            
    mdotar /= (tscale/8765.81) # converting to Msun/yr 
    mdotar_out /= (tscale/8765.81) # converting to Msun/yr 
    mdotar_in /= (tscale/8765.81) # converting to Msun/yr 
            
    clf()
    fig = figure()
    plot(brad_c, mdotar, 'k.')
    plot(brad_c, mdotar_in, 'rx')
    plot(brad_c, mdotar_out, 'bo')
    
    errorbar(brad_c, abs(mdotar), xerr = brad_s, fmt = 'ko', label=r'total $\dot{M}$')
    errorbar(brad_c, - mdotar_in, xerr = brad_s, fmt = 'rx', label=r'$v_r < 0$')
    errorbar(brad_c, mdotar_out, xerr = brad_s, fmt = 'bd', label=r'$v_r > 0$')
    xlabel(r'$R$, R$_\odot$', fontsize=14) ;  ylabel(r'$\dot{M}$, $M_\odot \, {\rm yr}^{-1}$', fontsize=14)
    
    legend()
    
    xscale('log') ;  yscale('log')
    fig.set_size_inches(10.,8.)
    show()
    
    # ASCII output:
    fout = open(filename+'_macc.dat', 'w')
    fout.write("# R Mdotin Mdotout \n")
    
    for q in arange(nr):
        fout.write(str(brad_c[q])+" "+str(mdotar_in[q])+" "+str(mdotar_out[q])+"\n")

    fout.flush()
    fout.close()
    
    return time, filename
       
def m2dplot(narr, ddir = 'tintoD3_loss', prefix = 'from_array.prim', r1 = 5.0, r2 = 500.0, nr = 11, tcor = 0.):
    
    massboost = 1e3
    
    nnarr = size(narr)
    
    minar = zeros([nr, nnarr])   ;  moutar = zeros([nr, nnarr])
    tar = zeros(nnarr)
    
    for k in arange(nnarr):
        tar[k], fname = macc(narr[k], ddir = ddir, prefix = prefix, r1 = r1, r2 = r2, nr = nr, tcor = tcor)
        lines =  loadtxt(fname+'_macc.dat')
        if k==0:
            r = lines[:,0]
        minar[:,k] = lines[:,1]/massboost   ;  moutar[:,k] = lines[:,2]/massboost
        
    msum = -(minar + moutar)
    msum = ma.masked_array(msum, mask = (msum <= 0.))
        
    vmin = msum.min()
    vmax = msum.max()
    
        
    clf()
    fig = figure(figsize=(18,10))
    gs = gridspec.GridSpec(1, 31) 
    ax0 = subplot(gs[0,:10])
    ax1 = subplot(gs[0,10:20])
    ax2 = subplot(gs[0,20:30])
    cbax = subplot(gs[0,-1])
    
    pc0 = ax0.pcolormesh(r, tar*tscale/24., log10(transpose(-minar)), vmin = log10(vmin), vmax = log10(vmax))
    pc1 = ax1.pcolormesh(r, tar*tscale/24., log10(transpose(moutar)), vmin = log10(vmin), vmax = log10(vmax))
    pc2 = ax2.pcolormesh(r, tar*tscale/24., log10(transpose(msum)), vmin = log10(vmin), vmax = log10(vmax))
    ax0.set_xscale('log') ;     ax1.set_xscale('log') ;     ax2.set_xscale('log')
    ax0.set_xlabel(r'$R$, $R_\odot$') ; ax1.set_xlabel(r'$R$, $R_\odot$') ; ax2.set_xlabel(r'$R$, $R_\odot$') 
    ax0.set_ylabel(r'$t$, d')
    ax1.get_yaxis().set_ticks([])  ;   ax2.get_yaxis().set_ticks([])
    cb = colorbar(pc0, cax = cbax)
    cb.set_label(r'$\log \dot{M}[M_\odot\, yr^{-1}]$')
    fig.set_size_inches(10.,5.)
    show()
    
    # infall rate decay check
    tnorm = tar*tscale/24.
    
    clf()
    plot(tnorm, tnorm**(-5./3.), 'r:')
    for kr in arange(nnarr):
        if r[kr] > 1000.:
            print("here")
            plot(tnorm, -minar[kr,:], 'k.')
            plot(tnorm, moutar[kr,:], 'gx')
            plot(tnorm, msum[kr,:], 'b+')
    xlabel(r'$t$, d') ;    ylabel(r'$\dot{M}[M_\odot\, yr^{-1}]$')
    xscale('log')  ; yscale('log')
    show()
        
def mplot(ddir = 'SGTDE1'):
    
    lines = loadtxt(ddir+'/mcurve.dat')
    t = lines[:,0]  ; m = lines[:,1]
    
    tmax = t[m.argmax()]
    mmax = m.max()
        
    rp = 100. ; r0 = 600.
    nu0 = arccos(2.*rp / r0 - 1.)
    t0 = sqrt(2.*rp**3) * tan(nu0/2.) * (1.+tan(nu0/2.)**2/3.)
    print(nu0)
        
    clf()
    fig = figure()
    # plot(t, mmax * (t/tmax)**(-5./3.), 'r-')
    plot(t, -m, 'k.')
    plot(t, m*0., 'g:')
    # plot([t0, t0], [0., m.max()*1.2], 'b:')
    # xscale('log') ; yscale('log')
    # ylim(abs(m).min(), m.max()*1.2)
    xlabel(r'$t$, $GM_{\rm BH}/c^3$')
    ylabel(r'$\dot{M}$, $M_\odot\, {\rm yr}^{-1}$')
    fig.set_size_inches(12.,4.)
    savefig(ddir+'/mcurve.png')

def macc_curve(narr, ddir = 'GD', r1 = 100., r2 = 200.):
    
    nnarr = size(narr)
    
    fout = open(ddir+'/mcurve.dat', 'w')
    
    for k in arange(nnarr):
        filename = ddir+'/pois.out1.'+'{:05d}'.format(narr[k])+'.athdf'
        if exists(filename):
            t, m = macc(narr[k], ddir = ddir, r1 = r1, r2 = r2)
            fout.write(str(t)+' '+str(m)+'\n')
            fout.flush()
        
    fout.close()
    
    mplot(ddir = ddir)    

def divB_curve(narr, ddir='tintoD3_omega2', prefix = 'from_array.b'):
    
    nnarr = size(narr)
    fout = open(ddir+'/dbcurve.dat', 'w')
    
    tar = zeros(nnarr) ; db = zeros(nnarr)
    
    for k in arange(nnarr):
        t, d = divB(narr[k], ddir = ddir, prefix = prefix)
        tar[k] = t ; db[k] = d
        fout.write(str(t)+' '+str(d)+'\n')
        fout.flush()
        
    fout.close()
        
    clf()
    plot(tar, db, 'k.')
    xlabel(r'$t$') ; ylabel(r'$\max \nabla \cdot \mathbf{B}$')
    savefig('dbcurve.png')
    

def divB(nfile, ddir='tintoD3_omega2', prefix = 'from_array.b', ifplot = False, vrange = [-10.,-6.], xrange = None, yrange = None, ghost = 2, minlevel = 0, zslice = 0.1, ifshowX = False, ifshowY = False):
    filename = ddir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'
    print("reading ", filename)
    data = athena_read.athdf(filename, quantities = ['B1', 'B2', 'B3'], raw = True)
    
    time = data['Time']

    levels = data['Levels']
    nlevels = size(levels)
    
    maxdiv = 0.
    maxbsq = 0.
        
    if xrange is None:
        xrange = [-200., 200.]
    
    if yrange is None:
        yrange = [-200., 200. ]
        
        
    if ifplot:
        clf()
        fig = figure()
        z = data['x3f'] ;  x = data['x1f'] ; y = data['x2f']
        print("z range  = ", z.min(), z.max())
        nz = size(z[0,:]) ; nx = size(x[0,:]) ; ny = size(y[0,:])
        # divB_XY = zeros([nlevels, nz-2-ghost*2])
        # divB_YZ = zeros([nlevels, nx-2-ghost*2])
        # divB_XZ = zeros([nlevels, ny-2-ghost*2])
    
    for k in arange(nlevels):
        x = data['x1f'][k,:] 
        dx = x[1]-x[0]
        bsq = data['B1'][k,:,:,:]**2+data['B2'][k,:,:,:]**2+data['B3'][k,:,:,:]**2
        maxbsq = maximum(maxbsq, bsq.max()/dx)
    
    for k in arange(nlevels):
        x = data['x1f'][k,:] 
        y = data['x2f'][k,:] 
        z = data['x3f'][k,:] 
        kzslice = abs(z[1:-1]-zslice).argmin()
        dx = x[1]-x[0]  ; dy = y[1]-y[0] ;  dz = z[1]-z[0]
    
        Bx = data['B1'][k,:,:,:] ; By = data['B2'][k,:,:,:] ; Bz = data['B3'][k,:,:,:]
        bsq = (Bx**2 + By**2 + Bz**2)[ghost:-ghost-1, ghost:-ghost-1, ghost:-ghost-1]
        # print(shape(Bx), shape(By), shape(Bz))
        divB = (Bx[:-1,:-1,1:]-Bx[:-1,:-1,:-1])/dx + (By[:-1,1:,:-1]-By[:-1,:-1,:-1])/dy + (Bz[1:,:-1,:-1]-Bz[:-1,:-1,:-1])/dz 
        if ghost>0:
            divB = divB[ghost:-ghost, ghost:-ghost, ghost:-ghost]
        maxdiv = maximum(maxdiv, abs(divB[:,:,:]).max())
        # maxbsq = maximum(maxbsq, bsq.max())
        
        if ifplot & (z[0]<=zslice) & (z[-1] >= zslice):
            # q = divB[kzslice,:,:]
            q = abs(divB[:,:,:]).max(axis=0) /sqrt(maxbsq)
            if (q.max() > 0.):
                if ghost>0:
                    pcolormesh(x[ghost:-1-ghost], y[ghost:-1-ghost], log10(q), vmin = vrange[0], vmax = vrange[1])
                else:
                    pcolormesh(x[1:-1], y[1:-1], log10(q), vmin = vrange[0], vmax = vrange[1])
            plot([x[0],x[-1]], [y[0], y[0]], 'g:')
            plot([x[0],x[-1]], [y[-1], y[-1]], 'g:')
            plot([x[0],x[0]], [y[0], y[-1]], 'g:')
            plot([x[-1],x[-1]], [y[0], y[-1]], 'g:')
            
        # distribution of divB in z:
        divB_XY[k,:] = divB.max(axis = -1).max(axis=-1)
        # distribution of divB in z:
        divB_YZ[k,:] = divB.max(axis = 0).max(axis=0)
        divB_XZ[k,:] = divB.max(axis = 0).max(axis=-1)
        
       
    if ifplot:
        colorbar()
        xlim(xrange[0], xrange[1])  ; ylim(yrange[0], yrange[1])
        xlabel(r'$X$, $R_\odot$')  ; ylabel(r'$Y$, $R_\odot$')
        title(r't = '+str(round(time,2)))
        fig.set_size_inches(12.,8.)
        savefig('divBmap.png')
    print(maxbsq)
    
    formatsequence = ['ko', 'ro', 'go', 'bo']
    if ifshowX:
        clf()
        x = data['x1f']
        for k in arange(nlevels):
            if divB_YZ[k,:].max() > 0.:
                if ghost <=0:
                    plot((x[k, 1:-1])[divB_YZ[k,:] > 0.], log10((divB_YZ[k,:])[divB_YZ[k,:] > 0.]), formatsequence[levels[k]-1])
                else:
                    plot((x[k, 1+ghost:-1-ghost])[divB_YZ[k,:] > 0.], log10((divB_YZ[k,:])[divB_YZ[k,:] > 0.]), formatsequence[levels[k]-1])
        ylim(-20,0)
        xlabel(r'$X$, $R_\odot$')  ; ylabel(r'$\log_{10}\max |\nabla \cdot B|_{XY}$')
        savefig('divBx.png')
    elif ifshowY:
        clf()
        y = data['x2f']
        for k in arange(nlevels):
            if divB_XZ[k,:].max() > 0.:
                if ghost <=0:
                    plot((y[k, 1:-1])[divB_XZ[k,:] > 0.], log10((divB_XZ[k,:])[divB_XZ[k,:] > 0.]), formatsequence[levels[k]-1])
                else:
                    plot((y[k, 1+ghost:-1-ghost])[divB_XZ[k,:] > 0.], log10((divB_XZ[k,:])[divB_XZ[k,:] > 0.]), formatsequence[levels[k]-1])
        ylim(-20,0)
        xlabel(r'$Y$, $R_\odot$')  ; ylabel(r'$\log_{10}\max |\nabla \cdot B|_{XY}$')
        savefig('divBy.png')
    else:
        clf()
        z = data['x3f']
        for k in arange(nlevels):
            if divB_XY[k,:].max() > 0.:
                if ghost <=0:
                    plot((z[k, 1:-1])[divB_XY[k,:] > 0.], log10((divB_XY[k,:])[divB_XY[k,:] > 0.]), formatsequence[levels[k]-1])
                else:
                    plot((z[k, 1+ghost:-1-ghost])[divB_XY[k,:] > 0.], log10((divB_XY[k,:])[divB_XY[k,:] > 0.]), formatsequence[levels[k]-1])
        ylim(-20,0)
        xlabel(r'$Z$, $R_\odot$')  ; ylabel(r'$\log_{10}\max |\nabla \cdot B|_{XY}$')
        savefig('divBz.png')
        
    return time, maxdiv/sqrt(maxbsq)

# nplot(0,265)
# cubeset(ddir='Tsq1D_light', narray=[40], dz=150., dx=150.)
# cubeset(ddir='Tsq1D_light', narray=[30], dz=150., dx=150.)
if False:
    ddir = 'tintoD3_high1' ; prefix = 'from_array.prim'
    for k in arange(200)*10+7000:
        filename = ddir+'/'+prefix+'.{:05d}'.format(k)+'.athdf'
        print(filename)
        if exists(filename):        
            azcross(k, ddir = ddir, prefix = 'from_array.prim', zrange=[-500.,500.], rmax=500., naz = 11, 
                    qua = 'b', nr = 50, nz = 51, dphi = 0.2, ifeq=True, vrange = [-1e-5, 1e-5], zslice = 0., tcor=1630., 
                    azshift = pi/6.)

    for k in arange(20)*10+5310:
        azav(k, ddir='tintoD3_high600_zoomin', nr=51, nz=50, rmax=1000., zrange=[-500,500])
        
    azav_taver(arange(30)*10+5010, ddir = 'tintoD3_high600_zoomin')
    # rawset(ddir='tintoD3_omega2', narr=arange(80)*100, qua='ecc', tcor=1630., figscale = 3)
    # rawset(ddir='tintoD3_omega2', narr=arange(50)*200, qua='rho', tcor=1630., figscale = 3)
    # sigmaset(arange(50)*12+5280, tcor = 1630.)
    # for k in arange(80)*100:
    #    jdeng(k, minlev = 0, maxlev = 5, dir = 'tintoD3_omega2', rthresh = 0.1, nebins = 150, njbins = 101)
        
    # streamset(arange(450)*10, ddir = 'tintoD3_high600', tcor = 1630.)
    # macc_curve(arange(200)+1000, ddir='GT')
    # ndangmo(arange(44), dir='Tsq1T_flat', ife=True, ifj=False)
    # ndangmo(arange(22)+220, ddir = 'Tsq2T_flat', ife=True, ifj = False)
    # ndangmo(arange(38)+243, ddir = 'Tsq3T_flat', ife=True, ifj = False)
    # ndangmo(arange(120)*10, ddir='GT', ife=True, ifj=True)
    # ndangmo(arange(120-34)*10+34, ddir='GT', ife=True, ifj=True)
    # ndangmo(arange(303)+281, ddir = 'Tsq4T_flat', ife=True, ifj = False)
    # ndangmo(arange(1153-771)+771, ddir = 'Tsq6T_flat', ife=True, ifj=True)
    # ndangmo(arange(101)+683, dir = 'Tsq5T_flat')
    # ndangmo(arange(1140-784)+784, dir = 'Tsq2T_flat')
    # ndangmo(arange(1200), ddir='GT', ife=True, ifj=True)
    # cubeset(ddir='GT', narray=[1230,1231,1232,1233,1234], dx=[-200., 200.], dy=[-200., 200.], dz=200., nx=128, nz=128,absolute=True, barycenter=[0.,0.,0.])
if False:
    for k in arange(30)*10+1000:
        unicube(k, nx=128, ny=128, nz=128, ddir='tintoD3_high600', xrange = [0.,500.], yrange=[-500.,0.], 
                zrange=[-250.,250.], qua='Bcc1', absolute = True, barycenter = [0.,0.,0.,], minlev=0)
        unicube(k, nx=128, ny=128, nz=128, ddir='tintoD3_high600', xrange = [0.,500.], yrange=[-500.,0.], 
                zrange=[-250.,250.], qua='Bcc2', absolute = True, barycenter = [0.,0.,0.,], minlev=0)
        unicube(k, nx=128, ny=128, nz=128, ddir='tintoD3_high600', xrange = [0.,500.], yrange=[-500.,0.], 
                zrange=[-250.,250.], qua='Bcc3', absolute = True, barycenter = [0.,0.,0.,], minlev=0)
        cube_Fourier(k, qua = 'Bcc3', ddir = 'tintoD3_high600',nF = 50, prefix = 'from_array.prim')
        cube_Fourier_rphi(k, qua = 'Bcc', ddir = 'tintoD3_high600',nF = 50, prefix = 'from_array.prim')
    aver_Fourier(arange(30)*10+1000, qua = 'velr', ddir = 'tintoD3_high600')    #aver_Fourier(arange(10)+1230, qua =     
    aver_Fourier(arange(30)*10+1000, qua = 'velphi', ddir = 'tintoD3_high600')    #aver_Fourier(arange(10)+1230, qua =     
    aver_Fourier(arange(30)*10+1000, qua = 'vel3', ddir = 'tintoD3_high600')    #aver_Fourier(arange(10)+1230, qua =     
    # three_Fourier(quad = ['velr', 'velphi', 'vel3'])
    three_Fourier()
    
    #for k in arange(25)*10+5010:
    #    unicube(k, nx=128, ny=128, nz=128, ddir='tintoD3_high600_zoomin', xrange = [-500.,500.], yrange=[-500.,500.], 
    #            zrange=[-500.,500.], qua='Bcc1', absolute = True, barycenter = [0.,0.,0.,], minlev=0)
    #    cube_Fourier(k, qua = 'Bcc1', ddir = 'tintoD3_high600_zoomin',nF = 50, prefix = 'from_array.prim')
    #aver_Fourier(arange(20)*10+5010, qua = 'Bcc1', ddir = 'tintoD3_high600_zoomin')    #aver_Fourier(arange(10)+1230, qua = 'Bcc3', ddir = 'GT')

    #    azav(k, ddir='GT', nr=30, nz=31)
    # azav_taver(arange(40)+1200, ddir = 'GT')
    # cubeset(ddir = 'Tsq1_small', narray=[100], dz=100., dx=100.)
    # cubeset(ddir = 'Tsq3_small', narray=[125], dz=150., dx=150.)
    # cubeset(ddir = 'Tsq3_small', narray=[155], dz=150., dx=150.)
    # nspreads(0,52, ddir='Tsq1D_light')
    # nspreads(52,217, ddir='Tsq2D_light')
    # rawset(ddir='Tsq1D_light', nrange=[0,52])
    # rawset(ddir='Tsq2D_light', nrange=[130, 213])
    # cubeset(ddir='Tsq2T_flat', narray=[210], dx=300., dy=300., dz=200., nx=100)
    # cubeset(ddir='Tsq2T_light', narray=[210], barycenter = [0., 0.], dx=200., dy=200., dz=200.)
    # rawset(ddir='Tsq3D_light', nrange=[213,235])
    #rawset(ddir='Tsq1T_flat', nrange=[0,42], qua='r0')
    #rawset(ddir='Tsq2T_flat', nrange=[41,242], qua='r0')
    #rawset(ddir='Tsq3T_flat', nrange=[241,280], qua='r0')
    #rawset(ddir='Tsq4T_flat', nrange=[281,350], qua='r0')
    # azavplot(234, ddir='Tsq3D_light')
    #cubeset(ddir = 'Tsq1D_light', narray = [45]) 
    # rawset(ddir='Tsq2_small', nrange=[111,124])
    # rawset(ddir='Tsq3_small', nrange=[124,170])
