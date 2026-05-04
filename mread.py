from numpy import *
from matplotlib import gridspec

import os
import sys
import glob
sys.path.append("../vis/python")
# sys.path.append("/Users/pasha/athena/vis/python")
import athena_read

import h5py

from scipy.optimize import root_scalar
from scipy.integrate import simpson
from scipy.integrate import cumtrapz
from scipy.interpolate import interp1d

from ast import literal_eval

from os.path import exists

ifplot = True
if(ifplot):
    import matplotlib
    from matplotlib.pyplot import *

import parabolic as par

tscale = 0.442717 # hours; assuming distances are in Rsun, masses in Msun

def third(x, y):
    '''
    if the arguments are two different numbers from 0 to 2, gives the remaining third one
    if the arguments are equal, gives their value
    '''
    return -(x+y) % 3

def curl(v1, v2, v3, dxs):
    '''
    calculates a curl of a 3D vector field
    '''
    dx, dy, dz = dxs
    
    cv11 = (v3[:,1:,:]-v3[:,:-1,:])/dy
    cv12 = (v2[1:,:,:]-v2[:-1,:,:])/dz
    
    cv1 = copy(v1)*0.
    cvtmp = (cv11[1:,:,1:]+cv11[1:,:,:-1]+cv11[:-1,:,1:]+cv11[:-1,:,-1] - (cv12[:,1:,1:]+cv12[:,:-1,1:]+cv12[:,1:,:-1]+cv12[:,:-1,:-1]))/4.
    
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
    
def jdist_compare(narr1, narr2, ddir1 = 'SD3', ddir2 = 'C1D_M6', tslices = [0., 10.]):
    # tslice1 = 8., tslice0 = 0.):
    
    nslices = size(tslices)
    
    nfiles1 = size(narr1)
    nfiles2 = size(narr2)
    njbins = 100 #
    
    tarr1 = zeros(nfiles1)  ; tarr2 = zeros(nfiles2)
    
    mbins_list1 = []  ;  rbins_list1 = []
    jarr_list1 = []
    mbins_list2 = []  ;  rbins_list2 = []
    jarr_list2 = []
    
    exist1 = ones(nfiles1,dtype=bool)
    exist2 = ones(nfiles2,dtype=bool)
    
    ctr = 0
    
    for k in arange(nfiles1):
        filename = ddir1+'/pois.out1.'+'{:05d}'.format(narr1[k])+'.athdf'
        print(filename)
        if exists(filename+'_jdist.dat'):
            lines = loadtxt(filename+'_jdist.dat')
            tnorm = lines[0,0]
            tarr1[k] = tnorm
            print("tnorm = ", tarr1[k])
            j01 = lines[0,1]
            lines = lines[1:,:]
            # if ctr == 0:
            j1 = lines[:,0]   ; j2 = lines[:,1]
            jarr1 = (j1+j2)/2.
            ctr += 1
            #            print(shape(lines[:,2]))
            mbins_list1.append(lines[:,2])
            rbins_list1.append(lines[:,3])
            jarr_list1.append(jarr1)
        else:
            exist1[k] = False
    mbins1 = asarray(mbins_list1)
    rbins1 = asarray(rbins_list1)
    tarr1 = tarr1[exist1]
    # mbins1 = ma.masked_array(mbins1, mask=(mbins1<=0.))
    
    ctr = 0
    
    for k in arange(nfiles2):
        filename = ddir2+'/pois.out1.'+'{:05d}'.format(narr2[k])+'.athdf'
        if exists(filename+'_jdist.dat'):
            lines = loadtxt(filename+'_jdist.dat')
            tnorm = lines[0,0]
            tarr2[k] = tnorm
            j02 = lines[0,1]
            print("tnorm = ", tarr2[k])
            print(filename, ": j0 = ", j02)
            # j02 = 1.
            lines = lines[1:,:]
            # if ctr == 0:
            j1 = lines[:,0]   ; j2 = lines[:,1]
            jarr2 = (j1+j2)/2. * sqrt(2.)
            ctr += 1
            mbins_list2.append(lines[:,2]/1e3)
            rbins_list2.append(lines[:,3])
            jarr_list2.append(jarr2)
        else:
            exist2[k] = False

    # mbins2 = asarray(mbins_list2)
    # rbins2 = asarray(rbins_list2)
    tarr2 = tarr2[exist2]
    jarr2 = asarray(jarr_list2)
    # mbins2 = ma.masked_array(mbins2, mask=(mbins2<=0.))
    
    
    for k in arange(nslices):
        k1 = abs(tarr1-tslices[k]).argmin()
        k2 = abs(tarr2-tslices[k]).argmin()
        print("time 1: ", tarr1[k1])
        print("time 2: ", tarr2[k2])

        clf()
        fig = figure()
        plot(jarr_list1[k1]/j01, mbins1[k1,:], 'k-')
        plot(jarr_list2[k2]/j02, mbins_list2[k2], 'r-')
        xlabel(r'$j/j0$')
        ylabel(r'$dM_{\rm tot}/dj$')
        yscale('log')
        ylim(1e-8,1)
        fig.set_size_inches(12.,6.)
        title(r'$t = {:5f} t_*$'.format(tarr1[k1]))
        savefig('jdist_compare{:05d}.png'.format(k))
        clf()
        fig = figure()
        rbins_list1[k1][mbins_list1[k1] <=0.] = 0.
        rbins_list2[k2][mbins_list2[k2] <=0.] = 0.
        
        norm1 = (mbins_list1[k1]*rbins_list1[k1])/simpson((mbins_list1[k1]*rbins_list1[k1]), x = jarr_list1[k1])*j01
        norm2 = mbins_list2[k2]*rbins_list2[k2]/simpson((mbins_list2[k2]*rbins_list2[k2]), x = jarr_list2[k2])*j02
        
        plot(jarr_list1[k1]/j01, norm1, 'k.')
        plot(jarr_list2[k2]/j02, norm2, 'rx')
        # print(jarr_list2[k2]/j02, mbins_list2[k2],rbins_list2[k2])
        plot([0.,0.], [1e-5,100], 'g-')
        plot([1.,1.], [1e-5,100], 'g:')
        plot([sqrt(2.),sqrt(2.)], [1e-5,100], 'g--')
        xlabel(r'$j/j0$')
        ylabel(r'$dM_*/dj$, $M_*/j0$ units')
        yscale('log')
        ylim(1e-5,100)
        xlim(-1.,3.)
        text(2.4,10., r'$t/t_* = {:2.0f}$'.format(round(tarr1[k1])))
        fig.set_size_inches(6.,3.)
        fig.tight_layout()
        # title(r'$t/t_* = {:2.0f}$'.format(round(tarr1[k1])))
        savefig('jdist_compare_star{:05d}.png'.format(k))
        close('all')

def jdist_2d(narr, ddir = 'T1C', prefix = 'pois.prim'):
    
    j0 = sqrt(2. * par.addmass * par.rper)
    
    nfiles = size(narr)
    # njbins = 100 #
    # jbins = j0 * 3. * (2. * arange(njbins+1)/double(njbins)-1.)
    
    tarr = zeros(nfiles)
    
    # mbins = zeros([nfiles, njbins])
    # rmbins = zeros([nfiles, njbins])
    
    mbins_list = []
    rbins_list = []
    
    exist = ones(nfiles,dtype=bool)
    
    ctr = 0
    
    for k in arange(nfiles):
        filename = ddir+'/'+prefix+'.'+'{:05d}'.format(narr[k])+'.athdf'
        if exists(filename+'_jdist.dat'):
            lines = loadtxt(filename+'_jdist.dat')
            tnorm = lines[0,0]
            tarr[k] = tnorm
            j0 = lines[0,1] * sqrt(2.)
            lines = lines[1:,:]
            if ctr == 0:
                j1 = lines[:,0]   ; j2 = lines[:,1]
                jarr = (j1+j2)/2. * sqrt(2.)
                njbins = size(jarr)
            ctr += 1
            mbins_list.append(lines[:,2])
            rbins_list.append(lines[:,3])
        else:
            exist[k] = False
    
    mbins = asarray(mbins_list)
    rbins = asarray(rbins_list)
        
    tarr = tarr[exist]
        
    mbins = ma.masked_array(mbins, mask=(mbins<=0.))
        
    tstar = sqrt(par.rper**3/par.addmass) * 2. * pi
        
    clf()
    fig =figure()
    pcolormesh(jarr/j0, tarr, log10(mbins))
    plot(tarr*0.+sqrt(2.), tarr, 'k:')
    plot(tarr*0.+sqrt(1.), tarr, 'k:')
    xlabel(r'$j$')    ;    ylabel(r'$t/t_*$')
    fig.set_size_inches(6.,10.)
    savefig('jdist2d.png')
    
    
def jdist(jlist, rlist, mlist, j0, filename):
    '''
    calculates distribution in angular momentum (j0 is the expected mean value at pericenter)
    jlist is the list of individual angmo values
    rlist is the list of tracer values
    '''
    
    njbins = 100
    jbins = j0 * (4. * arange(njbins+1)/double(njbins)-1.)
    mbins = zeros(njbins) # mass per unit j
    rbins = zeros(njbins) # weighed tracer value in the bin
    
    fout = open(filename+'_jdist.dat', 'w')
    fout.write('# j1  j2  dM/dj  d(MR0)/dj\n')
    
    for q in arange(njbins):
        w = (jlist >= jbins[q]) * (jlist < jbins[q+1])
        mbins[q] = (mlist*w).sum()
        rbins[q] = (mlist * w * rlist).sum()
        fout.write(str(jbins[q])+' '+str(jbins[q+1])+' '+str(mbins[q])+' '+str(rbins[q]/mbins[q])+'\n')
        fout.flush()
    fout.close()
    
    jc = (jbins[1:]+jbins[:-1])/2.
    js = (jbins[1:]-jbins[:-1])/2.
    
    # print("size jc = ", size(jc))
    # print("size js = ", size(js))
    # print("size mbins = ", size(mbins))
    
    clf()
    errorbar(jc, mbins, fmt='k.', xerr = js)
    errorbar(jc, rbins, fmt='bx', xerr = js)
    plot([j0,j0], [0,mbins.max()])
    xlabel(r'$j$') ; ylabel(r'$dN/dj$')
    ylim(mbins[mbins>0.].min(), mbins.max())
    xlim(0.5*j0, 1.5*j0)
    yscale('log')
    savefig(filename+'_jdist.png')

def dists_starframe(nfile, minlev = 0, maxlev = 5, ddir = 'T1C', adaptivebins = False, usebins = None, njbins = 100, nebins = 100, prefix = 'pois.prim', tcor = 0.):
    '''
    angular momentum distribution
    '''
    filename = ddir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'

    if not(exists(filename)):
        return 0., None, None
    data = athena_read.athdf(filename, quantities = ['rho', 'vel1', 'vel2', 'vel3', 'r0'], raw = True)
    levels = data['Levels']

    t = data['Time']
    
    xBH, yBH = par.BHcoords(t)
    rBH = sqrt(xBH**2 + yBH**2)
    x0, y0 = par.BHcoords(0)
    rzero = sqrt(x0**2+y0**2)
    print("rzero = ", rzero)

    nu0 = par.anomaly_from_time(0.)
    nu0 = 0.
    nu = par.anomaly_from_time(t+tcor)
    dx = -(sin(nu)+sin(nu0))/sqrt(1.+cos(nu+nu0))
    dy = (cos(nu)+cos(nu0))/sqrt(1.+cos(nu+nu0))
    # vxBH, vyBH = par.tangent(xBH, yBH)
    vxBH = dx * sqrt(par.addmass / rBH)
    vyBH = dy * sqrt(par.addmass / rBH)
    print("BH velocity: ", vxBH, vyBH)
    
    rgrav = par.addmass/1e3 * 2.1218e-3;

    nlevels = size(levels)

    # njbins = 300
    j0 = sqrt(par.rper * par.addmass)
    dj0 = j0 * (par.mstar / par.addmass)**(1./3.)
    if usebins is None:
        jbins = j0 * (4. * arange(njbins+1)/double(njbins)-1.)
    else:
        jbins = usebins
        njbins = size(jbins)-1
    mjbins = zeros(njbins)
    rjbins = zeros(njbins) # mean tracer in the bin
        
    # nebins = 100
    e0 = par.addmass * par.rstar / rzero**2
    
    ebins = (2. * arange(nebins+1)/double(nebins)-1.) * 4.
    mebins = zeros(nebins)
    rebins = zeros(nebins) # mean tracer in the bin
    
    mtot = 0. ; jtot = 0. ; mass = 0.
    
    fout_j = open(filename+'_jdist.dat', 'w')
    fout_e = open(filename+'_edist.dat', 'w')
    
    fout_j.write('# j1   j2   dm  r0  \n')
    fout_e.write('# e1   e2   dm  r0  \n')
    
    # first line gives time in t* units and j0 or e0
    
    tstar = sqrt(par.rper**3/par.addmass) * 2.*pi
    
    fout_j.write(str(t/tstar)+' '+str(j0)+' 0 0\n')
    fout_e.write(str(t/tstar)+' '+str(j0)+' 0 0\n')
    
    ctr = 0
    
    for k in arange(nlevels):
        if (levels[k]>=minlev) * (levels[k]<=maxlev):
            x = data['x1v'][k,:]-xBH
            y = data['x2v'][k,:]-yBH
            z = data['x3v'][k,:]
            z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
            dx = x[1]-x[0]
            dy = y[1]-y[0] # data['x2f'][k,1]-data['x2f'][k,0]
            dz = z[1]-z[0] #data['x3f'][k,1]-data['x3f'][k,0]
            dv = dx * dy * dz
            dm = data['rho'][k,:] * dv
            vx = data['vel1'][k,:] ; vy = data['vel2'][k,:] ; vz = data['vel3'][k,:]
            r0 = data['r0'][k,:]
            # print("dispersions of the vertical coordinate: ", z3[0,:,:].std(), z3[:,0,:].std(), z3[:,:,0].std())
            j = (x3 * (vy-vyBH) - y3 * (vx-vxBH)) # net angular momentum
            e = ((vx-vxBH)**2+(vy-vyBH)**2+vz**2)/2. - par.addmass/(sqrt(x3**2+y3**2+z3**2)-rgrav) # net energy
            r0 = data['r0'][k,:]
            mass += dm.sum()
            if adaptivebins:
                jbins_tmp = zeros(njbins+1)
                for q in arange(njbins+1):
                    jbins_tmp[q] = quantile(j, double(q)/double(njbins))
                if ctr == 0:
                    jnew = jbins_tmp
                else:
                    jnew = concatenate([jnew, jbins_tmp])
                ctr+=1
                # print("ctr = ", ctr, ": ", jnew)
            else:
                for q in arange(njbins):
                    w = (j>=jbins[q]) * (j<jbins[q+1])
                    if w.sum() > 0:
                        mjbins[q] += (dm[w]).sum() # total mass in the j bin
                        rjbins[q] += (dm*r0)[w].sum() # total mass in the j bin
                    # how to estimate the uncertainties?
                for q in arange(nebins):
                    w = (e>=ebins[q]) * (e<ebins[q+1])
                    if w.sum() > 0:
                        mebins[q] += (dm)[w].sum() # total mass in the j bin
                        rebins[q] += (dm*r0)[w].sum() # total mass in the j bin
                    # how to estimate the uncertainties?

    if adaptivebins:
        jnew.sort()
        jnew = jnew[::ctr]
        print(jnew)
        return jnew
        # ii = input('jbins')
    
    # print("Mtot = ", mtot, " = ", mass)
    # print("Jtot = ", jtot, " = Mtot * ", jtot/mtot)
    for q in arange(njbins):
        fout_j.write(str(jbins[q])+' '+str(jbins[q+1])+' '+str(mjbins[q])+' '+str(rjbins[q]/mjbins[q])+'\n')
    for q in arange(nebins):
        fout_e.write(str(ebins[q])+' '+str(ebins[q+1])+' '+str(mebins[q])+' '+str(rebins[q]/mebins[q])+'\n')
    
    fout_j.flush() ; fout_e.flush()
    fout_j.close() ; fout_e.close()
    
    clf()
    errorbar((ebins[1:]+ebins[:-1])/2./e0, mebins, fmt='k.', xerr = (ebins[1:]-ebins[:-1])/2./e0)
    errorbar((ebins[1:]+ebins[:-1])/2./e0, rebins, fmt='g.', xerr = (ebins[1:]-ebins[:-1])/2./e0)
    plot(ebins[1:]*0., mebins, 'r:')
    plot(ebins[1:]*0.-1., mebins, 'r:')
    xlabel(r'$E/E_0$') ; ylabel(r'$dM/dE$')
    # xscale('log') ;
    # yscale('log')
    savefig(filename+'_edist.png')
    clf()
    # plot((jbins[1:]+jbins[:-1])/2., mbins, 'k.')
    errorbar((jbins[1:]+jbins[:-1])/2./j0, mjbins, fmt='k.', xerr = (jbins[1:]-jbins[:-1])/2./j0)
    errorbar((jbins[1:]+jbins[:-1])/2./j0, rjbins, fmt='g.', xerr = (jbins[1:]-jbins[:-1])/2./j0)
    plot(jbins[1:]*0.+1., mjbins, 'r:')
    plot(jbins[1:]*0.+sqrt(2.), mjbins, 'r:')
    xlabel(r'$j/j_0$') ; ylabel(r'$dM/dj$')
    # xscale('log') ;
    # yscale('log')
    savefig(filename+'_jdist.png')
    
def nvvarplot(ddirs):
    
    formatsequence = ['.k', 'xk', 'dg']
    
    ndirs = size(ddirs)
    
    clf()
    
    for k in arange(ndirs):
        filename = ddirs[k]+'/nvvar.dat'
        print(filename)
        lines = loadtxt(filename)
        t = lines[:,0] ; r = lines[:,1]  ; o = lines[:,2]
        plot(t, sqrt(o), formatsequence[k])
        if k == 0:
            plot(t, sqrt(par.addmass/r**3), 'b-')
    xlabel(r'$t$') ; ylabel(r'$\sqrt{\langle\left(\nabla \times v\right)^2 \rangle}$')
    yscale('log') ; xscale('log')
    savefig('Odg.png')
    
def nvvar(narr, ddir = 'C1D_M3', recalc = True, append = False):
    
    
    if recalc:
        nnarr = size(narr)
        
        tarr = zeros(nnarr)
        # dvar = zeros(nnarr)
        rarr = zeros(nnarr)
        oarr = zeros(nnarr)
        omarr = zeros(nnarr)
        if append:
            fout = open(ddir+'/nvvar.dat', 'a+')
        else:
            fout = open(ddir+'/nvvar.dat', 'w+')
    
        for k in arange(nnarr):
            filename = ddir+'/pois.out1.'+'{:05d}'.format(narr[k])+'.athdf'
            print(filename)
            if exists(filename):
                t, r, osq, omean = vvar(narr[k], ddir = ddir, rthresh = 0.5)
                tarr[k] = t ; rarr[k] = r
                # dvar[k] = dv[2] ;
                oarr[k] = osq ; omarr[k] = omean
                fout.write(str(t)+' '+str(r)+' '+str(osq)+' '+str(omean)+'\n')
        
        fout.flush()
        fout.close()
    else:
        lines = loadtxt(ddir+'/nvvar.dat')
        tarr = lines[:,0] ; rarr = lines[:,1]  ; oarr = lines[:,2]  ; omarr = lines[:,2]
        
    clf()
    fig = figure()
    plot(tarr * tscale, sqrt(oarr) / tscale, '.k')
    plot(tarr * tscale, omarr / tscale, 'xg')
    plot(tarr * tscale, sqrt(par.addmass/rarr**3) / tscale, 'b--')
    xlabel(r'$t$, h') ; ylabel(r'$\omega_{\rm RMS}$, h$^{-1}$')
    yscale('log') # ; xscale('log')
    fig.set_size_inches(10.,4.)
    savefig(ddir+'/dv.png')
        
    
def vvar(nfile, ddir = 'C2D_M3', rthresh = 0.5):
    '''
    estimates the velocity dispersion components
    '''
    filename = ddir+'/pois.out1.'+'{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, quantities = ['vel1', 'vel2', 'vel3', 'r0','rho'], raw = True)
    levels = data['Levels']
    print("maximal level is ", levels.max())
    nlevels=size(levels)
    print(nlevels, " blocks in total")
  
    mo1 = 0.  ;  mo2 = 0. ; mo3 = 0.
    # dv1 = 0.  ;  dv2 = 0. ; dv3 = 0.
    norm = 0.
    osq = 0.
    omean = 0.
    
    # clf()
    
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
            
            '''
            mv1 += (rho * r0 * vel1)[w].sum() * dv
            mv2 += (rho * r0 * vel2)[w].sum() * dv
            mv3 += (rho * r0 * vel3)[w].sum() * dv
            dv1 += (rho * r0 * vel1**2)[w].sum() * dv
            dv2 += (rho * r0 * vel2**2)[w].sum() * dv
            dv3 += (rho * r0 * vel3**2)[w].sum() * dv
            '''
            norm += (rho * r0)[w].sum() * dv
            
            z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
            
            # omega1 = copy(r0)*0. ; omega2 = copy(r0)*0. ; omega3 = copy(r0)*0.
            
            # vorticity (curl v):
            omega1, omega2, omega3 = curl(vel1, vel2, vel3, [dx,dy,dz])
            
            mo1 += (rho * r0 * omega1)[w].sum() * dv
            mo2 += (rho * r0 * omega2)[w].sum() * dv
            mo3 += (rho * r0 * omega3)[w].sum() * dv
            # print(shape(omega1))
            # print(shape(omega2))
            # print(shape(omega3))
            
            osq += (rho * r0 * (omega1**2+omega2**2+omega3**2))[w].sum() * dv
            
            # omean += (rho * r0 * omega3)[w].sum() * dv
            
            # alias = 5
            
            # scatter(z3[::alias,::alias,::alias], vel3[::alias,::alias,::alias], c = r0[::alias,::alias,::alias], s = ',')
            
    # xlabel(r'$z$') ; ylabel(r'$v_z$')
    # savefig('zvar.png')
    
    mo1 /= norm  ;    mo2 /= norm ;     mo3 /= norm
    # dv1 = dv1/norm - mv1**2  ;    dv2 = dv2/norm - mv2**2 ;     dv3 = dv3/norm - mv3**2
    osq /= norm
    
    osq = osq/norm - (mo1**2+mo2**2+mo3**3)
    
    time = data['Time']
    
    xBH, yBH = par.BHcoords(time)
    rBH = sqrt(xBH**2+yBH**2)
    
    return time, rBH, osq, mo3


def readcons(nfile, dir = 'T1C'):
    
    filename = dir+'/pois.cons.'+'{:05d}'.format(nfile)+'.athdf'
    
    data = athena_read.athdf(filename, quantities = ['s0'], raw = True)
    
    print(data['Time'])
    
def rawplot_starframe(nfile, maxlev = 10, minlev = 0, qua = 'rho', zslice = 0., dir = 'T1H', xrange = None, yrange = None, vrange = None, starwindow = False, starwindowsize = 20., usebarycenter = False, ifcbar = False, ifrhotracer = False, ifmass = False, domainnet = True, iflog=False, qcutoff=0.5, iflinear = False, prefix = 'pois.prim', tcor = 0., gad = 5./3., figscale=1, signflip = False, rcutoff = 0.9):
    
    filename = dir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'
    if qua=='j':
        data = athena_read.athdf(filename, quantities = ['vel1', 'vel2', 'r0', 'rho'], raw = True)
    elif qua=='v':
        data = athena_read.athdf(filename, quantities = ['vel1', 'vel2', 'r0'], raw = True)
    elif qua=='cs':
        data = athena_read.athdf(filename, quantities = ['rho', 'press', 'r0'], raw = True)
    elif qua=='mach':
        data = athena_read.athdf(filename, quantities = ['rho', 'press', 'r0', 'vel1', 'vel2', 'vel3'], raw = True)
    elif qua=='bernoulli':
        data = athena_read.athdf(filename, quantities = ['rho', 'press', 'r0', 'vel1', 'vel2', 'vel3', 'phi'], raw = True)
    elif qua=='akin':
        data = athena_read.athdf(filename, quantities = ['r0', 'vel1', 'vel2', 'vel3'], raw = True)
    elif qua=='beta':
        data = athena_read.athdf(filename, quantities = ['Bcc1', 'Bcc2', 'Bcc3', 'r0'], raw = True)
    elif qua=='s':
        data = athena_read.athdf(filename, quantities = ['rho', 'press', 'r0'], raw = True)
    elif qua=='phi' or qua=='gtest':
        data = athena_read.athdf(filename, quantities = ['phi','rho', 'press', 'vel1', 'vel2', 'vel3'], raw = True)
    elif qua=='vel3':
        data = athena_read.athdf(filename, quantities = [qua,'rho', 'r0'], raw = True)
    else:
        data = athena_read.athdf(filename, quantities = [qua, 'r0'], raw = True)
    
    print(data['Time'])
    
    levels = data['Levels']
    print("maximal level is ", levels.max())
    nlevels=size(levels)
    print(nlevels, " blocks in total")
    
    modifier = '_'+qua

    x = data['x1v']
    y = data['x2v']
    z = data['x3v']
    
    print("dx = ", (x[:,1]-x[:,0]).min(), "..", (x[:,1]-x[:,0]).max())
    print("dy = ", (y[:,1]-y[:,0]).min(), "..", (y[:,1]-y[:,0]).max())
    print("dz = ", (z[:,1]-z[:,0]).min(), "..", (z[:,1]-z[:,0]).max())

    # coordinate ranges:
    print("x = ", (x).min(), "..", (x).max())
    print("y = ", (y).min(), "..", (y).max())
    print("z = ", (z).min(), "..", (z).max())
    
    
    if xrange is None:
        xmin = x.min()
        xmax = x.max()
    else:
        xmin = xrange[0]
        xmax = xrange[1]
        
    if yrange is None:
        ymin = y.min()
        ymax = y.max()
    else:
        ymin = yrange[0]
        ymax = yrange[1]
    
    if qua=='Bcc3':
        qmin = 0.
        qmax = 0.
        phiBz_plus = 0. ; phiBz_minus = 0.
            
    if vrange is not None:
        vmin = vrange[0] ; vmax = vrange[1]
    else:
        vmin = data[qua].min()
        vmax = data[qua].max()
        print("vmin, vmax = ", vmin, vmax)
    
    if (qua!='j') and (qua!='cs') and (qua!='s') and (qua!='v') and (qua!='mach') and (qua!='bernoulli') and (qua!='akin') and(qua!='beta') and (qua!='gtest'):
        print(data.keys())
        q = data[qua]
        print("max  = ", q.max())
        if vrange is None:
            vmin = quantile(q,0.01)  ; vmax = quantile(q, 0.99)
        else:
            vmin = vrange[0] ; vmax = vrange[1]
        if qua == 'rho':
            rlist = []
            qlist = []
    if qua=='v':
        if vrange is None:
            vmin = -2.  ; vmax = 1.
        else:
            vmin = log10(vrange[0]) ; vmax = log10(vrange[1])
        
    if qua=='cs':
        if vrange is None:
            vmin = 0.01  ; vmax = 100.
        else:
            vmin = vrange[0] ; vmax = vrange[1]
        machlist = []
        trlist = []
    if qua=='j':
        j0 = sqrt(2.*par.addmass * par.rper)
        if vrange is None:
            vmin = j0/2.  ; vmax = j0*1.5
        else:
            vmin = vrange[0] ; vmax = vrange[1]
        qlist = []
        trlist = []
        mlist = []
    if qua=='s':
        if vrange is None:
            vmin = 1e-3  ; vmax = 1.
        else:
            vmin = vrange[0] ; vmax = vrange[1]
    if qua=='mach' or qua=='bernoulli':
        if vrange is None:
            vmin = -1 ; vmax = 1
        else:
            vmin = vrange[0] ; vmax = vrange[1]
    if qua=='akin':
        if vrange is None:
            vmin = par.rper**2 / par.rstar * .1  ; vmax = par.rper**2 / par.rstar * 10.
        else:
            vmin = vrange[0] ; vmax = vrange[1]
        qmin = par.rper**2 / par.rstar * 100.; qmax = 0.
        
    if qua=='rho':
        totalmass = 0.
        totalvolume = 0.
        
    if iflog == True:
        vmin = log10(vmin)
        vmax = log10(vmax)
    print("vrange = ", vmin, vmax)
    t = data['Time'] + tcor
    print('t = ', t)
    xBH, yBH = par.BHcoords(t)
    rBH = sqrt(xBH**2+yBH**2)
    nu0 = par.anomaly_from_time(0.)
    nu0 = 0.
    nu = par.anomaly_from_time(t)
    dx = -(sin(nu)+sin(nu0))/sqrt(1.+cos(nu+nu0))
    dy = (cos(nu)+cos(nu0))/sqrt(1.+cos(nu+nu0))
    # vxBH, vyBH = par.tangent(xBH, yBH)
    vxBH = dx * sqrt(par.addmass / rBH)
    vyBH = dy * sqrt(par.addmass / rBH)
    print("BH velocity: ", vxBH, vyBH)
    # drawing the original orbit
    nphi = 10000
    phitmp = ((arange(nphi)+0.5)/double(nphi)-0.5) * 2. * pi
    f0 = arctan2(yBH,xBH)
    rtmp = 2. * par.rper / (1.+cos(phitmp))
    xtmp = -rtmp * cos(phitmp) + xBH
    ytmp = -rtmp * sin(phitmp) + yBH
    plot(xtmp, ytmp, 'k:')
    # print(rtmp[(abs(xtmp-xstar)<xmax)*(abs(ytmp-ystar)<xmax)])
    w = (xtmp >= xmin) * (xtmp <= xmax) * (ytmp >= ymin) * (ytmp <= ymax)
    # print(w.sum())
    
    xstar = -xBH ; ystar = -yBH
    vxstar = -vxBH ; vystar = -vyBH
    
    print("v = ", vxstar, ", ", vystar)
    print("x,y = ", xstar, ", ", ystar)
    # ii = input("v")
    
    ctr = 0
    
    if qua=='beta':
        minbeta = 1e10
    
    if qua=='vel3':
        dv3 = 0. # dv3 is mass * r0 -- weighed
        mv3 = 0.
        norm = 0.
    cmap = 'viridis'
        
    if qua=='rho':
        cmap = 'hot'
    
    if qua=='bernoulli':
        mass_bound = 0. # only within the slices
        mass_unbound = 0.
    
    clf()
    fig = figure()
    
    plot(xtmp[w], ytmp[w], ':w')
    # if qname=='r0':
    plot([0.], [0.], 'xg')
    plot([xBH], [yBH], 'ok', markersize=20)
    print("BH coords = ", xBH, yBH)
    # direction towards the BH

    if qua == 'phi':
        print('max(|phi|) = ', abs(data['phi']).max())
        print('compare to ', par.addmass/sqrt(xBH**2+yBH**2))
    
    for k in arange(nlevels):
        x = data['x1v'][k,:]
        y = data['x2v'][k,:]
        z = data['x3v'][k,:]
        dx = x[1]-x[0]
        dy = y[1]-y[0] # data['x2f'][k,1]-data['x2f'][k,0]
        dz = z[1]-z[0] #data['x3f'][k,1]-data['x3f'][k,0]
        dv = dx * dy * dz
        
        if qua == 'rho':
            totalmass += ((data['rho'][k,:,:,:])*(data['r0'][k,:,:,:] > rcutoff)).sum() * dv
            totalvolume += (data['r0'][k,:,:,:] > rcutoff).sum() * dv
        if (z.max() >= (zslice-dz))*(z.min() <= (zslice+dz)):
            x2, y2 = meshgrid(x,y)
            if iflinear:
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
            else:
                kzslice = abs(z-zslice).argmin()
            if (levels[k]>6):
                print(w1.sum(),"+",w2.sum())
                print(z[kzslice1], z[kzslice2], z)
            if qua=='j':
                r0 = data['r0'][k,kzslice,:,:]
                v1 = data['vel1'][k,kzslice,:,:]
                v2 = data['vel2'][k,kzslice,:,:]
                q = (x2-xBH) * (v2-vyBH) - (y2-yBH) * (v1-vxBH)
                dm = dv * data['rho'][k,kzslice,:,:]
            elif qua=='v':
                v1 = data['vel1'][k,kzslice,:,:]
                v2 = data['vel2'][k,kzslice,:,:]
                r0 = data['r0'][k,kzslice,:,:]
                q = log10(v1**2+v2**2) * 0.5
                x2, y2 = meshgrid(x,y)
                print("level "+str(levels[k]), q.min(), q.max())
            elif qua=='cs':
                r0 = data['r0'][k,kzslice,:,:]
                cssq = gad * data['press'][k,kzslice,:,:]/data['rho'][k,kzslice,:,:]
                mach = sqrt((vxBH**2+vyBH**2)/cssq)
                machlist.append(mach)
                trlist.append(r0)
                q=log10(mach)
            elif qua=='phi' or qua=='gtest':
                if iflinear:
                    phi1 = data['phi'][k,kzslice1,:,:] ; phi2 = data['phi'][k,kzslice2,:,:]
                    cssq1 = gad * data['press'][k,kzslice1,:,:]/data['rho'][k,kzslice1,:,:]
                    cssq2 = gad * data['press'][k,kzslice2,:,:]/data['rho'][k,kzslice2,:,:]
                    press1 = data['press'][k,kzslice1,:,:] ; press2 = data['press'][k,kzslice2,:,:]
                    rho1 = data['rho'][k,kzslice1,:,:] ; rho2 = data['rho'][k,kzslice2,:,:]
                    r01 = data['r0'][k,kzslice1,:,:] ; r02 = data['r0'][k,kzslice2,:,:]
                    vx1 = data['vel1'][k,kzslice1,:,:] ;  vx2 = data['vel1'][k,kzslice2,:,:]
                    vy1 = data['vel2'][k,kzslice1,:,:] ;  vy2 = data['vel2'][k,kzslice2,:,:]
                    vz1 = data['vel3'][k,kzslice1,:,:] ;  vz2 = data['vel3'][k,kzslice2,:,:]
                    phi = (zslice-z[kzslice1]) * (phi2-phi1) / (z[kzslice2]-z[kzslice1])+phi1
                    cssq = (zslice-z[kzslice1]) * (cssq2-cssq1) / (z[kzslice2]-z[kzslice1])+cssq1
                    press = (zslice-z[kzslice1]) * (press2-press1) / (z[kzslice2]-z[kzslice1])+press1
                    rho = (zslice-z[kzslice1]) * (rho2-rho1) / (z[kzslice2]-z[kzslice1])+rho1
                    r0 = (zslice-z[kzslice1]) * (r02-r01) / (z[kzslice2]-z[kzslice1])+r01
                    vx = (zslice-z[kzslice1]) * (vx2-vx1) / (z[kzslice2]-z[kzslice1])+vx1
                    vy = (zslice-z[kzslice1]) * (vy2-vy1) / (z[kzslice2]-z[kzslice1])+vy1
                    vz = (zslice-z[kzslice1]) * (vz2-vz1) / (z[kzslice2]-z[kzslice1])+vz1
                    dpressz = (press2-press1)/dz * 2./(rho2+rho1)
                    gz = (phi2-phi1)/dz
                else:
                    phi = data['phi'][k,kzslice,:,:]
                    cssq = gad * data['press'][k,kzslice,:,:]/data['rho'][k,kzslice,:,:]
                    vx = data['vel1'][k,kzslice,:,:]
                    vy = data['vel2'][k,kzslice,:,:]
                    vz = data['vel3'][k,kzslice,:,:]
                    press = data['press'][k,kzslice,:,:]
                    rho = data['rho'][k,kzslice,:,:]
                    r0 = data['r0'][k,kzslice,:,:]
                vsq = (vx**2+vy**2+vz**2)
                if qua=='phi':
                    q = phi / (cssq + vsq/2.)
                if qua=='gtest':
                    gx = (phi[:,1:]-phi[:,:-1])/dx
                    gy = (phi[1:,:]-phi[:-1,:])/dy
                    dpx = (press[:,1:]-press[:,:-1])/dx / (rho[:,1:]+rho[:,:-1]) * 2.
                    dpy = (press[1:,]-press[:-1,:])/dy / (rho[1:,:]+rho[:-1,:]) * 2.
                    q = copy(phi) * 0.
                    # print(shape(gx), shape(gy), shape(dpx), shape(dpy), shape(q))
                    q[1:,1:] = sqrt((gx[1:,:]+gx[:-1,:])**2 + (gy[:,1:]+gy[:,:-1])**2 + gz[1:,1:]**2*4.) / sqrt((dpx[1:,:]+dpx[:-1,:])**2 + (dpy[:,1:]+dpy[:,:-1])**2+dpressz[1:,1:]**2*4.)
                    q = ma.masked_array(q, mask = (r0 < 0.1)|(q<=0.))
                
            elif qua=='beta':
                Bx1 = data['Bcc1'][k,kzslice1,:,:] ; Bx2 = data['Bcc1'][k,kzslice2,:,:]
                By1 = data['Bcc2'][k,kzslice1,:,:] ; By2 = data['Bcc2'][k,kzslice2,:,:]
                Bz1 = data['Bcc3'][k,kzslice1,:,:] ; Bz2 = data['Bcc3'][k,kzslice2,:,:]
                press1 = data['press'][k,kzslice1,:,:] ; press2 = data['press'][k,kzslice2,:,:]
                Bx = (zslice-z[kzslice1]) * (Bx2-Bx1) / (z[kzslice2]-z[kzslice1])+Bx1
                By = (zslice-z[kzslice1]) * (By2-By1) / (z[kzslice2]-z[kzslice1])+By1
                Bz = (zslice-z[kzslice1]) * (Bz2-Bz1) / (z[kzslice2]-z[kzslice1])+Bz1
                press = (zslice-z[kzslice1]) * (press2-press1) / (z[kzslice2]-z[kzslice1])+press1

                q = press * 2./(Bx**2+By**2+Bz**2)
                
                minbeta = minimum(minbeta, q.min())
                
            elif qua=='akin':
                if iflinear:
                    r01 = data['r0'][k,kzslice1,:,:] ; r02 = data['r0'][k,kzslice2,:,:]
                    vz1 = data['vel3'][k,kzslice1,:,:] ;  vz2 = data['vel3'][k,kzslice2,:,:]
                    vx1 = data['vel1'][k,kzslice1,:,:] ;  vx2 = data['vel1'][k,kzslice2,:,:]
                    vy1 = data['vel2'][k,kzslice1,:,:] ;  vy2 = data['vel2'][k,kzslice2,:,:]
                    vz = (zslice-z[kzslice1]) * (vz2-vz1) / (z[kzslice2]-z[kzslice1])+vz1
                    vy = (zslice-z[kzslice1]) * (vy2-vy1) / (z[kzslice2]-z[kzslice1])+vy1
                    vx = (zslice-z[kzslice1]) * (vx2-vx1) / (z[kzslice2]-z[kzslice1])+vx1
                    q = par.addmass / (2.*par.addmass/sqrt((x2+xstar)**2+(y2+ystar)**2+zslice**2) - ((vx+vxstar)**2+(vy+vystar)**2+vz**2))
                    r0 = (zslice-z[kzslice1]) * (r02-r01) / (z[kzslice2]-z[kzslice1])+r01
                    # vmin = par.rper ; vpar = 2. * sqrt(xBH**2+yBH**2)
                else:
                    r0 = data['r0'][k,kzslice,:,:]
                    vz = data['vel3'][k,kzslice,:,:] ; vy = data['vel2'][k,kzslice,:,:] ; vx = data['vel1'][k,kzslice,:,:]
                    q = par.addmass / (2.*par.addmass/sqrt((x2+xstar)**2+(y2+ystar)**2+zslice**2)-((vx+vxstar)**2+(vy+vystar)**2+vz**2))
                if q[r0>0.5].sum() > 0:
                    if q[r0>0.1].max() > 0.:
                        qmax = maximum(qmax, q[r0>0.1].max())
                        qmin = minimum(qmin, q[(q>0.)*(r0>0.1)].min())
                if iflog:
                    q = log10(q)
                
                # print("akin = ", q.min(), '..', q.max())
                # print("akin range for plotting = ", vmin, '..', vmax)
            elif qua=='mach' or qua=='bernoulli':
                if iflinear:
                    r01 = data['r0'][k,kzslice1,:,:] ; r02 = data['r0'][k,kzslice2,:,:]
                    rho1 = data['rho'][k,kzslice1,:,:] ; rho2 = data['rho'][k,kzslice2,:,:]
                    cssq1 = gad * data['press'][k,kzslice1,:,:]/data['rho'][k,kzslice1,:,:]
                    cssq2 = gad * data['press'][k,kzslice2,:,:]/data['rho'][k,kzslice2,:,:]
                    vz1 = data['vel3'][k,kzslice1,:,:] ;  vz2 = data['vel3'][k,kzslice2,:,:]
                    vx1 = data['vel1'][k,kzslice1,:,:] ;  vx2 = data['vel1'][k,kzslice2,:,:]
                    vy1 = data['vel2'][k,kzslice1,:,:] ;  vy2 = data['vel2'][k,kzslice2,:,:]
                    if qua=='bernoulli':
                        phi1 = data['phi'][k,kzslice1,:,:] ; phi2 = data['phi'][k,kzslice2,:,:]
                        phi = (zslice-z[kzslice1]) * (phi2-phi1) / (z[kzslice2]-z[kzslice1])+phi1

                    r0 = (zslice-z[kzslice1]) * (r02-r01) / (z[kzslice2]-z[kzslice1])+r01
                    rho = (zslice-z[kzslice1]) * (rho2-rho1) / (z[kzslice2]-z[kzslice1])+rho1
                    cssq = (zslice-z[kzslice1]) * (cssq2-cssq1) / (z[kzslice2]-z[kzslice1])+cssq1
                    vz = (zslice-z[kzslice1]) * (vz2-vz1) / (z[kzslice2]-z[kzslice1])+vz1
                    vy = (zslice-z[kzslice1]) * (vy2-vy1) / (z[kzslice2]-z[kzslice1])+vy1
                    vx = (zslice-z[kzslice1]) * (vx2-vx1) / (z[kzslice2]-z[kzslice1])+vx1
                else:
                    rho = data['rho'][k,kzslice,:,:]
                    r0 = data['r0'][k,kzslice,:,:]
                    cssq = gad * data['press'][k,kzslice,:,:]/data['rho'][k,kzslice,:,:]
                    vx = data['vel1'][k,kzslice,:,:]
                    vy = data['vel2'][k,kzslice,:,:]
                    vz = data['vel3'][k,kzslice,:,:]
                    if qua=='bernoulli':
                        phi = data['phi'][k,kzslice]
                # vx = data['vel1'][k,kzslice,:,:]
                # vy = data['vel2'][k,kzslice,:,:]
                if qua=='mach':
                    q = vz / sqrt(cssq)
                if qua=='bernoulli':
                    q = cssq / (gad-1.) + ((vx+vxstar*0.)**2+(vy+vystar*0.)**2+vz**2)/2. - 0. * par.addmass / sqrt((xstar+x2)**2+(ystar+y2)**2+zslice**2) + phi
                    wbound = (q<0.)
                    wunbound = (q>0.)
                    mass_bound += (rho*r0)[wbound].sum() * dv
                    mass_unbound += (rho*r0)[wunbound].sum() * dv
                    q = ma.masked_array(q, r0 < 0.1)
            elif qua=='s':
                r0 = data['r0'][k,kzslice,:,:]
                rho = data['rho'][k,kzslice,:,:]
                press = data['press'][k,kzslice,:,:]
                ## gad = 1.2 # what??
                q = log10(press/rho**gad)
                print("level "+str(levels[k]), q.min(), q.max())
            elif qua=='vel3':
                if iflinear:
                    q1 = data[qua][k,kzslice1,:,:]
                    q2 = data[qua][k,kzslice2,:,:]
                    q = (zslice-z[kzslice1]) * (q2-q1) / (z[kzslice2]-z[kzslice1])+q1
                    r01 = data['r0'][k,kzslice1,:,:]
                    r02 = data['r0'][k,kzslice2,:,:]
                    r0 = (zslice-z[kzslice1]) * (r02-r01) / (z[kzslice2]-z[kzslice1])+r01
                    rho1 = data['rho'][k,kzslice1,:,:]
                    rho2 = data['rho'][k,kzslice2,:,:]
                    rho = (zslice-z[kzslice1]) * (rho2-rho1) / (z[kzslice2]-z[kzslice1])+rho1
                else:
                    q = data[qua][k,kzslice,:,:]
                    r0 = data['r0'][k,kzslice,:,:]
                    rho = data['rho'][k,kzslice,:,:]
                w = (r0>0.01)
                if w.sum() > 0:
                    mv3 += (q*rho*r0)[w].sum() * dv
                    dv3 += (q**2*rho*r0)[w].sum() * dv
                    norm += (rho*r0)[w].sum() * dv
            else:
                if iflinear:
                    q1 = data[qua][k,kzslice1,:,:]
                    q2 = data[qua][k,kzslice2,:,:]
                    q = (zslice-z[kzslice1]) * (q2-q1) / (z[kzslice2]-z[kzslice1])+q1
                    r01 = data['r0'][k,kzslice1,:,:]
                    r02 = data['r0'][k,kzslice2,:,:]
                    r0 = (zslice-z[kzslice1]) * (r02-r01) / (z[kzslice2]-z[kzslice1])+r01
                else:
                    q = data[qua][k,kzslice,:,:]
                    r0 = data['r0'][k,kzslice,:,:]
            if iflog:
                q = log10(q)
            elif signflip:
                q = -q
                # vmin=log10(vmin) ; vmax = log10(vmax)
            # print(q.min(), q.max())
            pc = pcolormesh(x, y, q, vmin=vmin, vmax=vmax, cmap = cmap)
            if qua=='Bcc3':
                qmin = minimum(q.min(), qmin)
                qmax = maximum(q.max(), qmax)
                dx = x[1] - x[0] ;  dy = y[1]-y[0]
                phiBz_plus += maximum(q, 0.).sum() * dx * dy
                phiBz_minus += minimum(q, 0.).sum() * dx * dy
                
            if qua=='akin':
                vcurrent = sqrt(xBH**2+yBH**2)
                if iflog:
                    vcurrent = log10(vcurrent)
                # print('vcurrent = ', vcurrent)
                # print('vrange = ', vmin, vmax)
                # print('real range = ', q.min(), q.max())
                contour(x,y,q, levels = [vmin, vmax], colors='w')
                contour(x,y,q, levels = [vcurrent], colors='w', linestyles='dotted')
            if qua=='j' or qua=='cs' or qua=='s' or qua=='v' or qua=='vel3' or qua=='mach' or qua=='akin':
                if (r0.max()>0.5) and (r0.min()<0.5):
                    contour(x,y,r0, levels=[0.1,0.5], colors='k')
            if qua=='j':
                contour(x,y,q, levels=[j0], colors='k')
                qlist.append(q)
                trlist.append(data['r0'][k,kzslice,:,:])
                mlist.append(dm)
            if qua=='v':
                streamplot(x2, y2, v1, v2, color = 'w', density = maximum(2.**(-3+minlev-double(levels[k])), 0.1))
            if domainnet:
                plot([x.min(), x.max()], [y.min(), y.min()], 'g:')
                plot([x.min(), x.max()], [y.max(), y.max()], 'g:')
                plot([x.min(), x.min()], [y.min(), y.max()], 'g:')
                plot([x.max(), x.max()], [y.min(), y.max()], 'g:')
                
        if qua == 'r0':
            q = data[qua][k,:]
            z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
            dx, dy = par.tangent(x3,y3)
            xpar = x3 * dx + y3 * dy
            ypar = x3 * dy - y3 * dx
            w = (q>qcutoff)
            if w.sum()>0:
                if (ctr==0):
                    meanx = (q*xpar)[w].sum()
                    meany = (q*ypar)[w].sum()
                    meanz = (q*z3)[w].sum()
                    dispx = ((q*xpar**2)[w]).sum()
                    dispy = ((q*ypar**2)[w]).sum()
                    dispz = ((q*z3**2)[w]).sum()
                    normq = q[w].sum()
                else:
                    meanx += (q*xpar)[w].sum()
                    meany += (q*ypar)[w].sum()
                    meanz += (q*z3)[w].sum()
                    dispx += ((q*xpar**2)[w]).sum()
                    dispy += ((q*ypar**2)[w]).sum()
                    dispz += ((q*z3**2)[w]).sum()
                    normq += q[w].sum()
                ctr+=1

    if ifcbar:
        cb = colorbar(pc)
        if qua=='mach':
            cb.set_label(r'$v_z/c_{\rm s}$', fontsize=12*figscale)
        elif qua=='Bcc3':
            cb.set_label(r'$B_z$', fontsize=14*figscale)
        elif qua=='gtest':
            if iflog is False:
                cb.set_label(r'$g \rho / \nabla P$', fontsize=14*figscale)
            else:
                cb.set_label(r'$\log_{10}\left( g \rho / \nabla P\right)$', fontsize=14*figscale)
        elif qua=='rho':
            if iflog:
                cb.set_label(r'$\log_{10}\rho$', fontsize=12*figscale)
            else:
                cb.set_label(r'$\rho$', fontsize=12*figscale)
        else:
            cb.set_label(r' '+qua, fontsize=12*figscale)
            
    rtmp = arange(1000)/1000.
    w = ((rtmp * xBH) >= xmin) * ((rtmp * xBH) <= xmax) * ((rtmp * yBH) >= ymin) * ((rtmp * yBH) <= ymax)
    print(w.sum())
    plot(rtmp[w] * xBH, rtmp[w] * yBH, 'k-') # direction toward the BH
    # plot([0.,-vxBH], [0.,-vyBH], 'k-')

    xlim(xmin, xmax)  ; ylim(ymin, ymax)
    xlabel(r'$X$, $R_\odot$', fontsize=12*figscale)  ; ylabel(r'$Y$, $R_\odot$', fontsize=12*figscale)
    t = (data['Time']+tcor) *tscale / 24. 
    print(r't = '+str(round(t,2-int(ceil(maximum(log10(t),0)))))+'d, '+'z = '+str(zslice))
    title(r'$t = '+str(round(t,2-int(ceil(maximum(log10(t),0)))))+'$d', fontsize=14*figscale)
    tick_params(labelsize=10*figscale, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=10*figscale, length=1, width=1., which='major', direction = "in")
    if ifcbar:
        fig.set_size_inches(5.*2.* figscale,2.*3.8 * (ymax-ymin)/(xmax-xmin) * figscale)
        # fig.set_size_inches(7.,6. * (ymax-ymin)/(xmax-xmin))
    else:
        fig.set_size_inches(2.*5.* figscale,2.*4.5 * (ymax-ymin)/(xmax-xmin) * figscale)
    
    savefig(dir+'/arawXY'+'{:05d}'.format(nfile)+modifier+'.png', DPI=1000)
    # close('all')
    
    if qua=='vel3':
        mv3 /= norm
        dv3 = dv3/norm - mv3**2 #should we subtract the (presumably, =0) mean?
        return t, mv3, dv3
    
    if qua=='Bcc3':
        print("in the slice Bz = ", qmin, "..", qmax)
        return t, phiBz_plus, phiBz_minus
    
    if qua=='bernoulli':
        print("unbound = ", mass_unbound)
        print("bound = ", mass_bound)
        
        
    if qua == 'j':
        clf()
        scatter(trlist, qlist, s=0.5, c='k')
        plot([0,1], [j0, j0], 'r-')
        xlabel(r'$R_0$') ; ylabel(r'$j$')
        savefig('jsca.png')
        jdist(asarray(qlist), asarray(trlist), asarray(mlist), j0, filename)
    if qua == 'cs':
        clf()
        scatter(trlist, machlist, s=0.5, c='k')
        # plot([0,1], [1., 1.], 'r-')
        yscale('log')
        xlabel(r'$R_0$') ; ylabel(r'$\cal M$')
        savefig('machsca.png')

    
    if qua == 'rho':
        return data['Time']*(tscale+tcor)/24., sqrt(xBH**2+yBH**2), totalmass/totalvolume
    if qua == 'r0':
        meanx /= normq ; meany /= normq ; meanz /= normq
        dispx = sqrt(dispx / normq - meanx**2)
        dispy = sqrt(dispy / normq - meany**2)
        dispz = sqrt(dispz / normq - meanz**2)

        '''
        xmin = x[data[qua]>0.5].min()
        xmax = x[data[qua]>0.5].max()
        ymin = y[data[qua]>0.5].min()
        ymax = y[data[qua]>0.5].max()
        zmin = z[data[qua]>0.5].min()
        zmax = z[data[qua]>0.5].max()
        dispx = (x**2*data[qua]).mean()
        dispy = (y**2*data[qua]).mean()
        dispz = (z**2*data[qua]).mean()
        '''
        
        
        return t, dispx, dispy, dispz
    if qua=='akin':
        print("akin range = ", qmin, qmax)
        
    if qua=='beta':
        print("min beta = ", minbeta)
    
def rawset_starframe(n1, n2, ddir='C1D_M3', qua='rho', prefix = 'pois.prim', tcor = 0., figscale = 2, signflip = False, step = 1, rcutoff = 0.9):
    
    if qua=='vel3':
        t = []
        dv = []
        mv = []
        rBH = []
        
        fout = open(ddir+"/dv.dat","w")    
        fout.write("# t   dv   vk \n")        
    elif qua=='Bcc3':
        t = []
        Phi = []
        dPhi = []
        fout = open(ddir+"/phibz.dat","w")            
        fout.write("# t   Phi1  Phi2 \n")
    elif qua=='rho':
        t = []
        r = []
        rho = []
        fout = open(ddir+"/rhomean.dat","w")            
        fout.write("# t  R rhomean \n")
        
    
    for k in arange((n2-n1)/step, dtype=int)*step+n1:
        filename = ddir+'/'+prefix+'.'+'{:05d}'.format(k)+'.athdf'
        if exists(filename):
            if qua == 'vel3':
                ttmp, mvtmp, dvtmp = rawplot_starframe(k, qua = qua, minlev = 0, maxlev=6, zslice = 0.0, dir = ddir, ifcbar=True, iflog=False, vrange = [-1e-2,1e-2], prefix = prefix, tcor = tcor, figscale = figscale)
                t.append(ttmp)
                mv.append(mvtmp)
                dv.append(dvtmp)
                xBH, yBH = par.BHcoords(ttmp)
                rBH.append(sqrt(xBH**2+yBH))
                vktmp = sqrt(par.addmass / sqrt(xBH**2+yBH))
                fout.write(str(ttmp)+" "+str(mvtmp)+" "+str(dvtmp)+" "+str(vktmp)+"\n")
                print("file "+str(k)+": ", str(ttmp)+" "+str(dvtmp)+"\n")
            elif qua == 'Bcc3':
                ttmp, Phi1, Phi2 = rawplot_starframe(k, qua = qua, minlev = 0, maxlev=6, zslice = 0.1, dir = ddir, ifcbar=True, iflog=False, iflinear=True, vrange = [-1e-6,1.e-6], prefix = prefix, tcor = tcor, figscale=figscale, signflip=signflip)
                t.append(ttmp)
                Phi.append((Phi1-Phi2)/2.)
                dPhi.append(Phi1+Phi2)
                fout.write(str(ttmp)+" "+str(Phi1)+" "+str(Phi2)+"\n")
                print("file "+str(k)+": ", str(ttmp)+" "+str((Phi1-Phi2)/2.)+"\n")
            elif qua == 'rho':
                ttmp, rtmp, rhotmp = rawplot_starframe(k, qua = qua, minlev = 0, maxlev=6, zslice = 0.1, dir = ddir, ifcbar=True, iflog=True, iflinear=True, vrange = [1e-10,1.e-6], prefix = prefix, tcor = tcor, figscale=figscale, rcutoff = rcutoff)
                t.append(ttmp) ; r.append(rtmp) ;  rho.append(rhotmp)
            else:
                rawplot_starframe(k, qua = qua, minlev = 0, maxlev=6, zslice = 0.0, dir = ddir, ifcbar=True, iflog=True, vrange = [1e-10,1.e-3], prefix = prefix, tcor = tcor, figscale = figscale)
            
    if qua=='vel3':
        fout.flush()
        fout.close()
        
        rBH = asarray(rBH)
        
        vk = sqrt(par.addmass / rBH)
    
        clf()
        plot(t, sqrt(dv)/vk, '.k', label=r'$\Delta v $')
        plot(t, mv/vk, 'bx', label=r'$\langle v \rangle$')
        xlabel(r'$t$') ; ylabel(r'$\Delta v / v_{\rm K}(R)$')
        yscale('log')
        savefig(ddir+'/dv.png')
    
    if qua=='Bcc3':
        clf()
        plot(t, Phi, 'k-')
        plot(t, dPhi, 'r:')
        xlabel(r'$t$') ; ylabel(r'$\Phi$')
        # yscale('log')
        savefig(ddir+'/dv.png')
    if qua=='rho':
        r = asarray(r)  ;  rho = asarray(rho) 
        rt = par.rstar * (par.addmass / par.mstar)**(1./3.)
        # t is already normalized        
        clf()
        scatter(r/rt, rho/(par.addmass/r**3), c = t)
        cb = colorbar()
        cb.set_label(r'$t$, d')
        plot([par.rper/rt, r.max()/rt], [1.,1.], 'k:')
        xlabel(r'$R/R_{\rm t}$') ; ylabel(r'$\rho/\rho_{\rm BH}$')
        yscale('log')
        savefig('rhomean.png')
        show()        
        # ASCII output:
        fout = open(ddir+'/rhomean.dat', 'w+')
        fout.write('# t R rho \n')
        
        for k in arange(size(t)):
            fout.write(str(t[k])+' '+str(r[k])+' '+str(rho[k])+'\n')
            print(str(t[k])+' '+str(r[k])+' '+str(rho[k]))
        fout.flush()
        fout.close()

def rho_coughlinplot(ddirs):
    '''
    combines several mean-density datafiles to reproduce Fig. 5 from Coughlin et al.(2020), arxiv 2008.12304
    '''
    
    rt = par.rstar * (par.addmass / par.mstar)**(1./3.)
        
    ctr=0
    
    for ddir in ddirs:
        filename = ddir+'/rhomean.dat'
        
        lines = loadtxt(filename)
        if ctr == 0:
            t = lines[:,0] ; r = lines[:,1] ; rho = lines[:,2]
        else: 
            t = concatenate([lines[:,0], t]) ; r = concatenate([lines[:,1], r]) ; rho = concatenate([lines[:,2], rho])
        ctr+=1
        
    scatter(r/rt, rho/(par.addmass/r**3), c = log10(t))
    
    cb = colorbar()
    cb.set_label(r'$\log_{10}t/{\rm d}$')
        
    plot([par.rper/rt, r.max()/rt], [1.,1.], 'k:')

    xlabel(r'$R/R_{\rm t}$') ; ylabel(r'$\rho/\rho_{\rm BH}$')
    yscale('log')  ; xscale('log')
    savefig('rhomeanall.png')
    savefig('rhomeanall.pdf')
    show()
        
def rawplot_array(narr, ddirs = 'SD3', qua = 'rho', minlev = 1, rmax = None, vrange = [-8., 0.], vcut = -8., iflog = True, prefixes = 'pois.prim', tcors = None, xrange = None, yrange = None, figscale = 1.0, bhswitch = None, rescale = None):
    '''
    
    bhswitch controls the shift of the coordinate frame 
    '''
    if rmax is None:
        rmax = 100.
    
    nnarr = size(narr)
    
    if size(ddirs) < 1:
        ddirs = [ddirs] * nnarr
    if size(prefixes) < 1:
        prefixes = [prefixes] * nnarr
    # print(ddirs)
    
    if tcors is None:
        tcors = zeros(nnarr)
    
    nu0 = 0.
    zslice = 0.
    
    # xmin = 0. ; ymin = 0. ; xmax = 0. ; ymax = 0.
    xmin = None ; ymin = None ; xmax = None ; ymax = None
    
    clf()
    fig, ax  = subplots()
    plot([0.], [0.], 'ok', markersize=20)
    
    ctr = 0
    
    for k in narr:
        filename = ddirs[ctr]+'/'+prefixes[ctr]+'.'+'{:05d}'.format(k)+'.athdf'
        data = athena_read.athdf(filename, quantities = [qua,'r0'], raw = True)
        levels = data['Levels']
        nlevels = size(levels)
        t = data['Time'] + tcors[ctr]
        nu = par.anomaly_from_time(t-par.tper)
        # dx = -(sin(nu)+sin(nu0))/sqrt(1.+cos(nu+nu0))
        # dy = (cos(nu)+cos(nu0))/sqrt(1.+cos(nu+nu0))
        xBH, yBH = par.BHcoords(t)
        
        if bhswitch is not None:
            if bhswitch[ctr]:
                xstar = -xBH ; ystar = -yBH
                xBH = 0.
                yBH = 0.
                
        print(xBH, yBH)
        rBH = sqrt(xBH**2+yBH**2)
        # vxBH = dx * sqrt(par.addmass / rBH)
        # vyBH = dy * sqrt(par.addmass / rBH)
                
        xmin_snapshot = -xBH ; xmax_snapshot = -xBH
        ymin_snapshot = -yBH ; ymax_snapshot = -yBH
        # zmin_snapshot = 0. ; zmax_snapshot = 0.
            
        if k == narr[0]:
            # drawing the original orbit
            nphi = 1000
            phitmp = ((arange(nphi)+0.5)/double(nphi)-0.5) * 2. * pi
            # f0 = arctan2(yBH,xBH)
            rtmp = 2. * par.rper / (1.+cos(phitmp))
            xtmp = -rtmp * cos(phitmp) #  + xBH
            ytmp = -rtmp * sin(phitmp) # + yBH
            w = (rtmp < rmax)
            # print(w.sum())
            plot(xtmp, ytmp, 'k:')

        # now loading the actual data
        for kl in arange(nlevels):
            z = data['x3v'][kl,:]
            dz = z[1]-z[0] #data['x3f'][k,1]-data['x3f'][k,0]
            if (levels[kl]>=minlev) and (z.max() >= (zslice-dz))*(z.min() <= (zslice+dz)):
                kzslice = abs(z-zslice).argmin()
                x = data['x1v'][kl,:] - xBH
                y = data['x2v'][kl,:] - yBH
                dx = x[1]-x[0]
                dy = y[1]-y[0] # data['x2f'][k,1]-data['x2f'][k,0]
                q = data[qua][kl,kzslice,:,:]
                r0 = data['r0'][kl,kzslice,:,:]

                if rescale is not None:
                    q *= rescale[ctr]
                
                q = ma.masked_array(q, mask=(q<10.**(vcut)))
                
                if iflog:
                    pcolormesh(x, y, log10(q), vmin=vrange[0], vmax=vrange[1])
                else:
                    pcolormesh(x, y, q, vmin=vrange[0], vmax=vrange[1])
                
                xmin_snapshot = minimum(x.min(), xmin_snapshot)
                xmax_snapshot = maximum(x.max(), xmax_snapshot)
                ymin_snapshot = minimum(y.min(), ymin_snapshot)
                ymax_snapshot = maximum(y.max(), ymax_snapshot)
                
                if xmin is None:
                    xmin = x.min()
                else:
                    xmin = minimum(x.min(), xmin)
                if ymin is None:
                    ymin = y.min()
                else:
                    ymin = minimum(y.min(), ymin)
                if xmax is None:
                    xmax = x.max()
                else:
                    xmax = maximum(x.max(), xmax)
                if ymax is None:
                    ymax = y.max()
                else:
                    ymax = maximum(y.max(), ymax)
        plot(-xBH, -yBH, 'xk')
        if bhswitch is None:
            text(-xBH+5*dx+10., -yBH-dy*10.-20., r'$t = '+str(round((data['Time']-par.tper+tcors[ctr])*tscale/24,2-int(ceil(maximum(log10((data['Time'])*tscale/24.),1)))))+'$d', fontsize=12)
        if bhswitch is not None:
            if bhswitch[ctr]:
                text(xstar+5*dx + 10, ystar-10.*dx - 20., r'$t = '+str(round((data['Time']-par.tper+tcors[ctr])*tscale/24,2-int(ceil(maximum(log10((data['Time'])*tscale/24.),1)))))+'$d', fontsize=12)
            else:
                text(-xBH+5*dx + 10, -yBH-10.*dx - 20., r'$t = '+str(round((data['Time']-par.tper+tcors[ctr])*tscale/24,2-int(ceil(maximum(log10((data['Time'])*tscale/24.),1)))))+'$d', fontsize=12)
        plot([xmin_snapshot, xmin_snapshot], [ymin_snapshot, ymax_snapshot], 'g:')
        plot([xmax_snapshot, xmax_snapshot], [ymin_snapshot, ymax_snapshot], 'g:')
        plot([xmin_snapshot, xmax_snapshot], [ymin_snapshot, ymin_snapshot], 'g:')
        plot([xmin_snapshot, xmax_snapshot], [ymax_snapshot, ymax_snapshot], 'g:')
        ctr+= 1
            
    cb = colorbar(aspect=50, pad = 0.02)
    cb.set_label(r'$\log_{10}\rho$ $[M_\odot \, R_\odot^{-3}]$', fontsize=14)
    
    xlim(xmin, xmax)  ; ylim(ymin, ymax)
    
    if xrange is not None:
        xlim(xrange[0], xrange[1])
    if yrange is not None:
        ylim(yrange[0], yrange[1])
    
    tick_params(axis='both', which='major', labelsize=14, direction='in')
    tick_params(axis='both', which='minor', labelsize=14, direction='in')
    xlabel(r'$X$, $R_\odot$', fontsize=16)  ; ylabel(r'$Y$, $R_\odot$', fontsize=16)
    # title(r't = '+str(round(data['Time'],2-int(ceil(maximum(log10(data['Time']),1)))))+', '+'z = '+str(zslice))
    fig.set_size_inches(12. * figscale, 8. * (ymax-ymin)/(xmax-xmin) * figscale)
    ax.set_aspect('equal')
    savefig('arawarray.png', DPI=600)
    savefig('arawarray.pdf')
    show()
    # close('all')

# cube interpolation:
    
def cubeset_starframe(nfile, xrange = [-100., 100.], yrange = [-100., 100.], zrange = [-100., 100.], ddir='CE1D', nx = 100, ny = 101, nz = 102):
    
    qar = ['rho', 'press', 'r0', 'Bcc1', 'Bcc2', 'Bcc3']
    
    for qua in qar:
        unicube_starframe(nfile, ddir=ddir, qua=qua, xrange=xrange, yrange=yrange, zrange=zrange, nz=nz, nx=nx, ny=ny)
    
    
def unicube_starframe(nfile, xrange = [-100., 100.], yrange = [-100., 100.], zrange = [-100., 100.], qua = 'rho', nx = 100, ny = 101, nz = 102, ddir = 'CE1D', minlev = 0):
    '''
    makes a uniform low-resolution datacube out of an AMR snapshot
    '''
    filename = ddir+'/pois.prim.'+'{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, quantities = [qua], raw = True)

    levels = data['Levels']
    # first coordinate is everywhere the number of the volume
    nlevels = size(levels)

    qout = zeros([nx,ny,nz])
    dqout = zeros([nx,ny,nz])
    nout = zeros([nx,ny,nz])
    
    xout = (xrange[1]-xrange[0])*arange(nx)/double(nx-1)+xrange[0]
    yout = (yrange[1]-yrange[0])*arange(ny)/double(ny-1)+yrange[0]
    zout = (zrange[1]-zrange[0])*arange(nz)/double(nz-1)+zrange[0]

    dxout = (xrange[1]-xrange[0])/double(nx-1) * 0.5
    dyout = (yrange[1]-yrange[0])/double(ny-1) * 0.5
    dzout = (zrange[1]-zrange[0])/double(nz-1) * 0.5

    print("nlevels = ",nlevels)
    
    hfile = h5py.File(filename+'_'+qua+'_tabbox.hdf5', 'w')
    glo = hfile.create_group('globals')
    glo.attrs['Time'] = data['Time']
    xBH, yBH = par.BHcoords(data['Time'])
    glo.attrs['xBH'] = xBH  ;  glo.attrs['yBH'] = yBH
    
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
            q = data[qua][l,:]
            for i in arange(nx):
                if (x.max() >= (xout[i]-dxout)) and (x.min() <= (xout[i]+dxout)):
                    for j in arange(ny):
                        if (y.max() >= (yout[j]-dyout)) and (y.min() <= (yout[j]+dyout)):
                            for k in arange(nz):
                                if (z.max() >= (zout[k]-dzout)) and (z.min() <= (zout[k]+dzout)):
                                    wout = (x3 >= (xout[i]-dxout)) * (x3 <= (xout[i]+dxout)) * \
                                           (y3 >= (yout[j]-dyout)) * (y3 <= (yout[j]+dyout)) * \
                                           (z3 >= (zout[k]-dzout)) * (z3 <= (zout[k]+dzout))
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
    
def plotbox_starframe(nfile, qua = 'rho', nslices = 3, ddir = 'CE1D', vrange=[-1e-9, 1e-9], iflog=False, zrange = None):
    
    filename = ddir+'/pois.prim.'+'{:05d}'.format(nfile)+'.athdf'
    hfile = h5py.File(filename+'_'+qua+'_tabbox.hdf5', 'r')
    
    geom=hfile["geometry"]
    glo=hfile["globals"]
    x = geom['x'][:] ; y = geom['y'][:]  ; z = geom['z'][:]
    
    x2, y2 = meshgrid(x,y)

    print(hfile[qua][qua])
    
    q = hfile[qua][qua][:]
    n = hfile[qua]['npoints'][:]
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
            pc = pcolormesh(x, y, transpose(squeeze(log10(q[:,:, kz]))), vmin= log10(vrange[0]), vmax=log10(vrange[1]))
        else:
            pc = pcolormesh(x, y, transpose(squeeze(q[:,:, kz])), vmin= vrange[0], vmax=vrange[1])
        contour(x,y,transpose((n[:,:, kz])), levels=[1])
        title(r"$z = "+str(round(zslices[k], 3))+"$")
    colorbar(pc)
    fig.set_size_inches(4.*nslices, 4.)
    savefig('plotbox.png')

# spread module:
def spreads_starframe(nfile, minlev = 0, ddir = 'SD3', qt = 0., qcutoff = 0.5, dispshow = True, rspan=50., prefix = 'pois'):
    '''
    outputs the spatial dispersions of the region with tracer > 1/2 along the principal axes
    qt is quantile for the distribution, 0 corresponds to min/max values
    quantile does not work correctly, only qt=0!
    '''
    filename = ddir+'/'+prefix+'.prim.'+'{:05d}'.format(nfile)+'.athdf'
    qua = 'r0'
    data = athena_read.athdf(filename, quantities = [qua], raw = True)

    time = data['Time']
    
    levels = data['Levels']
    nlevels = size(levels)
    
    normq = 0.
    meanx = 0. ; meany = 0. ; meanz = 0.
    dispx = 0. ; dispy = 0. ; dispz = 0.
    covxy = 0. ; covyz = 0. ; covzx = 0.

    xBH, yBH = par.BHcoords(time)
    
    xstar = 0. ; ystar = 0.
    
    ctr = 0
    
    if dispshow:
        clf()
        fig, (ax_xy, ax_xz) = subplots(2,1)
        # ax_xy.set_title('XY')
        #        ax_yz.set_title('YZ')
        # ax_xz.set_title('XZ')
        ax_xy.set_xlabel(r'$X$, $R_\odot$') ;   ax_xy.set_ylabel(r'$Y$, $R_\odot$')
        # ax_yz.set_xlabel('Y') ;   ax_yz.set_ylabel('Z')
        ax_xz.set_ylabel(r'$Z$, $R_\odot$') ;   ax_xz.set_xlabel(r'$X$, $R_\odot$')

    for k in arange(nlevels):
        if (levels[k]>=minlev):
            x = data['x1v'][k,:]
            y = data['x2v'][k,:]
            z = data['x3v'][k,:]
            dx = x[1]-x[0] ; dy = y[1]-y[0] ; dz = z[1]-z[0]
            q = data[qua][k,:]
            z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
            w = (q>qcutoff)
            if w.sum()>0:
                if dispshow:
                    if (z.min()<=rspan) and (z.max() >= (-rspan)) and (x.min() <= (xstar+rspan)) and (x.max() >=(xstar-rspan)) and (y.min() <= (ystar+rspan)) and (y.max() >= (ystar-rspan)):
                        kzslice = int(rint(-z.min()/dz))
                        if (kzslice>=0) and (kzslice < size(z)):
                            pxy = ax_xy.pcolormesh(x3[kzslice,:,:], y3[kzslice,:,:], q[kzslice,:,:], vmin=0., vmax=1.)
                        # kxslice = int(rint((xstar-x.min())/dx))
                        #  if (kxslice>=0) and (kxslice < size(x)):
                        #     pyz = ax_yz.pcolormesh(y3[:,:,kxslice], z3[:,:,kxslice], q[:,:,kxslice], vmin=0., vmax=1.)
                        kyslice = int(rint((ystar-y.min())/dy))
                        if (kyslice>=0) and (kyslice < size(y)):
                            pzx = ax_xz.pcolormesh(x3[:,kyslice,:], z3[:,kyslice,:], q[:,kyslice,:], vmin=0., vmax=1.)
                if (ctr==0):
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

    # print("acov = ", acov)
    
    # print("eigenvalues = ", eigval)
    # print("eigenvectors = ", eigvec)
    
    if dispshow:
        ax_xy.plot([xstar, xstar+sqrt(eigval[0])*eigvec[0][0]], [ystar, ystar+sqrt(eigval[0])*eigvec[0][1]], 'k-')
        ax_xy.plot([xstar, xstar+sqrt(eigval[1])*eigvec[1][0]], [ystar, ystar+sqrt(eigval[1])*eigvec[1][1]], 'r-')
        ax_xy.plot([xstar, xstar+sqrt(eigval[2])*eigvec[2][0]], [ystar, ystar+sqrt(eigval[2])*eigvec[2][1]], 'b-')
        # ax_yz.plot([ystar, ystar+sqrt(eigval[0])*eigvec[0][1]], [0, sqrt(eigval[0])*eigvec[0][2]], 'k-')
        # ax_yz.plot([ystar, ystar+sqrt(eigval[1])*eigvec[1][1]], [0, sqrt(eigval[1])*eigvec[1][2]], 'r-')
        # ax_yz.plot([ystar, ystar+sqrt(eigval[2])*eigvec[2][1]], [0, sqrt(eigval[2])*eigvec[2][2]], 'b-')
        ax_xz.plot([xstar, xstar+sqrt(eigval[0])*eigvec[0][0]], [0., sqrt(eigval[0])*eigvec[0][2]], 'k-')
        ax_xz.plot([xstar, xstar+sqrt(eigval[1])*eigvec[1][0]], [0., sqrt(eigval[1])*eigvec[1][2]], 'r-')
        ax_xz.plot([xstar, xstar+sqrt(eigval[2])*eigvec[2][0]], [0., sqrt(eigval[2])*eigvec[2][2]], 'b-')
        # dx = -(sin(nu)+sin(nu0))/sqrt(1.+cos(nu+nu0))
        # dy = (cos(nu)+cos(nu0))/sqrt(1.+cos(nu+nu0))

        dx, dy = par.tangent(xBH, yBH, f0=0.)
        ax_xy.plot([0.,-dx*rspan/2.], [0.,-dy*rspan/2.], 'm--')
        
        ax_xy.set_xlim(xstar-rspan, xstar+rspan) ;    ax_xy.set_ylim(ystar-rspan, ystar+rspan)
        # ax_yz.set_xlim(ystar-rspan, ystar+rspan) ;    ax_yz.set_ylim(-rspan, rspan)
        ax_xz.set_ylim(-rspan, rspan) ;   
        ax_xz.set_xlim(xstar-rspan, xstar+rspan)

        fig.set_size_inches(6.,12.)
        savefig(filename+'_eig.png')
    return time, dispx, dispy, dispz, eigval, eigvec

def nspreads_starframe(n1, n2, step = 1, ddir = 'D3C', tcor = 0., prefix = 'pois'):
    
    xsizes = []
    ysizes = []
    zsizes = []
    t = []
    
    vals1 = [] ; vals2 = []  ; vals3 = []
    
    ens = []  ; masses = [] ; volumes = [] ; gbetas = []
    
    fout = open(ddir+'/nspreads.dat', 'w')
    fout.write('#  time  Xsize  Ysize  Zsize\n')
    foutv = open(ddir+'/nspreads_eig.dat', 'w')
    foutv.write('#  time R val1 val2 val3 \n')
    
    for k in arange(int((n2-n1)/step))*step+n1:
        time, dx, dy, dz, eigval, eigvec = spreads_starframe(k, minlev = 0, ddir = ddir, qt=0.0, qcutoff=0.5, dispshow=False, prefix = prefix)
        time_totals, mass, energy, volume, gbeta = totals(k, ddir=ddir, prefix=prefix)
        print(time, " = ", time_totals)
        ens.append(energy)  ;  masses.append(mass) ;  volumes.append(volume) ; gbetas.append(gbeta)
        # the units of energy are 3.8e48 erg
        # print("eigvec lengths: ", (eigvec[0]**2).sum(), (eigvec[1]**2).sum(), (eigvec[2]**2).sum())
        xBH, yBH = par.BHcoords(time+tcor)
        rad = sqrt(xBH**2 + yBH**2)
        xsizes.append(sqrt(dx))   # xrange[1]-xrange[0])
        ysizes.append(sqrt(dy))   # yrange[1]-yrange[0])
        zsizes.append(sqrt(dz))   # zrange[1]-zrange[0])
        t.append(time)
        fout.write(str(time)+' '+str(dx)+' '+str(dy)+' '+str(dz)+'\n')
        # order of eigenvectors:
        # third should be vertical
        i3 = abs(eigvec[:][2]).argmax()
        dx, dy = par.tangent(xBH, yBH, f0=0.)
        tangebility = abs(eigvec[:][0] * dx + eigvec[:][1]*dy)
        i1 = tangebility.argmax()
        i2 = third(i1, i3)
        print("k = ", k)
        print("i1 = ", i1, "; i2 = ", i2, "; i3 = ", i3)
        vals1.append(sqrt(eigval[i1])) ; vals2.append(sqrt(eigval[i2])) ; vals3.append(sqrt(eigval[i3]))
        foutv.write(str(time)+' '+str(rad)+' '+str(eigval[i1])+' '+str(eigval[i2])+' '+str(eigval[i3])+'\n')
        eigvec_prev = eigvec
    
    fout.flush()
    fout.close()
    foutv.flush()
    foutv.close()
    
    clf()
    plot(t, vals1, '-r', label=r'$\lambda_1$')
    plot(t, vals2, '-g', label=r'$\lambda_2$')
    plot(t, vals3, '-b', label=r'$\lambda_3$')
    plot(t, xsizes, ':r', label=r'$\Delta X$')
    plot(t, ysizes, ':g', label=r'$\Delta Y$')
    plot(t, zsizes, ':b', label=r'$\Delta Z$')
        
    legend()
    xlabel(r'$t$')
    ylabel(r'linear size, $R_\odot$')
    savefig('Snspreads.png')
    
    ens = asarray(ens)  ; masses = asarray(masses) ; volumes = asarray(volumes) ; gbetas = asarray(gbetas)
    
    # luminosity estimate in erg/s
    # conversion factor cGMsun/varkappa ~= 3.7895e+36
    
    t = asarray(t)
    vals1 = asarray(vals1) ; vals2 = asarray(vals2)  ; vals3 = asarray(vals3)
    
    altvolumes = vals1 * vals2 * vals3 # vals are already (RMS) sizes
    
    # reff = 1./(1./vals1 + 1./vals2 + 1./vals3)
    
    lum = 1./3. * ens * (1.-gbetas) / masses  * volumes * (1./vals1**2+1./vals2**2+1./vals3**2) * 3.7895e-9 # in 1e45erg/s units
    
    lsun = 3.826e-12
    
    rstar = 10. # initial star radius in Rsun
    mstar = 3.0
    lstar = mstar * 3.7895e-9 * 4. * pi / 3. * (1.-gbetas[0])
    
    t += tcor
    
    t *= tscale / 24. # now in days

    astar = 2. * (vals1*vals2 + vals2*vals3 + vals3*vals1)
    teff = (lum / astar)**0.25 * 7.76771e6
    
    # radiated energy
    ens1 = cumtrapz(lum, x = t * tscale * 3.6, initial=0.) # the result should be in 1e48 erg units
    
    clf()
    fig, ax = subplots()
    subplot(311)
    plot(t, lum/lsun, 'k.')
    plot(t, lum*0. + lstar/lsun, 'r:')
    plot([par.tper *tscale / 24., par.tper * tscale / 24.], [lum.min()/lsun, lum.max()/lsun], 'g:')
    yscale('log')
    xlabel(r'$t$, d', fontsize=18)
    #    ylabel(r'$L$, $10^{45}$ erg s$^{-1}$', fontsize=16)
    ylabel(r'$L$, $L_\odot$', fontsize=16)
    tick_params(axis='both', which='major', labelsize=14)
    tick_params(axis='both', which='minor', labelsize=14)
    subplot(312)
    plot(t, ens*3.8, 'k.')
    plot(t, ens * (1.-gbetas) * 3.8, 'ko')
    plot(t, ens1, 'rx')
    plot([par.tper *tscale / 24., par.tper * tscale / 24.], [ens.min()*3.8, ens.max()*3.8], 'g:')
    ylim((ens*(1.-gbetas)).min()*3.8, (ens).max()*3.8)
    yscale('log')
    xlabel(r'$t$, d', fontsize=18)
    ylabel(r'$E$, $10^{48}$erg', fontsize=18)
    tick_params(axis='both', which='major', labelsize=14)
    tick_params(axis='both', which='minor', labelsize=14)
    subplot(313)
    plot(t, teff, 'k.')
    plot([par.tper * tscale / 24., par.tper * tscale / 24.], [teff.min(), teff.max()], 'g:')
    xlabel(r'$t$, d', fontsize=18)
    ylabel(r'$T_{\rm eff}$, K', fontsize=18)
    tick_params(axis='both', which='major', labelsize=14)
    tick_params(axis='both', which='minor', labelsize=14)
    fig.set_size_inches(8.,18.)
    fig.tight_layout()
    savefig('lumest.png')
    clf()
    plot(t, volumes, 'k-', label='$V(r_0 > 0.5)$')
    plot(t, altvolumes * 8., 'b:', label='$\lambda_1 \lambda_2 \lambda_3$')
    legend()
    yscale('log')
    xlabel(r'$t$, d', fontsize=18)
    ylabel(r'$V$, $R_\odot^3$', fontsize=18)
    tick_params(axis='both', which='major', labelsize=14)
    tick_params(axis='both', which='minor', labelsize=14)
    fig.set_size_inches(8.,6.)
    savefig('volest.png')
    
    # ASCII output
    
    fout = open(ddir+'/lens.dat', 'w')
    fout.write('# t[d] lum[10^{45}erg/s] ens[10^{48}erg] betag volume \n')
    for k in arange(size(t)):
        fout.write(str(t[k])+' '+str(lum[k])+' '+str(ens[k])+' '+str(gbetas[k])+' '+str(volumes[k])+'\n')
    fout.flush()
    fout.close()

def spreadshow_starframe(dirs, t0 = 20., xyzspreads = False, tcors = None, boxlimits = None):
    '''
    reads some eigenvalue arrays, plots them, compares to power laws
    '''
        
    ndirs = size(dirs)
    
    if tcors is None:
        tcors = zeros(ndirs)
    
    clf()
    fig = figure()
    
    for k in arange(ndirs):
        lines = loadtxt(dirs[k]+'/nspreads_eig.dat')
        lines_lv = loadtxt(dirs[k]+'/totallist.dat')
        if xyzspreads:
            lines_xyz = loadtxt(dirs[k]+'/nspreads.dat')
        if k == 0:
            time = lines[:,0]+tcors[k] ; rad = lines[:,1]
            eig1 = lines[:,2] ; eig2 = lines[:,3] ; eig3 = lines[:,4]
            time_vol = lines_lv[:,0]+tcors[k] ; mass = lines_lv[:,1] ; energy = lines_lv[:,2] ; volume = lines_lv[:,3] ; gbeta = lines_lv[:,4]
            if xyzspreads:
                time_dx = lines[:,0]
                dx = lines[:,1] ; dy = lines[:,2] ; dz = lines[:,3]
        else:
            time = concatenate([time, lines[:,0]+tcors[k]])
            rad = concatenate([rad, lines[:,1]])
            eig1 = concatenate([eig1, lines[:,2]])
            eig2 = concatenate([eig2, lines[:,3]])
            eig3 = concatenate([eig3, lines[:,4]])
            time_vol = concatenate([time_vol, lines_lv[:,0]+tcors[k]]) ; mass = concatenate([mass,lines_lv[:,1]]) ; energy = concatenate([energy, lines_lv[:,2]]) ; volume = concatenate([volume, lines_lv[:,3]]) ; gbeta = concatenate([gbeta, lines_lv[:,4]])
        
        vals1 = sqrt(lines[:,2]) ;  vals2 = sqrt(lines[:,3]) ; vals3 = sqrt(lines[:,4])  # from dispersion to extent
        if k==0:
            plot((lines[:,0]+tcors[k]-par.tper*0.)*tscale/24., vals1, 'k.')
            plot((lines[:,0]+tcors[k]-par.tper*0.)*tscale/24., vals2, 'rd')
            plot((lines[:,0]+tcors[k]-par.tper*0.)*tscale/24., vals3, 'gs')
            if boxlimits is not None:
                plot((lines[:,0]+tcors[k]-par.tper*0.)*tscale/24., vals1*0.+boxlimits[k], 'g:')
        else:
            plot((lines[:,0]+tcors[k]-par.tper*0.)*tscale/24., vals1, 'k.', mfc = 'none')
            plot((lines[:,0]+tcors[k]-par.tper*0.)*tscale/24., vals2, 'rd', mfc = 'none')
            plot((lines[:,0]+tcors[k]-par.tper*0.)*tscale/24., vals3, 'gs', mfc = 'none')
            if boxlimits is not None:
                plot((lines[:,0]+tcors[k]-par.tper*0.)*tscale/24., vals1*0.+boxlimits[k], 'g:')
        plot((lines[:,0]+tcors[k]-par.tper*0.)*tscale/24., lines[:,1], 'm-.')

    plot([par.tper*tscale/24., par.tper*tscale/24.], [1.,1000.], 'b--')
    yscale('log') ; xscale('log')
    xlabel(r'$t$, d', fontsize=14) ; ylabel(r'sizes, R$_\odot$', fontsize=14)
    tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    xlim(.5, time.max()*tscale/24.)
    fig.set_size_inches(14.,6.)
    savefig('Tspreadshow_paper.png')
    savefig('Tspreadshow_paper.pdf')
    show()
    
    trescaled = (time-par.tper)*tscale
    print(trescaled)
    # wfit = (rad > 100.) * (rad<200.)
    wfit = (trescaled > t0) # * (trescaled < 20.)
    print(wfit.sum(), 'points for fitting')
    print('range in radius:', rad[wfit].min(), rad[wfit].max())
    pfit, cov = polyfit(log(rad[wfit]), 0.5*log(eig1*eig2*eig3)[wfit], 1, cov=True)
    pfit1, cov1 = polyfit(log(rad[wfit]), 0.5*log(eig1)[wfit], 1, cov=True)
    pfit2, cov2 = polyfit(log(rad[wfit]), 0.5*log(eig2)[wfit], 1, cov=True)
    pfit3, cov3 = polyfit(log(rad[wfit]), 0.5*log(eig3)[wfit], 1, cov=True)
        
    print("slope ", pfit[0], "+/-", sqrt(cov[0,0]))
    print("slope Eig1 ", pfit1[0], "+/-", sqrt(cov1[0,0]))
    print("slope Eig2 ", pfit2[0], "+/-", sqrt(cov2[0,0]))
    print("slope Eig3 ", pfit3[0], "+/-", sqrt(cov3[0,0]))
    
    # eig1 *= 2.5 ; eig2 *= 2.5 ; eig3 *= 2.5
        
    vals1 = sqrt(eig1*2.5) ;  vals2 = sqrt(eig2*2.5) ; vals3 = sqrt(eig3*2.5)  # from dispersion to extent
    
    vals1fun = interp1d(time, vals1, bounds_error = False)
    vals2fun = interp1d(time, vals2, bounds_error = False)
    vals3fun = interp1d(time, vals3, bounds_error = False)
        
    lum = energy * (1.-gbeta) / mass * volume * (1./vals1fun(time_vol)**2+1./vals2fun(time_vol)**2+1./vals3fun(time_vol)**2) * 3.7895e-9 # in 1e45erg/s units
    astar = 2. * (vals1fun(time_vol)*vals2fun(time_vol) + vals2fun(time_vol)*vals3fun(time_vol) + vals3fun(time_vol)*vals1fun(time_vol))
    teff = (lum / astar)**0.25 * 7.76771e6
        
    clf()
    fig = figure()
    plot(rad, sqrt(eig1), 'k-')
    plot(rad, sqrt(eig2), 'r-')
    plot(rad, sqrt(eig3), 'g-')
    plot(rad[wfit], exp(pfit1[0]*log(rad[wfit])+pfit1[1]), 'k:')
    plot(rad[wfit], exp(pfit2[0]*log(rad[wfit])+pfit2[1]), 'r:')
    plot(rad[wfit], exp(pfit3[0]*log(rad[wfit])+pfit3[1]), 'g:')

    xscale('log')  ; yscale('log')
    # plot(rad[wfit], (rad[wfit])**(1.), 'b-.')
    # plot(rad[wfit], (rad[wfit])**(.5), 'b-.')
    xlabel(r'$R$') ; ylabel(r'sizes')
    fig.set_size_inches(12.,6.)
    savefig('Rspreadshow.png')
    
    clf()
    plot(rad, sqrt(eig1*eig2*eig3), 'k.')
    plot(rad[wfit], exp(pfit[0]*log(rad[wfit])+pfit[1]), 'r-')
    xscale('log')  ; yscale('log')
    xlabel(r'$R$') ; ylabel(r'estimated volume')
    savefig('Rspreadshow_v.png')
    
    beta = (par.addmass/mass.mean())**(1./3.) * par.rstar / par.rper
    
    k = 1.0
    
    tk = sqrt(par.rper**3/par.addmass)
    
    tl = 392.264 * beta**(-0.25) / k * mass**(5./12.) * (par.addmass/1.0e6)**(-1./6.) * par.rstar**0.25 
    
    # tl *= sqrt(par.rstar / par.rper) # !!!temporarily
    
    lpeak_shock = 2.68611e-1 * beta**(9./4.) * k * (par.addmass/1.0e6)**(0.5) * mass**(1.25) / par.rstar**1.25 # 1e45 units
    lpeak_star = 2.68611e-3 * sqrt(beta) * k * (par.addmass/1.0e6)**(1./6.) * mass**(19./12.) / par.rstar**1.25 
    
    # lpeak_shock /= sqrt(par.rstar / par.rper) # !!!temporarily
    # lpeak_star /= sqrt(par.rstar / par.rper) # !!!temporarily
    
    uan_shock = 380. * beta**2 * (par.addmass/1.0e6)**(1./6.) * mass**(5./3.) / par.rstar
    uan_star = 3.8 * mass / par.rstar
    
    print("uan = ", uan_star.mean(), "-", uan_shock.mean(), "X 10^{48}erg")
    
    print("beta = ", beta)
    print("fly-by timescale = ", tk*tscale)
    print("tl = ", tl.mean(), "h")
    print("lpeak  = ", lpeak_shock.mean(), "\times 10^{45}erg/s")
    print("lpeak(*)  = ", lpeak_star.mean(), "\times 10^{45}erg/s")
    
    clf()
    fig = figure()
    plot((time-par.tper*0.)*tscale, vals1, 'k:')
    plot((time-par.tper*0.)*tscale, vals2, 'r--')
    plot((time-par.tper*0.)*tscale, vals3, 'g-.')
    if xyzspreads:
        plot((time_dx-par.tper*0.)*tscale, dx, 'ko', mfc = 'none', label='X')
        plot((time_dx-par.tper*0.)*tscale, dy, 'rx', mfc = 'none', label='Y')
        plot((time_dx-par.tper*0.)*tscale, dz, 'gd', mfc = 'none', label='Z')
        legend()
    
    # plot((time-par.tper)*tscale, 2.* abs(1.-3./sqrt(2.))*((time-par.tper)/tk)**(2./3.) * par.rstar, 'b:')
    # plot((time-par.tper)*tscale, 1.* abs(1.-3./sqrt(2.))*((time-par.tper)/tk)**(1./3.) * par.rstar, 'b:')
    plot([par.tper*tscale, par.tper*tscale], [0.,sqrt(eig3.max())], 'g:')
    # plot([0.,0.], [0.,sqrt(eig3.max())], 'k-')
    # xscale('log')  ;
    yscale('log')
    xlabel(r'$t$, h', fontsize=14) ; ylabel(r'sizes, R$_\odot$', fontsize=14)
    tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    # xlim(-5.,100.)
    fig.set_size_inches(10.,5.)
    savefig('Tspreadshow.png')
    left, right = xlim()
    print(left, right)
    up, down = ylim()
    print(down, up)
    
    clf()
    fig = figure()
    plot((time-par.tper)*tscale, vals1*vals2*vals3 * 8., 'k:')
         # sqrt(eig1*eig2*eig3)*4.*pi/3./(0.4)**1.5, 'k:')
    plot((time_vol-par.tper)*tscale, volume, 'b-')
    plot((time_vol-par.tper)*tscale, 8. * k**2 * par.rstar**2 * par.rper *((time_vol-par.tper)/tk), 'r--')
    yscale('log')
    ylim(volume.min()*0.5, volume.max()*1.5)
    xlabel(r'$t$, h', fontsize=14) ; ylabel(r'sizes, R$_\odot$', fontsize=14)
    tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    fig.set_size_inches(10.,5.)
    savefig('Tspreadshow_v.png')
    
    clf()
    fig = figure()
    plot((time-par.tper)*tscale, vals1*vals2*vals3 * 8., 'k:')
         # sqrt(eig1*eig2*eig3)*4.*pi/3./(0.4)**1.5, 'k:')
    plot((time_vol-par.tper)*tscale, volume, 'b-')
    plot((time_vol-par.tper)*tscale, 8. * k**2 * par.rstar**2 * par.rper *((time_vol-par.tper)/tk), 'r--')
    yscale('log')  ;  xscale('log')
    ylim(volume.min()*0.5, volume.max()*1.5)
    xlabel(r'$t$, h', fontsize=14) ; ylabel(r'sizes, R$_\odot$', fontsize=14)
    tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    fig.set_size_inches(10.,5.)
    savefig('Tspreadshow_vlog.png')
    
    t = time_vol * tscale
    
    t = ma.masked_array(t, mask = isnan(lum))
    lum = ma.masked_array(lum, mask=isnan(lum))
    teff = ma.masked_array(teff, mask=isnan(teff))

    # energy lost via radiation:
    elost = cumtrapz(lum, x=t, initial=0) * 3.6 # in 1e48 units, conversion is 1e45 erg/s * 1hour = 3.6e48 erg
    print("Energy lost by radiation = ", elost[isfinite(lum)].max(), "1e48 erg")   
    
    clf()
    fig, ax = subplots()
    subplot(311)
    plot(t, lum * 1e5 , 'k.')
    # plot(t, lum*0. + lum[0] * 1e5, 'r:')
    plot(t, ((t-par.tper*tscale)/tl)**(2./3.) * exp(-((t-par.tper*tscale)/tl)**2./2.) * lpeak_shock * 1e5, 'b-.')
    plot(t, ((t-par.tper*tscale)/tl)**(2./3.) * exp(-((t-par.tper*tscale)/tl)**2./2.) * lpeak_star * 1e5 * (par.rstar / par.rper), 'b--')
    plot([par.tper *tscale, par.tper * tscale], [lum.min() * 1e5, lum.max() * 1e5], 'g:')
    ylim(lum.min()*0.5 * 1e5, lum.max()*1.5 * 1e5)
    yscale('log')
    xlabel(r'$t$, h', fontsize=18)
    #    ylabel(r'$L$, $10^{45}$ erg s$^{-1}$', fontsize=16)
    ylabel(r'$L$, $10^{40}$ erg s$^{-1}$', fontsize=16)
    tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    subplot(312)
    plot(t, energy*3.8, 'k.')
    plot(t, energy * (1.-gbeta)*3.8, 'bo', mfc = 'none')
    plot(t, elost, 'rx')
    plot(t, exp(-((t-par.tper*tscale)/tl)**2./2.) * uan_shock * ((t-par.tper*tscale)/tl)**(-1./3.), 'b-.')
    plot(t, exp(-((t-par.tper*tscale)/tl)**2./2.) * uan_star * ((t-par.tper*tscale)/tl)**(-1./3.) * (par.rstar / par.rper), 'b--')
    plot([par.tper *tscale, par.tper * tscale], [(energy*(1.-gbeta)).min()*0.75, energy.max()*2.*3.8], 'g:')
    ylim((energy*(1.-gbeta)).min()*3.8*0.75, (energy).max()*2.*3.8)
    yscale('log')
    xlabel(r'$t$, h', fontsize=18)
    ylabel(r'$E$, $10^{48}$ erg', fontsize=18)
    tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    subplot(313)
    plot(t, teff, 'ko')
    plot([par.tper * tscale, par.tper * tscale], [teff.min(), teff.max()], 'g:')
    plot([par.tper * tscale, par.tper * tscale], [teff.min(), teff.max()], 'g:')
    xlabel(r'$t$, h', fontsize=18)
    ylabel(r'$T_{\rm eff}$, K', fontsize=18)
    tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    fig.set_size_inches(10.,12.)
    fig.tight_layout()
    savefig('Tlumest.png')
    
    
def radbeta(e, m, v, betacoeff = 3.31553):
    '''
    calculates the gas pressure fraction
    '''
    beta = par.rstar * (par.addmass/par.mstar)**(1./3.) / par.rper
    # print('beta = ', beta)
    bfun = lambda x: x / (1.-x)**0.25 / (1-x/2.)**0.75 - betacoeff * m / v**0.25 / e**0.75
    # * beta**1.5 * (par.addmass / par.mstar)**0.25 * v**0.25 / par.rstar**0.75
    # x**0.25/(1.-x) - betacoeff * beta**1.5 * (par.mstar * par.addmass)**0.25 * e**0.75/m
    
    return root_scalar(bfun, bracket = (1e-8, 1.-1e-8)).root
    
def totals(nfile, ddir = 'D3C', prefix='pois', gad = 5./3.):
    '''
    estimates total energy and mass and mean energy and mass densities
    '''
    filename = ddir+'/'+prefix+'.prim.'+'{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, quantities = ['rho', 'r0', 'press'], raw = True)

    time = data['Time']
    print('t = ', data['Time'])
    
    levels = data['Levels']
    nlevels = size(levels)

    mass = 0. ; eheat = 0. ; volume = 0.
  
    for k in arange(nlevels):
        x = data['x1v'][k,:]
        y = data['x2v'][k,:]
        z = data['x3v'][k,:]
        dx = x[1]-x[0] ; dy = y[1]-y[0] ; dz = z[1]-z[0]

        rfilter = (data['r0'])[k,:,:,:] >= 0.5
        
        # print(shape(rfilter))
        
        if rfilter.sum() > 0:
            mass += ((data['rho'])[k,:,:,:] * rfilter).sum() * dx * dy * dz
            eheat += ((data['press'])[k,:,:,:] * rfilter).sum() * dx * dy * dz
            volume += double(rfilter.sum()) * dx * dy * dz

    eheat /= gad-1.
    
    gbeta = radbeta(eheat, mass, volume)
    
    # print('beta = ', gbeta)
    
    return time, mass, eheat, volume, gbeta

def totals_range(narr, ddir = 'T1C', nocalc=True, gad = 5./3., prefix = 'pois'):
    
    tlist = [] ; mlist = [] ; elist = [] ; vlist = [] ; betalist = []
   

    if nocalc:
        lines = loadtxt(ddir+'/totallist.dat')
        tlist = lines[:,0]  ; mlist = lines[:,1]  ; elist = lines[:,2] ; vlist = lines[:,3] ; betalist = lines[:,4]
    else:
        fout = open(ddir+'/totallist.dat', 'w+')
        fout.write('# time [sqrt(Rsun^3 / GMsun)]  -- mass[Msun]  --   E[GMsun^2/Rsun]  --  V [Rsun^3] --   gas beta\n')
    
        for k in narr:
            time, mass, eheat, volume, gbeta = totals(k, ddir = ddir, prefix=prefix, gad=gad)
            tlist.append(time) ; mlist.append(mass) ; elist.append(eheat) ; vlist.append(volume) ; betalist.append(gbeta)
            print(str(time)+' '+str(mass)+' '+str(eheat)+' '+str(volume)+' '+str(gbeta)+'\n')
            fout.write(str(time)+' '+str(mass)+' '+str(eheat)+' '+str(volume)+' '+str(gbeta)+'\n')
            fout.flush()
        
        fout.close()
     
        tlist = asarray(tlist)
        vlist = asarray(vlist)
        elist = asarray(elist)
        mlist = asarray(mlist)
        
    epoly = 0.18 # why 0.18???
    epoly = elist[0] * 3.8
        
    clf()
    fig = figure()
    plot(tlist * tscale, vlist, '.k')
    plot([par.tper * tscale, par.tper * tscale], [vlist.min(), vlist.max()], 'g:')
    yscale('log')
    xlabel(r'$t$, h', fontsize=14) ;  ylabel(r'$V$, $R_\odot^3$', fontsize=14)
    fig.set_size_inches(8.,5.)
    fig.tight_layout()
    savefig(ddir+'/volumes.png')
    
    clf()
    fig = figure()
    plot(tlist * tscale, mlist, '.k')
    plot([par.tper * tscale, par.tper * tscale], [mlist.min(), mlist.max()], 'g:')
    yscale('log')
    xlabel(r'$t$, h', fontsize=14) ;  ylabel(r'$M$, $M_\odot$', fontsize=14)
    fig.set_size_inches(8.,5.)
    fig.tight_layout()
    savefig(ddir+'/masses.png')
    
    clf()
    fig = figure()
    plot(tlist * tscale, elist * 3.8, '.k')
    plot([par.tper * tscale, par.tper * tscale], [elist.min() * 3.8 * 0.5, elist.max() * 3.8*2.], 'g:')
    plot(tlist * tscale, tlist* 0. + epoly, 'r:')
    plot(tlist * tscale, tlist* 0. + epoly * 9., 'r:')
    
    yscale('log')
    xlabel(r'$t$, h', fontsize=14) ;  ylabel(r'$E$, $10^{48}$erg', fontsize=14)
    fig.set_size_inches(8.,5.)
    fig.tight_layout()
    savefig(ddir+'/energies.png')

    clf()
    fig = figure()
    plot(tlist * tscale, betalist, '.k')
    plot([par.tper * tscale, par.tper * tscale], [0.,1.], 'g:')
    # yscale('log')
    xlabel(r'$t$, h', fontsize=14) ;  ylabel(r'$\beta$', fontsize=14)
    fig.set_size_inches(8.,5.)
    fig.tight_layout()
    savefig(ddir+'/betas.png')

def gridcompare(n1, n2, ddir1 = 'D3', ddir2 = 'tintoD3', prefix1 = 'pois', prefix2 = 'from_array'):
    
    filename1 = ddir1+'/'+prefix1+'.prim.'+'{:05d}'.format(n1)+'.athdf'
    data1 = athena_read.athdf(filename1, quantities = [], raw = True)
    
    filename2 = ddir2+'/'+prefix2+'.prim.'+'{:05d}'.format(n2)+'.athdf'
    data2 = athena_read.athdf(filename2, quantities = [], raw = True)
    
    levels1 = data1['Levels']
    nlevels1 = size(levels1)

    levels2 = data2['Levels']
    nlevels2 = size(levels2)
    
    print(nlevels1, ' blocks (1)')
    print(nlevels2, ' blocks (2)')
    
    for k1 in arange(nlevels1):
        z1 = data1['x3v'][k1,:]
        x1 = data1['x1v'][k1,:]
        y1 = data1['x2v'][k1,:]
        if levels1[k1] == levels1.max():
            print("file ", filename1, "level ", levels1[k1], ": dx = ", x1[1]-x1[0], "dy = ", y1[1]-y1[0], "dz = ", z1[1]-z1[0])
        
        
    for k2 in arange(nlevels2):
        z2 = data2['x3v'][k2,:]
        x2 = data2['x1v'][k2,:]
        y2 = data2['x2v'][k2,:]
        if levels2[k2] == levels2.max():
            print("file ", filename2, "level ", levels2[k2], ": dx = ", x2[1]-x2[0], "dy = ", y2[1]-y2[0], "dz = ", z1[1]-z1[0])
        
    #    print("block N", k1, "z1 = ", z1.min(), z1.max(), " (1)")
    #    print("block N", k1, "z2 = ", z2.min(), z2.max(), " (2)")
# Avec(600, ddir = 'tintoD3d', prefix = 'from_array', alias=2, interplots=True, omega=1.0, tol=1e-4, massboost=1e3, rhocutoff = 0.0)        
#Avec(600, ddir = 'tintoD3_omega', prefix = 'from_array', alias=1, interplots=True, omega=1.0, tol=1e-3, tracercutoff = 0.99, rhocutoff = 1e-7)       
# Avec(140, ddir = 'D3_lowres', prefix = 'pois', alias=2, interplots=True, omega=1.0)
# nspreads_starframe(0,171, step = 1, ddir='T1C')
# totals_range(arange(240), ddir = 'D6g',nocalc=False, gad=4./3.)