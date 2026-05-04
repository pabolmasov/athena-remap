from numpy import *
from matplotlib import gridspec

import os
import sys
import glob
sys.path.append("vis/python")
# sys.path.append("/Users/pasha/athena/vis/python")
import athena_read

import h5py

from scipy.optimize import curve_fit
# from scipy.integrate import simpson
# from scipy.integrate import cumulative_trapezoid as cumtrapz

# visualization for slowSW 2D pictures

from os.path import exists

ifplot = True
if(ifplot):
    import matplotlib
    from matplotlib.pyplot import *
    
cmap = 'plasma'

# reading hydro variables:
def qplot(nfile, ddir = 'models/loop', qua = 'rho', prefix = 'Loop.prim', iflog = False,
          zslice = 0., domainnet = True, vmin = None, vmax = None):

    filename = ddir+'/'+prefix+'.{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, quantities = [qua], raw = True)

    time = data['Time']

    levels = data['Levels']
    print("maximal level is ", levels.max())
    nlevels=size(levels)
    print(nlevels, " blocks in total")
    
    q = data[qua]

    if vmin is None:
        vmin = quantile(q, 0.001)
    if vmax is None:
        vmax = quantile(q, 0.999)
    
    clf()
    
    for k in arange(nlevels):
        x = data['x1v'][k,:]
        y = data['x2v'][k,:]
        z = data['x3v'][k,:]
        
        dz = z[1]-z[0]

        #print("z = ", z.min(), "..", z.max())
        if (z.max() > zslice) and (z.min() < zslice):
        
            kzslice = (z[z<=zslice]-zslice).argmax()
            q1 = data[qua][k,kzslice, :, :] ;  q2 = data[qua][k,kzslice+1, :, :]
            q = (q2-q1) * (zslice - z[kzslice])/dz + q1

            if iflog:
                pc = pcolormesh(x, y, log10(q), vmin=log10(abs(vmin)), vmax=log10(vmax), cmap = cmap)
            else:
                pc = pcolormesh(x, y, q, vmin=vmin, vmax=vmax, cmap = cmap)
            print("q = ", q.min(), "..", q.max())
            if domainnet:
                plot([x.min(), x.max()], [y.min(), y.min()], 'w:')
                plot([x.min(), x.max()], [y.max(), y.max()], 'w:')
                plot([x.min(), x.min()], [y.min(), y.max()], 'w:')
                plot([x.max(), x.max()], [y.min(), y.max()], 'w:')

    xlabel('$X$')  ;  ylabel('$Y$')
    colorbar(pc)
    title(r'$t = '+str(round(time, 2))+'$')
    savefig(ddir+'/'+qua+'{:05d}'.format(nfile)+'.png') #, DPI=500)
    show()

    if iflog and (qua == 'rho'):
        clf()
        x = data['x1v'][:]
        y = data['x2v'][:]
        z = data['x3v'][:]
        z3, y3, x3 = meshgrid(z,y,x, indexing='ij')

        r = (sqrt(x3**2+y3**2+z3**2)).flatten()
        q = (data[qua][:]).flatten()

        plot(r, q)
        xscale('log') ; yscale('log')
        xlabel(r'$R$')  ;  ylabel(r'$\rho$')
        show()
        


# B streamplot:
def Bstream(nfile, ddir = 'models/consp', prefix = 'pois.prim',
          zslice = 0., domainnet = True, vmin = None, vmax = None):

    filename = ddir+'/'+prefix+'.{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, quantities = ['Bcc1', 'Bcc2', 'Bcc3'], raw = True)

    time = data['Time']

    levels = data['Levels']
    print("maximal level is ", levels.max())
    nlevels=size(levels)
    print(nlevels, " blocks in total")
    
    q = data['Bcc1']**2 + data['Bcc2']**2 + data['Bcc3']**2
    bcx = data['Bcc1']  ; bcy = data['Bcc2'] 
    
    clf()
    
    for k in arange(nlevels):
        x = data['x1v'][k,:]
        y = data['x2v'][k,:]
        z = data['x3v'][k,:]
        
        dz = z[1]-z[0]

        #print("z = ", z.min(), "..", z.max())
        if (z.max() > zslice) and (z.min() < zslice):
        
            kzslice = (z[z<=zslice]-zslice).argmax()
            q1 = q[k,kzslice, :, :] ;  q2 = q[k,kzslice+1, :, :]
            q = (q2-q1) * (zslice - z[kzslice])/dz + q1
            bx1 = bcx[k,kzslice, :, :] ;  bx2 = bcx[k,kzslice+1, :, :]
            bx = (bx2-bx1) * (zslice - z[kzslice])/dz + bx1
            by1 = bcy[k,kzslice, :, :] ;  by2 = bcy[k,kzslice+1, :, :]
            by = (by2-by1) * (zslice - z[kzslice])/dz + by1
            
            pc = pcolormesh(x, y, log10(q), vmin=vmin, vmax=vmax, cmap = cmap)
            streamplot(x, y, bx, by, color='w')
            print("q = ", q.min(), "..", q.max())
            if domainnet:
                plot([x.min(), x.max()], [y.min(), y.min()], 'w:')
                plot([x.min(), x.max()], [y.max(), y.max()], 'w:')
                plot([x.min(), x.min()], [y.min(), y.max()], 'w:')
                plot([x.max(), x.max()], [y.min(), y.max()], 'w:')
    
    xlabel('$X$')  ;  ylabel('$Y$')
    colorbar(pc)
    title(r'$t = '+str(round(time, 2))+'$')
    savefig(ddir+'/Bstream{:05d}'.format(nfile)+'.png') #, DPI=500)
    # show()

def Bset(narr, ddir = 'models/consp', prefix = 'pois.prim',
          zslice = 0., domainnet = True, vmin = None, vmax = None):
    nnarr = size(narr)

    for k in arange(nnarr):
        Bstream(narr[k], ddir = ddir, prefix = prefix,
                zslice = zslice, domainnet = domainnet, vmin = vmin, vmax = vmax)

        
# reading 2d

def qplot2d(nfile, ddir = 'models/loop', qua = 'rho', prefix = 'SSW.prim', zslice = 0., domainnet = True, iflog = False, findshock = False):

    filename = ddir+'/'+prefix+'.{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, quantities = [qua], raw = False)

    time = data['Time']
    
    q = data[qua]

    x = data['x1v']
    y = data['x2v']
    x = x.max() - x

    print("dx = ", x[1]-x[0])
    print("dy = ", y[1]-y[0])

    m =  q.sum()*(x[1]-x[0])*(y[1]-y[0])
    
    if iflog:
        q = log10(q)
        
    vmin = quantile(q, 0.01)
    vmax = quantile(q, 0.99)

    close('all')
    clf()
    fig = figure()
    pc = pcolormesh(y, x, transpose(squeeze(q)), vmin=vmin, vmax=vmax, cmap = cmap)
    print("q = ", q.min(), "..", q.max())
    #    print(shape(q))

    if findshock:
        y2, x2 = meshgrid(y, x)
        dq = squeeze(q[0,:,1:]-q[0,:,:-1])
        # xs = (x2[:,1:]+x2[:,:-1])[dq.argmax(axis = 1)]/2.
        ny = size(y)
        xs = zeros(ny)
        for k in arange(ny)-1:
            xs[k] = (x2[:,k]+x2[:,k+1])[dq[k].argmax()]/2.
        # print(shape(xs))
        plot(y, xs, 'w-')
        # now let us fit it with a parabola
        wpar = (y > quantile(y, 0.25)) * (y < quantile(y, 0.75))
        pfit, pcov = polyfit(squeeze(y)[wpar], squeeze(xs)[wpar], 2, cov = True)
        # print((xs))
        plot(y, y**2 * pfit[0] + y * pfit[1] + pfit[2], 'k:')
        a2 = 2. * pfit[0]
        da2 = 2. * sqrt(pcov[0,0])

    xlabel('$X$')  ;  ylabel('$Z$')
    cb = colorbar(pc)
    ylim(x.min(), x.max())
    xlim(y.min(), y.max())
    if iflog:
        cb.set_label(r'$\log_{10}$'+qua)
    else:
        cb.set_label(qua)
    title(r'$t = '+str(round(time, 2))+'$')
    fig.set_size_inches(4.,8.0)
    fig.tight_layout()
    savefig(ddir+'/'+qua+'{:05d}'.format(nfile)+'.png') #, DPI=500)

    if findshock:
        return time, m, a2, da2
    else:
        show()
        return time, m

def a2fun(x, a0, kk):
    return a0 / (1.-4.*kk*a0 * x)
    
def a2plot(narr, ddir = 'models/SSW', b0 = 3.0, amp = 0.1, idtitle = None):
    
    p0 = 0.86 ; rho0 = 1.0
    gamma = 4./3.
    a0 = amp * pi**2
    
    #    b0 = 3.0
    if b0>0.:
        beta = 2. * p0 / b0**2 # Athena uses Heaviside!
    else:
        beta = 0.

    # a0norm = a0 * (1.+2.*gamma - gamma**2) / 8./ sqrt(2.*(gamma+1.)) * beta * sqrt(p0 / rho0)
    
    nnarr = size(narr)
    a = zeros(nnarr)  ;  t = zeros(nnarr)
    da = zeros(nnarr)
    
    for k in arange(nnarr):
        ttmp, m, atmp, datmp = qplot2d(narr[k],ddir, qua = 'press', prefix='SSW.prim', findshock=True)
        t[k] = ttmp ;  a[k] = atmp ; da[k] = datmp

    kk =  (1.+2.*gamma - gamma**2) / 16. * sqrt(p0 / rho0 / 2. /(gamma+1.)) * beta
    print(kk)
    
    # kk /= 4. * pi * 1.5

    wlin = (1./a0- 4. * kk * t) > 0.
    pfit, pcov = curve_fit(lambda x, y: a2fun(x, y, kk), t[wlin], a[wlin], p0 = (a0),
                           sigma = da[wlin], absolute_sigma = True)

    a1 = pfit[0]
    da1 = sqrt(pcov[0][0])
    print("a0 = ", a1, "+/-", da1)

    if (b0> 0.):
        clf()
        fig = figure()
        plot(t, 1./a, 'k.')
        plot(t, 1./a0 - 4. * kk * t, 'r:')
        plot(t, 1./a1 - 4. * kk * t, 'r-')
        # ylim(a.min(), a.max())
        xlabel('$t$', fontsize =14) ; ylabel(r'$1/\zeta_{xx}$', fontsize =14)
        tick_params(labelsize=12, length=1, width=1., which='minor', direction = "in")
        tick_params(labelsize=12, length=3, width=1., which='major', direction = "in")
        fig.set_size_inches(5.,6.)
        fig.tight_layout()
        savefig('axx.png') #, DPI=500)
    
    clf()
    fig, ax = subplots()
    # plot(t, a, 'k.')
    errorbar(t, a, yerr = da, fmt = 'k.')
    if b0 > 0.:
        plot(t[wlin], 1. /(1./a0 - 4. * kk * t[wlin]), 'r:')
        plot(t[wlin], 1. /(1./a1 - 4. * kk * t[wlin]), 'r-')
    xlabel('$t$', fontsize = 16) ; ylabel(r'$\zeta_{xx}$', fontsize =16)

    if idtitle is None:
        title(r'$\beta_{\rm m} = '+str(round(beta,2))+' $', fontsize = 16)
    else:
        title(idtitle)
    if b0>0.:
        ylim(minimum(a[wlin].min(), a0)*0.95, maximum(maximum(a, a0).max(), 0.)*1.05)
        # yscale('log')
    # xscale('log')
    tick_params(labelsize=14, length=1, width=1., which='minor', direction = "in")
    tick_params(labelsize=14, length=3, width=1., which='major', direction = "in")
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    fig.set_size_inches(6.,3.)
    fig.tight_layout(pad = 0.05)
    savefig('zxx.png') #, DPI=500)
    savefig('zxx.pdf', bbox_inches='tight') #, DPI=500)
    
    # ffmpeg -f image2 -r 15 -pattern_type glob -i 'models/SSWM5/press*png' -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2"  -pix_fmt yuv420p -b 8192k press.mp4

    
def Bplot2d(nfile, ddir = 'models/loop', prefix = 'Loop.prim', qua='press', iflog = True):

    filename = ddir+'/'+prefix+'.{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, quantities = ['Bcc1', 'Bcc2', qua], raw = False)

    time = data['Time']
    
    q = data[qua]

    if iflog:
        q = log10(q)
        
    vmin = quantile(q, 0.01)
    vmax = quantile(q, 0.99)

    x = data['x1v'] ;    y = data['x2v']
    
    Bx = data['Bcc1']  ; By = data['Bcc2']

    print(shape(Bx))
    
    clf()
    fig, ax  = subplots()
    pc = pcolormesh(x, y, squeeze(q), vmin=vmin, vmax=vmax, cmap = 'viridis')
    xlabel('$X$')  ;  ylabel('$Y$')

    cb = colorbar(pc, ax = ax)
    
    streamplot(x, y, (squeeze(Bx)), (squeeze(By)), color = squeeze(By/Bx), cmap = 'Grays')
    cb1 = colorbar(ax = ax)
    
    if iflog:
        cb.set_label(r'$\log_{10}$'+qua)
    else:
        cb.set_label(qua)
    cb1.set_label(r'$B_y/B_x$')
        
    title(r'$t = '+str(round(time, 2))+'$')
    fig.set_size_inches(15.,8.0)
    savefig(ddir+'/Bstream{:05d}'.format(nfile)+'.png') #, DPI=500)
    show()
    
def movieq2d(narr, ddir='models/bowtest', qua = 'press', iflog = False, prefix = 'SSW.prim'):

    nnarr =size(narr)
    
    tar = zeros(nnarr) ;  mar = zeros(nnarr)
    
    for k in narr:
        ttmp, mtmp = qplot2d(k, ddir=ddir, prefix=prefix, qua=qua, iflog = iflog)
        tar[k] = ttmp ; mar[k] = mtmp

    clf()
    plot(tar, mar, 'k.')
    xlabel(r'$t$') ;  ylabel(r'$m$')
    savefig('marcurve.png')

# ./bin/athena -i athinput.slowSW -d models/SSWM8 problem/bx=8.
#
def runall():
    a2plot(arange(100), ddir = 'models/SSW', b0 = 0.0, amp = 0.1, idtitle = 'H')
    os.system('mv zxx.pdf zxx0.pdf')
    os.system('mv zxx.png zxx0.png')
    a2plot(arange(100), ddir = 'models/SSWM2', b0 = 2.0, amp = 0.1, idtitle = 'M2')
    os.system('mv zxx.pdf zxx2.pdf')
    os.system('mv zxx.png zxx2.png')
    a2plot(arange(100), ddir = 'models/SSWM', b0 = 3.0, amp = 0.1, idtitle = 'M3')
    os.system('mv zxx.pdf zxx3.pdf')
    os.system('mv zxx.png zxx3.png')
    a2plot(arange(100), ddir = 'models/SSWM5', b0 = 5.0, amp = 0.1, idtitle = 'M5')
    os.system('mv zxx.pdf zxx5.pdf')
    os.system('mv zxx.png zxx5.png')
    a2plot(arange(100), ddir = 'models/SSWM8', b0 = 8.0, amp = 0.1, idtitle = 'M8')
    os.system('mv zxx.pdf zxx8.pdf')
    os.system('mv zxx.png zxx8.png')
