from numpy import *
from matplotlib import gridspec

import os
import sys
import glob
sys.path.append("/astro/pabolmasov/athena/vis/python")
import athena_read

from scipy.optimize import root_scalar
from scipy.interpolate import griddata

ifplot = True
if(ifplot):
    import matplotlib
    from matplotlib.pyplot import *

tper = 0.0
rper = 20.0
addmass = 1.0e6

ecc = 0.9

mdot0 = 1e3

def time_from_anomaly(f, dt):
    # Barker's equation
    tf = tan(f/2.)
    return sqrt(2.*rper**3/addmass)*tf*(1.+tf**2/3.) - dt
    
def starcoords(time):
    # finding the root of Barker's equation
    ntime = size(time)
    
    if ntime>1:
        xs = zeros(ntime) ; ys = zeros(ntime)
        for k in arange(ntime):
            xtmp, ytmp = starcoords(time[k])
            xs[k] = xtmp ; ys[k] = ytmp
        return xs, ys

    else:
        if ecc >= 1.:
            f = root_scalar(time_from_anomaly, args=(time-tper), bracket = [-pi*0.99, pi*0.99])
            f = f.root
        else:
            tK = sqrt((rper/(1.-ecc))**3/addmass)
            mea = ((time-tper)/ tK) % (2.*pi)
            EE = 0. ; EE1 = 1.0 ; tol = 1e-8
            while(abs(EE-EE1)>tol):
                EE=EE1
                EE1 = mea + ecc * sin(EE)
                # print(EE)
            beta = ecc / (1.+sqrt(1.-ecc**2))
            f = EE + 2. * arctan(beta*sin(EE)/(1.-beta*cos(EE)))
        # print("true anomaly ",f)
        r = (1.+ecc)*rper/(1.+ecc*cos(f))
        x = r * cos(f)
        y = r * sin(f)
    
        return x,y

def someslices(nar = arange(10), ddir = 'C1'):
    
    nar = nar[::-1]
    nfiles = size(nar)
    nbins = 100
    kc = 0
    
    # clf()
    for k in nar:
        filename = ddir+'/pois.out1.'+'{:05d}'.format(k)+'.athdf'
        data = athena_read.athdf(filename, quantities = ['rho'])
        x = data['x1v'] ; y = data['x2v']  ; z = data['x3v']
        x3, y3, z3 = meshgrid(x, y, z)
        r = sqrt(x3**2+y3**2+z3**2)
        rho = data['rho']

        # radial binning
        if k == nar[0]:
            rbins = arange(nbins+1)/double(nbins) * r.max()
            rhoav = zeros([nbins, nfiles])
            drhoav = zeros([nbins, nfiles])
            rbins_c = (rbins[1:]+rbins[:-1])/2.
            rbins_s = (rbins[1:]-rbins[:-1])/2.
            tar = zeros(nfiles)
            print(rbins)
        for q in arange(nbins):
            w = (r>rbins[q]) & (r<= rbins[q+1])
            rhoav[q, kc] = rho[w].mean()
            drhoav[q, kc] = rho[w].std()
        # a = argsort(r)
        if k == nar[0]:
            tmax = data['Time']
        tar[kc] = data['Time']
        # errorbar(rbins_c, rhoav, yerr = drhoav, xerr = rbins_s, color = (data['Time']/tmax, 0., 0.))
        print("k = ", k)
        kc += 1
    # colorbar()
    # xscale('log') ; yscale('log')
    # savefig('Cslices.png')

    # two-dimensional plots:
    clf()
    pcolormesh(tar, rbins, log10(rhoav))
    colorbar()
    yscale('log')
    xlabel('time') ; ylabel(r'$R/R_\odot$')
    ylim(rbins[1]/3., rbins[-1])
    savefig('Cslices.png')
    clf()
    pcolormesh(tar, rbins, drhoav/rhoav)
    colorbar()
    yscale('log')
    xlabel('time') ; ylabel(r'$R/R_\odot$')
    ylim(rbins[1]/3., rbins[-1])
    savefig('Cslices_d.png')

def hdfmovie():
    n1 = 0 ; n2 = 250
    for k in arange(n2-n1)+n1:
        hdfplot(k, qname='r0', iflog=False)

def qcompare(nfile1, nfile2, dir1='loop', dir2 = 'fromm_loop', prefix1 = 'Loop.prim.', prefix2 = 'from_array.prim.', qname='Bcc1'):
    
    filename1 = dir1+'/'+prefix1+'{:05d}'.format(nfile1)+'.athdf'
    data = athena_read.athdf(filename1, quantities = [qname])
    x1 = data['x1v'] ; y1 = data['x2v']  ; z1 = data['x3v']
    q1 = data[qname]
    print("time = ",data['Time'])

    filename2 = dir2+'/'+prefix2+'{:05d}'.format(nfile2)+'.athdf'
    data = athena_read.athdf(filename2, quantities = [qname])
    x2 = data['x1v'] ; y2 = data['x2v']  ; z2 = data['x3v']
    q2 = data[qname]
    print("time = ",data['Time'])

    # slices:
    zslice = z2.mean()
    kzslice1 = abs(z1-zslice).argmin()
    kzslice2 = abs(z2-zslice).argmin()
    yslice = y2.mean()
    kyslice1 = abs(y1-yslice).argmin()
    kyslice2 = abs(y2-yslice).argmin()

    clf()
    plot(x1, (q1[kzslice1, kyslice1,:]).flatten(), 'k.')
    plot(x2, (q2[kzslice2, kyslice2,:]).flatten(), 'rx')
    savefig('bcompare.png')


def readcons(nfile, dir ='windy'):
    # filename = dir+'/wc.out4.'+'{:05d}'.format(nfile)+'.athdf'
    filename = dir+'/from_array.cons.'+'{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, quantities = ['Etot', 'B1', 'B2', 'B3'])
    x = data['x1v'] ; y = data['x2v']  ; z = data['x3v']

    print(data.keys())
    q = data['B1']

    print(q.min(), q.max())

    print(shape(q))
    zslice = int(rint(size(z)/2.))

    clf()
    fig = figure()
    pcolormesh(x, y, q[zslice, :,:])
    colorbar()
    savefig('constest.png')
    
def readbff(nfile, dir ='loop'):
    # filename = dir+'/wc.out4.'+'{:05d}'.format(nfile)+'.athdf'
    filename = dir+'/from_array.b1.'+'{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, num_ghost=2) #, quantities = ['B1', 'B2', 'B3'])
    x = data['x1f'] ; y = data['x2f']  ; z = data['x3f']

    print(data.keys())
    print(data['DatasetNames'][0])
    q = data['B1']

    print(q.min(), q.max())

    print(shape(q))
    zslice = int(rint(size(z)/2.))

    clf()
    fig = figure()
    pcolormesh(x, y, q[zslice, :,:])
    colorbar()
    fig.set_size_inches(12.,12.*size(y)/size(x))

    savefig('btest.png')

def hdfplot_XZ(nfile, qname = 'rho', iflog=False, dir='windy', prefix = 'from_array.prim',  yslice = 50.):
    # prefix = 'wc.out1'
    filename = dir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, quantities = [qname])
    x = data['x1v'] ; y = data['x2v']  ; z = data['x3v']
    
    kyslice = abs(y-yslice).argmin()
    # yslice = int(rint(size(y)/2.))
    print(shape(data[qname]))
    q = data[qname][:,kyslice,:]
    
    clf()
    fig = figure()
    if iflog:
        pcolormesh(x, z, log10(q))
    else:
        pcolormesh(x, z, q)
    c1=colorbar()
    if iflog:
        c1.set_label(r'$\log_{10}$'+qname)
    else:
        c1.set_label(qname)
    title(r't = '+str(data['Time'])+';   y = '+str(y[kyslice]))
    savefig('XZ'+'{:05d}'.format(nfile)+'.png')


def divBplot(nfile, dir='seanloop1', prefix = 'from_array.prim', zslice = None):
    filename = dir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'
    data = athena_read.athdf(filename, quantities = ['Bcc1', 'Bcc2', 'Bcc3'], num_ghost=2)

    xf = data['x1f'] ; yf = data['x2f']  ; zf = data['x3f']
    dx = xf[1]-xf[0] ; dy = yf[1]-yf[0] ; dz = zf[1]-zf[0]

    b1 = data['Bcc1'] ; b2 = data['Bcc2'] ; b3 = data['Bcc3']
    
    dbx = (b1[:,:,1:]-b1[:,:,:-1])/dx
    dby = (b2[:,1:,:]-b2[:,:-1,:])/dy
    dbz = (b3[1:,:,:]-b3[:-1,:,:])/dz
    
    db = (dbx[1:,1:,:]+dbx[:-1,1:,:]+dbx[1:,:-1,:]+dbx[:-1,:-1,:])/4. + (dby[1:,:,1:]+dby[:-1,:,1:]+dby[1:,:,:-1]+dby[:-1,:,:-1])/4.+ (dbz[:,1:,1:]+dbz[:,:-1,1:]+dbz[:,1:,:-1]+dbz[:,:-1,:-1])/4.
    
    maxdiv = abs(db).max()
    
    if zslice is None:
        zslice = int(rint(size(zf)/2.))

    clf()
    pcolormesh(xf[1:-1], yf[1:-1], db[zslice,:,:])
    xlabel(r'X') ; ylabel(r'Y')
    colorbar()
    title(r't = '+str(data['Time']))
    savefig('dbtest.png')
    
    return maxdiv

def hdfplot(nfile, ifv = False, ifm = False, qname = 'rho', dir = 'windy', iflog = False, prefix = 'from_array.prim', circle = False, zslice = None):

    filename = dir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'
    # filename = dir+'/wc.out1.'+'{:05d}'.format(nfile)+'.athdf'  prefix = 'wc.out1'
    
    if ifv:
        gad = 5./3.
        data = athena_read.athdf(filename, quantities = ['vel1', 'vel2', 'vel3', 'rho', 'press', 'phi'])
        rho = data['rho'] ; press = data['press']
        vx = data['vel1'] ; vy = data['vel2']  ; vz = data['vel3']
        phi = data['phi']
        x = data['x1v'] ; y = data['x2v']  ; z = data['x3v']
        print("size(x) = ", size(x))
        if zslice is None:
            zslice = int(rint(size(z)/2.))
        z3, y3, x3 = meshgrid(z, y, x, indexing='ij')
        print(shape(x3))
        # print(shape(vy))
        r = sqrt(x3*x3+y3*y3+z3*z3)
        vphi = ((vy * x3 - vx * y3) / r)[zslice,:,:]
        vr = ((vy * y3 + vx * x3 + vz*z3) / r)[zslice,:,:]
        bernoulli = (vz**2+vy**2+vx**2)/2. + phi + gad/(gad-1.) * press/rho
    else:
        if ifm:
            data = athena_read.athdf(filename, quantities = [qname, 'vel1', 'vel2', 'vel3'])
        else:
            data = athena_read.athdf(filename, quantities = [qname], raw=False)
            print(shape(data[qname]))
        x = data['x1v'] ; y = data['x2v']  ; z = data['x3v']
        if zslice is None:
            zslice = int(rint(size(z)/2.))
        print("zslice = ", z[zslice])
        q = data[qname][zslice,:,:]
        print(q.min(), q.max())
        dx = (x.max()-x.min())/double(size(unique(x)))
        dy = (y.max()-y.min())/double(size(unique(y)))
        dz = (z.max()-z.min())/double(size(unique(z)))
        mass = (data[qname]).sum() * dx * dy * dz
        print("total mass = ", mass)
        
        if ifm and (qname == 'rho'):
            r1 = 5. ; r2 = 10.
            z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
            r3 = sqrt(x3**2+y3**2+z3**2)
            
            wsphere = (r3 > r1) * (r < r2)
            
            vr = (vx * x3 + vy * y3 + vz * z3) / r3
            jz = vy * x3 - vx * y3 # net angmo
            
            rhovmeanRsq = (vr * rho * r3**2)[wsphere].mean()
            
            mdot = - rhovmeanRsq * 4. * pi 
            
    if ifv:
        clf()
        pcolormesh(x, y, vphi) # , vmin = vphi[r>10.].min(), vmax = vphi[r>10.].max())
        xlabel(r'X') ; ylabel(r'Y')
        colorbar()
        nphi = 1000 ; rper = 50. ; rzero = 200.
        phi0 = arccos(1.-2. * rper/rzero)
        phitmp = (arange(nphi)+0.5)/double(nphi) * 2.*pi
        rtmp = 2. * rper / (1.-cos(phitmp+phi0))
        plot(rtmp * cos(phitmp), rtmp * sin(phitmp), 'w:')
        contour(x,y, vphi, levels=[0.14], colors = 'w')
        xlim(x.min(), x.max())
        ylim(y.min(), y.max())
        title(r't = '+str(data['Time']))

        savefig('Vphi'+'{:05d}'.format(nfile)+'.png')
        clf()
        pcolormesh(x, y, vr)
        xlabel(r'X') ; ylabel(r'Y')
        colorbar()
        plot(rtmp * cos(phitmp), rtmp * sin(phitmp), 'w:')
        xlim(x.min(), x.max())
        ylim(y.min(), y.max())
        title(r't = '+str(data['Time']))

        savefig('Vr'+'{:05d}'.format(nfile)+'.png')
        
        # vxnorm = vx / sqrt(vx**2 + vy**2)
        # vynorm = vy / sqrt(vx**2 + vy**2)
        # rho = data['rho']
        # press = data['press']
        
        alias = 1
        cs = sqrt(gad * press / rho)[zslice, ::alias, ::alias]

        s = log10(data['press']/data['rho']**gad)[zslice, :, :]

        v = squeeze(sqrt(vx**2 + vy**2 + vz**2)[zslice, ::alias, ::alias])

        x3, y3, z3 = meshgrid(z,y,x, indexing='ij')

        vr = (vx * x3 + vy * y3 + vz * z3) / sqrt(x3**2+y3**2+z3**2)

        x2, y2 = meshgrid(x,y)

        clf()
        fig, ax = subplots(1,1)
        pc = pcolormesh(x, y, log10(rho[zslice,:,:]), vmin = -5, vmax = 0. )
        c1=colorbar()
        c1.set_label(r'$\log_{10}\rho$')
        # quiver(x[::alias], y[::alias], (vx)[zslice, ::alias, ::alias]/sqrt(v), (vy)[zslice, ::alias, ::alias]/sqrt(v), log10(v/cs), cmap='Greys', width =0.01)
        # v = ma.masked_array(v, mask = (rho[zslice, ::alias, ::alias] < (1e-4*rho.max())))
        
        c2 = None
        if (v.max() > (cs.max()*0.01)):
            streamplot(x[::alias], y[::alias], squeeze(vx[zslice, ::alias, ::alias]), squeeze(vy[zslice, ::alias, ::alias]), color = log10(v/cs), cmap='Greys')
            c2=colorbar()
            c2.set_label(r'$\log_{10}v/c_{\rm s}$')
        print("Mach = ", (v/cs).min(), median(v/cs), (v/cs).max())
        # xlim(-2.,2.)
        #  ylim(-2., 2.)
        rtmp = arange(500)/500.
        xBH, yBH = BHcoords(data['Time'])
        w = ((rtmp * xBH) >= x.min()) * ((rtmp * xBH) <= x.max()) * ((rtmp * yBH) >= y.min()) * ((rtmp * yBH) <= y.max())
        plot(rtmp[w] * xBH, rtmp[w] * yBH, 'k:')
        title(r't = '+str(data['Time']))
        xlabel(r'$X$') ; ylabel(r'$X$')
        fig.set_size_inches(10.,6.)
        axis('equal')
        savefig('Q'+'{:05d}'.format(nfile)+'.png')
        clf()
        fig, ax = subplots(1,1)
        pc = pcolormesh(x, y, bernoulli[zslice,:,:])
        c1=colorbar()
        c1.set_label(r'$B$')
        print("Bernoulli integral = ", bernoulli.min(), bernoulli.max())
        xlim(-5.,5.)
        ylim(-5., 5.)
        title(r't = '+str(data['Time']))
        # fig.set_size_inches(8.+1.*(c2 is not None),6.)
        ax.axis('equal')
        savefig('B'+'{:05d}'.format(nfile)+'.png')
        close()
    else:
        clf()
        fig = figure()
        if iflog:
            pcolormesh(x, y, log10(q))
        else:
            pcolormesh(x, y, q)
        
        # star surface:
        if (circle):
            phitmp = 2.*pi*arange(1000)/double(999)
            rstar = 1.
            plot(rstar * cos(phitmp), rstar * sin(phitmp), 'w')
        xlabel(r'X') ; ylabel(r'Y')
        cs = colorbar()
        if iflog:
            cs.set_label(r'$\log_{10}P$')
        else:
            cs.set_label(r'$P$')
   
        '''
        nphi = 1000 ; rper = 50. ; rzero = 200.
        phi0 = arccos(1.-2. * rper/rzero)
        phitmp = (arange(nphi)+0.5)/double(nphi) * 2.*pi
        rtmp = 2. * rper / (1.-cos(phitmp+phi0))
        plot(rtmp * cos(phitmp), rtmp * sin(phitmp), 'w:')
        '''
        plot([x.min(), x.min()], [y.min(), y.max()], 'g:')
        plot([x.max(), x.max()], [y.min(), y.max()], 'g:')
        plot([x.min(), x.max()], [y.min(), y.min()], 'g:')
        plot([x.min(), x.max()], [y.max(), y.max()], 'g:')
        xlim(x.min(), x.max())
        ylim(y.min(), y.max())
        title(r't = '+str(round(data['Time'])))
        fig.set_size_inches(12.,12.*size(y)/size(x))
        savefig('XY'+'{:05d}'.format(nfile)+'.png')
            
    if (qname == 'r0'):
        print('tracer range ', q.min(), q.max())
    if (qname == 'rho') and (qname == 'press'):
        z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
        r3 = sqrt(x3**2+y3**2+z3**2)
        clf()
        plot(r3.flatten(), data[qname].flatten(), '.')
        xscale('log') ; yscale('log')
        xlabel(r'$R$')
        ylabel(r'$\rho$')
        savefig('rhorad.png')

        if ifv:
            rho = data['rho'].flatten()
            press = data['press'].flatten()
            nrho=1000
            rhotmp = (rho.max()/rho.min())**(arange(nrho)/double(nrho-1)) * rho.min()
            clf()
            plot(data['rho'].flatten(), data['press'].flatten(), '.k')
            plot(rhotmp, (rhotmp/rho.max())**(5./3.)*press.max(), '-r')
            xscale('log') ; yscale('log')
            ylabel(r'$P$')
            xlabel(r'$\rho$')
            savefig('EOSplot.png')
            clf()
            plot(r3.flatten(), -data['phi'].flatten(), '.k', label=r'-$\Phi$')
            plot(r3.flatten(), (gad/(gad-1.)*press/rho).flatten(), '.r', label=r'$H$')
            plot(r3.flatten(), (gad/(gad-1.)*press/rho).flatten()+.1, 'xr', label=r'$H$')
            plot(r3.flatten(), (vx**2+vy**2+vz**2).flatten()/2., '.g', label=r'$v^2/2$')
            ylim(-data['phi'].max()*0., -data['phi'].min()*2.)
            legend()
            xscale('log') # ; yscale('log')
            ylabel(r'$B$')
            xlabel(r'$R$')
            savefig('Bplot.png')
    # close('all')
    clf()
    fig = figure()
    plot(y, data[qname][32,:,32], 'k')
    xlim(0.65,0.8)
    xlabel(r'$R$')
    ylabel(r'$\rho$')
    fig.set_size_inches(5.,5.)
    savefig('y.png')

     
def nplot(n1, n2):

    tl =[] ; ml = [] ; nl = []

    fmcurve = open('mcurve.dat', 'w')

    for k in arange(n2-n1)+n1:
        print("n = ", k)
        # tk, mk = hdfplot(k, ifm=True)
        # hdfplot(k, ifv=False, iflog=False, dir='windy', prefix='wc.prim', qname='Bcc2')
        t, m, n = velplot(k,ddir='wind0', ifm=True)
        tl.append(t)  ; ml.append(m) ; nl.append(n)
        fmcurve.write(str(t)+' '+str(m)+' '+str(n)+'\n')
        print(str(t)+' '+str(m)+' '+str(n)+'\n')
        
    fmcurve.flush()
    fmcurve.close()
    
    tl = asarray(tl) ; ml = asarray(ml) ; nl = asarray(nl)
    
    period = 2.*pi * sqrt((rper/(1.-ecc))**3/addmass)
    
    nper = int(floor((tl[-1]-tl[0])/period))
    
    w = (m>0.)
   
    clf()
    plot(tl, ml, 'k.')
    plot(arange(nper)*period,zeros(nper)+ml.max(), '*r')
    plot(tl, tl*0., 'g:')
    xlabel(r'$t$') ; ylabel(r'$\dot{M}$')
    savefig('mcurve.png')
    
    # ffmpeg -f image2 -r 15 -pattern_type glob -i 'models/XY*.png' -pix_fmt yuv420p -b 4096k -vf "crop=trunc(iw/2)*2:trunc(ih/2)*2" models/XY.mp4
    #  ffmpeg -f image2 -r 15 -pattern_type glob -i 'models/windy/velzoom*.png' -pix_fmt yuv420p -b 4096k -vf "crop=trunc(iw/2)*2:trunc(ih/2)*2" models/windy/vels.mp4
    # t = asarray(tl) ; m = asarray(ml)
      
        
def mplot(infile = 'mcurve.dat'):
    lines = loadtxt(infile)
    t = lines[:,0]  ; m = lines[:,1]  ; l = lines[:,2]
    
    m = ma.masked_array(m, mask=isnan(m))
    
    tmax = t[m.argmax()]
    mmax = m.max()    
    
    #rp = 50. ; r0 = 200.
    #nu0 = arccos(2.*rp / r0 - 1.)
    #t0 = sqrt(2.*rp**3) * tan(nu0/2.) * (1.+tan(nu0/3.)**2/3.)
    # print(nu0)
        
    period = 2. * pi * sqrt((rper/(1.-ecc))**3/addmass)
    
    np = 3 ; ntm = 100
        
    ttmp = arange(ntm*np)/double(ntm) * period
    mest = zeros(ntm*np)
    rB = rper
    
    for k in arange(ntm*np):
        xstar, ystar = starcoords(ttmp[k])
        rad = sqrt(xstar**2+ystar**2)
        mest[k] = (rB/rad)**2
        
    clf()
    fig = figure()
    # plot(t, mmax * (t/tmax)**(-4./3.), 'r-')
    # plot(t, mmax * (t/tmax)**(-5./3.), 'g-')
    plot(arange(np), zeros(np) + mmax/mdot0*1.2, 'r*')
    plot(ttmp/period, mest, 'r--')
    plot(t/period, m/mdot0, 'k.')
    # xscale('log') ; 
    yscale('log')
    # ylim(0., mmax/mdot0*1.2)
    xlabel(r'$t/P$')
    ylabel(r'$\dot{M}/\dot{M}_{\rm wind}$')
    fig.set_size_inches(12.,4.)
    savefig('mcurve.png')
    
    clf()
    fig = figure()
    plot(t/period, (l/m)**2/addmass/rper, 'k.')
    plot(t/period, l*0.+1., 'r:')
    # plot(t/period, l*0.+1./9., 'r:')
    yscale('log')
    xlabel(r'$t/P$')
    ylabel(r'$R_{\rm circ}/R_{\rm per}$')
    fig.set_size_inches(12.,4.)
    savefig('rcurve.png')
    
    
def sslice():

    # x = R/R*
    nx = 1000
    x = arange(nx)/double(nx)
    
    xc = 0.25 # rcore/rstar

    rho = 1./(1.+(x/xc)**2)

    
def velplot(nfile, ddir='windy', ifB = False, ifm = False):
    
    gamma = 5./3.
    
    vscale = 1.
    
    fname = ddir + '/wc.prim.' + '{:05d}'.format(nfile)+'.athdf'
    if ifB:
        data = athena_read.athdf(fname, quantities=['vel1', 'vel2', 'rho', 'press', 'Bcc1', 'Bcc2'])
    else:
        if ifm:
            data = athena_read.athdf(fname, quantities=['vel1', 'vel2', 'vel3', 'rho', 'press'])
        else:
            data = athena_read.athdf(fname, quantities=['vel1', 'vel2', 'rho', 'press'])
    x = data['x1v']    ;  y = data['x2v']  ;  z = data['x3v']
    time = data['Time']
    x2, y2 = meshgrid(x, y)

    kz = int(size(z)/2) # zslice

    print(data['rho'].min(), data['rho'].max())
    
    vx = data['vel1'][kz,:,:]  ;  vy = data['vel2'][kz,:,:]
    rho = data['rho'][kz,:,:] ; press = data['press'][kz,:,:]
    mach = sqrt((vx**2+vy**2)*rho/press/gamma)

    if ifB:
        bx = data['Bcc1'][kz,:,:]  ;  by = data['Bcc2'][kz,:,:]
        # by = br * cos(th2) - bth * sin(th2)
        # bx = br * sin(th2) + bth * cos(th2)

    clf()
    fig = figure()
    if (abs(vx).max()>0.):
        gs = gridspec.GridSpec(1, 3, width_ratios=[0.92,0.04, 0.04])
    else:
        gs = gridspec.GridSpec(1, 2, width_ratios=[0.96,0.04])
    ax = subplot(gs[0])
    pc = ax.pcolormesh(x, y, log10(rho)) # , vmin = vphi[r>10.].min(), vmax = vphi[r>10.].max())
       
    cax1 = subplot(gs[1])
    cb1 = colorbar(mappable=pc, cax=cax1)
    cb1.set_label(r'$\log_{10}\rho$')
    if(abs(vx).max()>0.):
        stream = ax.streamplot(x2, y2, (vx), (vy), color=mach, cmap='Greys')
    if ifB:
        ax.streamplot(xeq2, yeq2, (bxeq),(byeq), color = (sqrt(xeq2**2+yeq2**2)>r.min()), cmap='Oranges')

    # quiver(x[::5,::5], y[::5,::5], (vx/sqrt(vr**2+vth**2)*vscale)[::5,::5], (vy/sqrt(vr**2+vth**2)*vscale)[::5,::5])
    if (abs(vx).max()>0.):
        cax2 = subplot(gs[2])
        cb2 = colorbar(stream.lines, cax=cax2)
        cb2.set_label(r'$\cal M$')
    # xlim(xmin, xmax)
    # ylim(ymin, ymax)
    # plot star orbit and position
    xs, ys = starcoords(time)
    ax.plot([xs], [ys], '*w', markersize = 20.0, mfc='none')
    ttmp = arange(1000)/double(1000) * sqrt((rper/(1.-ecc))**3/addmass) * 2.*pi
    xs, ys = starcoords(ttmp)
    ax.plot(xs, ys, ':w')
    ax.set_xlabel(r'$X$, $R_\odot$')
    ax.set_ylabel(r'$Y$, $R_\odot$')
    ax.set_title(r'$t = $'+str(round(time, 2)))
    # xscale('log') ; yscale('log')
    fig.set_size_inches(11.,8.)
    fig.tight_layout()
    ax.set_aspect(1.)
    # fig.set_size_inches(8.,8.)

    savefig(ddir+'/velzoom{:05d}'.format(nfile)+'.png')

    if ifm:
        r1 = 5. ; r2 = 10.
        z3, y3, x3 = meshgrid(z,y,x, indexing='ij')
        r3 = sqrt(x3**2+y3**2+z3**2)
            
        vx = data['vel1'] ; vy = data['vel2'] ; vz = data['vel3']
        vr = (vx * x3 + vy * y3 + vz * z3) / r3
        jz = vy * x3 - vx * y3 # net angmo
        
        wsphere = (r3 > r1) * (r3 < r2) * (vr < 0.) # only incoming (assuming this part of the flow is intercepted)
             
        rhovmeanRsq = (vr * rho * r3**2)[wsphere].mean()
        jrhovmeanRsq = (vr * rho * r3**2 * jz)[wsphere].mean()
        mdot = - rhovmeanRsq * 4. * pi 
        torque = - jrhovmeanRsq * 4. * pi 

        return time, mdot, torque
    
def rawplot(nfile, ddir='windy', ifm = False, zslice=None, iflinear=True, vrange = [-6.,-5.], figscale = 5., domainnet=True, xrange = None, yrange = None):
    
    # YSPYTAT EGO!
    
    fname = ddir+'/wc.prim.'+'{:05d}'.format(nfile)+'.athdf'
    modifier = 'velplot'
    
    if ifm:
        data = athena_read.athdf(fname, quantities=['vel1', 'vel2', 'vel3', 'rho', 'press'], raw=True)
    else:
        data = athena_read.athdf(fname, quantities=['vel1', 'vel2', 'rho', 'press'], raw=True)
        
    levels = data['Levels']
    nlevels = size(levels)
    
    xmin = 0.  ;  xmax = 0.  ;   ymin = 0.  ;  ymax = 0.
    
    print("maximal level is ", levels.max())
    print(nlevels, " blocks in total")

    if zslice is None:
        z = data['x3v']
        zslice = (z.max()+z.min())/2.

    clf()
    fig = figure()
    gs = gridspec.GridSpec(1, 2, width_ratios=[0.945,0.045])
    ax = subplot(gs[0])

    for k in arange(nlevels):
        x = data['x1v'][k,:] 
        y = data['x2v'][k,:] 
        z = data['x3v'][k,:] 
        dz = z[1]-z[0]
            
        if (z.max() >= (zslice-dz))*(z.min() <= (zslice+dz)):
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
                
            # x2, y2 = meshgrid(x-xstar,y-ystar)
            # r = sqrt(x2*x2+y2*y2+zslice**2)
             
            if iflinear: 
                rho1 = data['rho'][k,kzslice1,:,:]
                rho2 = data['rho'][k,kzslice2,:,:]
                rho = (zslice-z[kzslice1]) * (rho2-rho1) / (z[kzslice2]-z[kzslice1])+rho1
                vx1 = data['vel1'][k,kzslice1,:,:]
                vx2 = data['vel1'][k,kzslice2,:,:]
                vx = (zslice-z[kzslice1]) * (vx2-vx1) / (z[kzslice2]-z[kzslice1])+vx1
                vy1 = data['vel2'][k,kzslice1,:,:]
                vy2 = data['vel2'][k,kzslice2,:,:]
                vy = (zslice-z[kzslice1]) * (vy2-vy1) / (z[kzslice2]-z[kzslice1])+vy1
                vz1 = data['vel3'][k,kzslice1,:,:]
                vz2 = data['vel3'][k,kzslice2,:,:]
                vz = (zslice-z[kzslice1]) * (vz2-vz1) / (z[kzslice2]-z[kzslice1])+vz1
            else:    
                rho = data['rho'][k,kzslice, :, :]
                vx = data['vel1'][k,kzslice1,:,:]
                vy = data['vel2'][k,kzslice1,:,:]
                vz = data['vel3'][k,kzslice1,:,:]
            # print(rho.min(), rho.max())    
            pc=ax.pcolormesh(x, y, maximum(minimum(log10(rho),vrange[1]),vrange[0]), vmin = vrange[0], vmax = vrange[1], cmap = 'hot')
            alias=1
            streamplot(x[::alias], y[::alias], vx[::alias, ::alias], vy[::alias, ::alias], color = 'w', density = maximum(2.**(-2-double(levels[k])), 0.1))
            xmin = minimum(xmin, x.min()) ; xmax = maximum(xmax, x.max())
            ymin = minimum(ymin, y.min()) ; ymax = maximum(ymax, y.max())
            if domainnet:
                ax.plot([x.min(), x.max()], [y.min(), y.min()], 'g:')
                ax.plot([x.min(), x.max()], [y.max(), y.max()], 'g:')
                ax.plot([x.min(), x.min()], [y.min(), y.max()], 'g:')
                ax.plot([x.max(), x.max()], [y.min(), y.max()], 'g:')
            
    if xrange is not None:
        xmin = maximum(xmin, xrange[0])
        xmax = minimum(xrange[1], xmax)
        
    if yrange is not None:
        ymin = maximum(yrange[0], ymin)
        ymax = minimum(yrange[1], ymax)
    ax.set_xlabel(r'$X$, $R_\odot$')  ;  ax.set_ylabel(r'$Y$, $R_\odot$')
    cax = subplot(gs[1])
    cb = colorbar(mappable=pc, cax=cax)
    cb.set_label(r'$\log_{10}\rho$')
    
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(xmin, xmax)

    ax.set_title(r'$t = '+str(round(data['Time'],2))+'$') # +', '+'z = '+str(zslice))

    xs, ys = starcoords(data['Time'])
    ax.plot([xs], [ys], '*k', markersize = 20.0, mfc='none')
    ttmp = arange(1000)/double(1000) * sqrt((rper/(1.-ecc))**3/addmass) * 2.*pi
    xs, ys = starcoords(ttmp)
    ax.plot(xs, ys, ':w')    
    
    fig.set_size_inches(figscale,0.8 * (ymax-ymin)/(xmax-xmin)*figscale)
    
    ax.set_aspect('equal', 'box')
    fig.tight_layout()
    
    # title(r'z = '+str(zslice))
    savefig(ddir+'/arawXY'+'{:05d}'.format(nfile)+modifier+'.png', DPI=1000)

if(size(sys.argv)>1):
    # additional flag makes the code automatically calculate the movie
    nplot(100,400)
    