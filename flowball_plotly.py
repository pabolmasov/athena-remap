import matplotlib
from matplotlib import rc
import numpy
from numpy import *
import numpy.ma as ma
from pylab import *
from scipy.optimize import root_scalar
from scipy.integrate import *
from scipy.interpolate import interp1d, griddata, RegularGridInterpolator
from scipy.signal import *
import os

import h5py

import plotly.graph_objects as go
import plotly.express as px

# import parabolic as par
tscale = 0.442717 # hours; assuming distances are in Rsun, masses in Msun
import parabolic as par



sys.path.append("../vis/python")
# sys.path.append("/Users/pasha/athena/vis/python")
import athena_read

def integral_lines(x, y, z, bx, by, bz, xstarts, ystarts, zstarts, rfilter = None, bmin = 0.):
    '''
    finds an integral line of a vector field    
    '''
    
    # print(shape(bx))
    # print(shape(z))
    
    bxfun = RegularGridInterpolator((z,y,x), bx, bounds_error=False)
    byfun = RegularGridInterpolator((z,y,x), by, bounds_error=False)
    bzfun = RegularGridInterpolator((z,y,x), bz, bounds_error=False)

    if rfilter is not None:
        rrfun = RegularGridInterpolator((z,y,x), rfilter, bounds_error=False)
    else:
        rrfun = lambda x: 1.0
    
    nr = size(xstarts)

    xlist = [] ; ylist = [] ; zlist = [] ; bits = []
    
    maxlength = (x.max() - x.min())
    nitmax = 1000 
    italias = 5
    
    dx = x[1]-x[0] ; dy = y[1]-y[0] ; dz = z[1]-z[0]
    
    dl = minimum(minimum(dx, dy), dz) * 0.1
    
    bxcurrent = bxfun([0., 0., 0.])
    
    # ii = input(bxcurrent)
    for k in arange(nr):
        xcurrent = xstarts[k] ; ycurrent = ystarts[k] ;  zcurrent = zstarts[k] 
        # print(zcurrent)
        # ii = input("Z")
        length = 0. ;  nit = 0  ; bnorm = 1.0 ; rr = 1.0
        xlistk = [] ; ylistk = [] ; zlistk = [] ; blistk = []
        while (xcurrent > x.min()) & (xcurrent < x.max()) & (ycurrent > y.min()) & (ycurrent < y.max()) & (zcurrent > z.min()) & (zcurrent < z.max()) & (length <= maxlength) & (nit < nitmax) & (bnorm > bmin) & (rr > 0.):
            # print(xcurrent, ycurrent, zcurrent)
            bxcurrent = bxfun([zcurrent, ycurrent, xcurrent])[0]
            bycurrent = byfun([zcurrent, ycurrent, xcurrent])[0]
            bzcurrent = bzfun([zcurrent, ycurrent, xcurrent])[0]
            rr = rrfun([zcurrent, ycurrent, xcurrent])[0]
            # print(bxcurrent)
            bnorm = sqrt(bxcurrent**2 + bycurrent**2 + bzcurrent**2)
            if (bnorm < bmin) or isnan(bnorm) or (rr < 0.):
                break
            xcurrent1 = xcurrent + bxcurrent/bnorm * dl / 2. 
            ycurrent1 = ycurrent + bycurrent/bnorm * dl / 2. 
            zcurrent1 = zcurrent + bzcurrent/bnorm * dl / 2. 
            bxcurrent = bxfun([zcurrent1, ycurrent1, xcurrent1])[0]
            bycurrent = byfun([zcurrent1, ycurrent1, xcurrent1])[0]
            bzcurrent = bzfun([zcurrent1, ycurrent1, xcurrent1])[0]
            xcurrent += bxcurrent/bnorm * dl 
            ycurrent += bycurrent/bnorm * dl 
            zcurrent += bzcurrent/bnorm * dl 
            length += dl ; nit += 1
            # ii = input(rrfun([zcurrent, ycurrent, xcurrent]))
            if ((nit % italias) == 0) & (rrfun([zcurrent, ycurrent, xcurrent]) > 0.):
                xlistk.append(xcurrent)   ; ylistk.append(ycurrent) ; zlistk.append(zcurrent)
                blistk.append(bnorm)

        if nit > 2:
            if (size(xlistk) > 2):
                # print(nit, " steps")
                xlist.append(xlistk)  ;  ylist.append(ylistk)  ; zlist.append(zlistk) ; bits.append(blistk)

    return xlist, ylist, zlist, bits
        
def Bcube(nfile, ddir = 'D3', prefix = 'pois.prim', qua = 'rho', tcor = 0., minlevel=2, iflog = True, alias = None, seedalias = 5, xrange=None, yrange=None, zrange = None, nx = 256, ny = 256, nz = 64, flyaround = False, vrange = None, ifstream = False, tracercut = 0.1, qcut = None, bmin = 1e-6, starframe = True, scaleshift = 30., camtheta = pi/3., camphi = -pi/2., ifshow = False, figscale = 2):
    '''
    starframe stays for star frame 
    '''
    filename = ddir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'
      

    if ifstream:
        data = athena_read.athdf(filename, quantities = [qua, 'Bcc1', 'Bcc2', 'Bcc3', 'r0'], raw = True)
    else:
        data = athena_read.athdf(filename, quantities = [qua], raw = True)
        
    if vrange is None:
        if iflog:
            vmin = log10(quantile(data[qua][data[qua]>0.], 0.5)) ; vmax = log10(quantile(data[qua][data[qua]>0.], 0.99))
        else:
            vmin = quantile(data[qua], 0.1); vmax = quantile(data[qua], 0.99)
    else:
        vmin = vrange[0]
        vmax = vrange[1]
    # vmin = -8.5 ; vmax = -5.5
    
    print(vmin, vmax)
    
    levels = data['Levels']
    print("maximal level is ", levels.max())
    nlevels=size(levels)
    print(nlevels, " blocks in total")
    
    xBH, yBH = par.BHcoords(data['Time']+tcor)
    print("distance = ", sqrt(xBH**2+yBH**2))
    if starframe:
        xstar = - xBH ; ystar = - yBH
    else:
        xstar = 0. ; ystar = 0.
        xBH = 0. ; yBH = 0.
    
    x = data['x1v']
    y = data['x2v']
    z = data['x3v']
    
    if xrange is None:
        xrange = [x.min(), x.max()]
    
    if yrange is None:
        yrange = [y.min(), y.max()]
    
    if zrange is None:
        zrange = [z.min(), z.max()]
    
    xnew = arange(nx)/double(nx) * (xrange[1]-xrange[0]) + xrange[0]
    ynew = arange(ny)/double(ny) * (yrange[1]-yrange[0]) + yrange[0]
    znew = arange(nz)/double(nz) * (zrange[1]-zrange[0]) + zrange[0]
    
    #    znew3, ynew3, xnew3 = meshgrid(znew, ynew, xnew, indexing='ij')
    znew3, ynew3, xnew3 = meshgrid(znew, ynew, xnew, indexing='ij')
    
    dznew = znew[1]-znew[0] ; dynew = ynew[1]-ynew[0] ; dxnew = xnew[1]-xnew[0]
    
    Bz = zeros([nz,ny,nx]) ;    By = zeros([nz,ny,nx]) ;     Bx = zeros([nz,ny,nx]) ;     qq = zeros([nz,ny,nx]) 
    rr0 = zeros([nz,ny,nx]) 
    mpress = zeros([nz,ny,nx])
    npoints = zeros([nz, ny, nx])
    #     qq[:] = vmin-1
    
    bstreamlist = [] ; surfacelist = []
    
    for k in arange(nlevels):
        if (levels[k]>=minlevel) & (x[k,:].min() <= xrange[1]) & (x[k,:].max() >= xrange[0]) &  (y[k,:].min() <= yrange[1]) & (y[k,:].max() >= yrange[0]):
            z3, y3, x3 = meshgrid(squeeze(z[k,:]), squeeze(y[k,:]), squeeze(x[k,:]), indexing = 'ij')
            dx = x[k, 1]-x[k, 0] ; dy = y[k, 1] - y[k,0] ; dz = z[k, 1] - z[k, 0]
            # if iflog:
            #    q = log10(data[qua][k,:])
            #else:
            q = squeeze(data[qua][k,:])
        
            B1 = data['Bcc1'][k,:] ; B2 = data['Bcc2'][k, :] ; B3 = data['Bcc3'][k,:]
            if ifstream:
                r0 = data['r0'][k,:]
                # print("tracer = ", r0.min(), "..", r0.max())
            if alias is not None:
                x3 = x3[::alias, ::alias, ::alias]
                y3 = y3[::alias, ::alias, ::alias]
                z3 = z3[::alias, ::alias, ::alias]
                q = q[::alias, ::alias, ::alias]
                B1 = B1[::alias, ::alias, ::alias]
                B2 = B2[::alias, ::alias, ::alias]
                B3 = B3[::alias, ::alias, ::alias]
                if ifstream:
                    r0 = r0[::alias, ::alias, ::alias]

            w = (xnew3 >= (x3.min()-dx-dxnew)) & (xnew3 <= (x3.max()+dx+dxnew)) &  (ynew3 >= (y3.min()-dy-dynew)) & (ynew3 <= (y3.max()+dy+dynew)) &  (znew3 >= (z3.min()-dz-dznew)) & (znew3 <= (z3.max()+dz+dznew))
            # w = (xnew3 >= (x3.min())) & (xnew3 <= (x3.max())) &  (ynew3 >= (y3.min())) & (ynew3 <= (y3.max())) &  (znew3 >= (z3.min())) & (znew3 <= (z3.max()))
            if w.sum() > 0:    
                # print("block ",k,"/",nlevels, "; ", w.sum(), " points")
                r3 = zeros([size(x3),3])  ; r3new = zeros([w.sum(),3])
                r3[:,0] = x3.flatten() ; r3[:,1] = y3.flatten() ; r3[:,2] = z3.flatten()
                r3new[:,0] = xnew3[w].flatten() ; r3new[:,1] = ynew3[w].flatten() ; r3new[:,2] = znew3[w].flatten()  
                
                qq[w] = griddata((x3.flatten(), y3.flatten(), z3.flatten()), q.flatten(), (xnew3[w], ynew3[w], znew3[w]), method = 'nearest')    
                Bx[w] = griddata((x3.flatten(), y3.flatten(), z3.flatten()), B1.flatten(), (xnew3[w], ynew3[w], znew3[w]), method = 'nearest')   
                By[w] =griddata((x3.flatten(), y3.flatten(), z3.flatten()), B2.flatten(), (xnew3[w], ynew3[w], znew3[w]), method = 'nearest')    
                Bz[w] = griddata((x3.flatten(), y3.flatten(), z3.flatten()), B3.flatten(), (xnew3[w], ynew3[w], znew3[w]), method = 'nearest')
                if ifstream:
                    rr0[w] = griddata((x3.flatten(), y3.flatten(), z3.flatten()), r0.flatten(), (xnew3[w], ynew3[w], znew3[w]), method = 'nearest')
                mpress[w] = griddata((x3.flatten(), y3.flatten(), z3.flatten()), (B1**2+B2**2+B3**2).flatten(), (xnew3[w], ynew3[w], znew3[w]), method = 'nearest')/2.
                npoints[w] += 1
                
            # surfacelist.append(go.Isosurface(x=x3.flatten(), y=y3.flatten(), z=z3.flatten(), value=log10(q.flatten()), isomin=vmin, isomax=vmax, caps=dict(x_show=False, y_show=False, z_show = False), surface_count = 5, opacity = 0.5))
            
#    mpress1 = copy(mpress) * 0.
            
    # smoothing mpress:
#    for dk in arange(3)-1:
#        for dj in arange(3)-1:
##            for di in arange(3)-1:
#                mpress1 += roll(mpress, (dk, dj, di))
                
#    mpress1 /= 9.
                
                
    print("interpolated range = ", qq.min(), " to ", qq.max())
    print("interpolated range Bx = ", Bx.min(), " to ", Bx.max())
    print("interpolated range By = ", By.min(), " to ", By.max())
    print("interpolated range Bz = ", Bz.min(), " to ", Bz.max())
    wnan = isnan(Bx+By+Bz)
    print(isinf(Bx+By+Bz).sum(), " inf points out of ", nx*ny*nz)
    if wnan.sum() > 0:
        Bx[wnan] = 0. ; By[wnan] = 0.  ; Bz[wnan] = 0. ; mpress[wnan] = 0.
    
    wpos = mpress>0.
    bmin = (log10(mpress[wpos])).min() ; bmax = log10(mpress[wpos]).max()
        
    
    # print(qq[isfinite(qq)])
    # ii = input('isf')
    # qq = qq.flatten() ; npoints = npoints.flatten()
    # xnew3 = xnew3.flatten() ;  ynew3 = ynew3.flatten() ; znew3 = znew3.flatten()
    ww = (npoints>0) & (qq > 0.) & (mpress > 0.)
    w0 = (npoints <= 0) | (qq <= 0.) | (mpress <= 0.)
    qq[w0] = vmin
    # Bx[w0] = 0. ; By[w0] = 0. ; Bz[w0] = 0.
    
    
    #    qq[wnan] = 0.
    # xnew3 = xnew3[ww].flatten() ; ynew3 = ynew3[ww].flatten() ; znew3 = znew3[ww].flatten() ; qq = qq[ww].flatten()
    print((qq[ww]).min())
    
    bb = copy(mpress)
    
    if iflog:
        qq = log10(qq)     
        bb[wpos]= log10(mpress[wpos])-log10(mpress[wpos]).min()
        bmax = bb.max() ;  bmin = 0.
        bb[w0] = 0.
        if qcut is not None:
            qcut = log10(qcut)
    else:
        bb = Bx**2+By**2+Bz**2
        bb = Bz
        bmin = bb.min() ; bmax = bb.max()
        
    print("limits for B scale: ", bmin, bmax)
        
    xseeds = (xnew3[::seedalias,::seedalias,::seedalias]).flatten()
    yseeds = (ynew3[::seedalias,::seedalias,::seedalias]).flatten()
    zseeds = (znew3[::seedalias,::seedalias,::seedalias]).flatten()    

    rseeds = sqrt(xseeds**2+yseeds**2+zseeds**2)

    print(sqrt(xseeds**2+yseeds**2+zseeds**2).min())
    
    # additional radial filter (no field lines to draw nead the BH)
    xseeds = xseeds[rseeds > 50.]
    yseeds = yseeds[rseeds > 50.]
    zseeds = zseeds[rseeds > 50.]
    
    print(sqrt(xseeds**2+yseeds**2+zseeds**2).min())
    
    if ifstream:
        print("field line integration")
        print(shape(xseeds))
        if qcut is not None:
            print(shape(qq), shape(rr0), shape(Bx))
            xlines, ylines, zlines, blines = integral_lines(xnew, ynew, znew, Bx, By, Bz, xseeds.flatten(), yseeds.flatten(), zseeds.flatten(), rfilter = minimum(rr0 - tracercut, qq-qcut), bmin = bmin)
        else:
            xlines, ylines, zlines, blines = integral_lines(xnew, ynew, znew, Bx, By, Bz, xseeds.flatten(), yseeds.flatten(), zseeds.flatten(), rfilter = rr0 - tracercut, bmin = bmin)
        print("field line integration finished, ", shape(xlines), " = ", shape(ylines), " = ", shape(zlines), " = ", shape(blines), " lines to plot")
        testline  = []
        
        nlines = shape(xlines)[0]
        
        # print(blines)
        for k in arange(nlines):
            # print(k)
            if k ==0:
                cbardict = dict(thickness=10*figscale, title=dict(text=r'$\log_{10}B$',font=dict(size=16*figscale, family='Times New Roman')),titleside='bottom')
                testline.append(go.Scatter3d(x = xlines[k], y = ylines[k], z = zlines[k], line = dict(color=log10(blines[k]), width=3*figscale, colorscale='hot_r', colorbar=cbardict), mode='lines', showlegend=False))
            else:
                testline.append(go.Scatter3d(x = xlines[k], y = ylines[k], z = zlines[k], line = dict(color=log10(blines[k]), width=3*figscale, colorscale='hot_r'), mode='lines', showlegend=False))
    
    xnew3 = xnew3.flatten() ;  ynew3 = ynew3.flatten() ; znew3 = znew3.flatten() ;  qq = qq.flatten() ; bb = bb.flatten() ; rr0 = rr0.flatten()
    mpress = mpress.flatten()
    Bx = Bx.flatten() ; By = By.flatten() ; Bz = Bz.flatten()
    wnan = isnan(qq)
    print(wnan.sum())
       
    cbardict = dict(thickness=10*figscale, title=dict(text=r'$\log_{10}P$',font=dict(size=16*figscale, family='Times New Roman')),titleside='bottom')
    surfacelist.append(go.Isosurface(x=xnew3, y=ynew3,z=znew3, value=qq, isomin=vmin, isomax=vmax, caps=dict(x_show=False, y_show=False, z_show = False), surface_count = 5, opacity = 0.2, colorscale='gray', showscale=False, colorbar = cbardict))
    # surfacelist.append(go.Isosurface(x=xnew3, y=ynew3,z=znew3, value=bb, isomin=0., isomax=bmax, caps=dict(x_show=False, y_show=False, z_show = False), surface_count = 3, opacity = 0.5, colorscale='hot'))
    # bstreamlist.append(go.Streamtube(x=xnew3, y=ynew3,z=znew3, u=Bx / sqrt(mpress.max()) * 0.5, v=By / sqrt(mpress.max()) * 0.5, w=Bz / sqrt(mpress.max()) * 0.5, starts = dict(x = xseeds, y = yseeds,z = zseeds), maxdisplayed = 100, colorscale='viridis'))

    # adding the BH image
    # fig.add_scatter(x = [0.], y = [0.], z = [0.], marker = dict(color='black', size=10), name='BH')
    # scale segment
    
    scale = [go.Scatter3d(x = [scaleshift*sin(camphi),scaleshift*sin(camphi)], y = [scaleshift*cos(camphi),scaleshift*cos(camphi)], z = [0.,10.], mode = 'lines', line = dict(color='black', width = 2*figscale), marker = dict(color=[0], size=10*figscale, colorscale='magma', opacity=1.0), showlegend=False), 
             go.Scatter3d(x = [scaleshift*sin(camphi),scaleshift*sin(camphi)], y = [scaleshift*cos(camphi),scaleshift*cos(camphi)], z = [0.,10.], mode = 'markers', marker = dict(size=1.0*figscale, color='black', opacity=1.0), showlegend=False)]
    
    scale.append(go.Scatter3d(x = [scaleshift*sin(camphi)+5.], y = [scaleshift * cos(camphi)], z = [5.*figscale], mode = 'text', text = r'10Rsun', showlegend=False, textfont=dict(size = 14*figscale, family='Times New Roman')))
    
    
    # initial orbit:
    # nu = -par.anomaly_from_time(data['Time']+tcor)
    if starframe:
        nu = arctan2(ystar, xstar)
    
        philoc = arctan2(ynew3-yBH, xnew3-xBH).flatten() % (2.*pi)
        phimin = philoc[rr0>tracercut].min() ; phimax = philoc[rr0>tracercut].max()
        phimin = maximum(phimin, pi/4.) ; phimax = minimum(phimax, 1.75*pi)
    else:
        phimin = pi/2. ; phimax  = pi*1.5
    rper = 100.  ; nphi = 100
    # dphi = sqrt((xrange[1]-xrange[0])**2+(yrange[1]-yrange[0])**2) / sqrt(xstar**2+ystar**2) * 0.6
    print("phi ~ ", phimin, phimax)
    # phimin = maximum(nu - dphi, 0.1-pi) ; phimax = minimum(nu + dphi, pi-0.1)

    phitmp = (phimax - phimin) *  (arange(nphi)/double(nphi)) + phimin
    rtmp = 2. * rper / (1.-cos(phitmp))
    
    #if starframe:
    orbit = [go.Scatter3d(x = rtmp * cos(phitmp)+xBH, y = rtmp * sin(phitmp)+yBH, z = phitmp*0.0, line = dict(color='green', width=5*figscale), mode='lines', showlegend=False)]
    #else:
    #    orbit = []
    
    if starframe:
        print("distance = ", sqrt(xBH**2+yBH**2))
        bhdot = [go.Scatter3d(x = [xBH/sqrt(xBH**2+yBH**2) * 0.,xBH/sqrt(xBH**2+yBH**2)  * (xrange[1]-xrange[0])*0.5], y = [yBH/sqrt(xBH**2+yBH**2) * 0.,yBH/sqrt(xBH**2+yBH**2) * (yrange[1]-yrange[0])*0.5], z = [0.,0.], mode = 'lines', line = dict(color='red', width=2*figscale),  showlegend=False)]
    else:
        bhdot = [go.Scatter3d(x = [xBH,xBH], y = [xBH,yBH], z = [0.,0.], mode = 'markers', marker = dict(color='black', size=10, opacity=1.0), showlegend=False)]    
            
    scene = dict(
        xaxis = dict(showbackground=False, showgrid=False, visible=False),
        yaxis = dict(showbackground=False, showgrid=False, visible=False),
        zaxis = dict(showbackground=False, showgrid=False, visible = False),
        aspectmode='data'
    )

    layout = go.Layout(scene=scene)    
    
    if ifstream:        
        fig = go.Figure(data=surfacelist + testline + bhdot + orbit + scale, layout = layout)
    else:
        fig = go.Figure(data=surfacelist+bhdot+ bhdot + orbit, layout = layout)

    camera = dict(
        up=dict(x=0, y=0, z=0.5),
        center=dict(x=0, y=0, z=0),
        eye=dict(x=1.0 * sin(camtheta) * cos(camphi), y=1.0 * sin(camtheta) * sin(camphi), z=1.0 * cos(camtheta))
    )
    

    name = qua
    fig.update_layout(scene_camera=camera, title=dict(text=str(round((data['Time']+tcor-par.tper)*tscale/24.,2))+'d', font=dict(size=16*figscale)),coloraxis_showscale=False, width=500*figscale, height=400*figscale)
    
    # font properties 
    #    fig.update_layout(
    #        font = dict(
    #            family="Times New Roman",
    #            size=10*figscale
    #        )
    #    )
    
    
    if flyaround:
        nf = 100
        
        theta = pi/3.
        phi = arange(nf)/double(nf-1) * 2. * pi
        
        for k in arange(nf):
            camera = dict(
                up=dict(x=0, y=0, z=1),
                center=dict(x=0, y=0, z=0),
                eye=dict(x=1.5 * sin(theta) * cos(phi[k]), y=1.5 * sin(theta) * sin(phi[k]), z=1.5 * cos(theta))
            )      
            fig.update_layout(scene_camera=camera, coloraxis_showscale=False)
            print("azimuth ", phi[k])
            fig.write_image(filename+'_flow{:05d}'.format(k)+'.png')

    else:
        # fig.set_size_inches(10.,10.)
        fig.write_image('flow.png')
        fig.write_html('flow.html', auto_open=True)
        if ifshow:
            fig.show()
    
def volcontour(nfile, ddir = 'D3', prefix = 'pois.prim', qua = 'rho', tcor = 0., minlevel=2, iflog = True, alias = None, xrange=None, yrange=None):

    filename = ddir+'/'+prefix+'.'+'{:05d}'.format(nfile)+'.athdf'

    data = athena_read.athdf(filename, quantities = [qua], raw = True)
    
    levels = data['Levels']
    print("maximal level is ", levels.max())
    nlevels=size(levels)
    print(nlevels, " blocks in total")
    
    x = data['x1v']
    y = data['x2v']
    z = data['x3v']
    
    if xrange is None:
        xrange = [x.min(), x.max()]
    
    if yrange is None:
        yrange = [y.min(), y.max()]

    if alias is not None:
        x = x[:,::alias]
        y = y[:,::alias]
        z = z[:,::alias]
    
    if iflog:
        vmin = log10(data[qua].min()) ; vmax = log10(data[qua].max())
    else:
        vmin = data[qua].min() ; vmax = data[qua].max()
    
    surfacelist = []
    
    for k in arange(nlevels):
        if  (levels[k]>=minlevel) & (x[k,:].min() < xrange[1]) & (x[k,:].max() > xrange[0]) &  (y[k,:].min() < yrange[1]) & (y[k,:].max() > yrange[0]):
            z3, y3, x3 = meshgrid(z[k,:].flatten(), y[k,:].flatten(), x[k,:].flatten(), indexing = 'ij')
            if iflog:
                q = log10(data[qua][k,:])
            else:
                q = data[qua][k,:]
        
            if alias is not None:
                q = q[::alias, ::alias, ::alias]
            # q = x3**2 + y3**2 + z3**2 #!!!temporary
            # vmin = 1.0 ; vmax = 100.
            surfacelist.append(go.Isosurface(x=x3.flatten(), y=y3.flatten(),z=z3.flatten(), value=q.flatten(), isomin=vmin, isomax=vmax, caps=dict(x_show=False, y_show=False, z_show = False), surface_count = 1, opacity = 0.5))
    
    
    fig = go.Figure(data=surfacelist)
    
    camera = dict(
        up=dict(x=0, y=0, z=1),
        center=dict(x=0, y=0, z=0),
        eye=dict(x=1.25, y=1.25, z=1.25)
    )

    name = qua
    fig.update_layout(scene_camera=camera, title=name)
    
    fig.show()
    # savefig('volumes.png')
    # close()        
    
def frombox(nfile, qua = 'rho', ddir = 'tintoD3d', iflog=False):
    
    filename = ddir+'/from_array.prim.'+'{:05d}'.format(nfile)+'.athdf'
    hfile = h5py.File(filename+'_'+qua+'_tabbox.hdf5', 'r')
    
    geom=hfile["geometry"]
    glo=hfile["globals"]
    x = geom['x'][:] ; y = geom['y'][:]  ; z = geom['z'][:]
    
    x3, y3, z3 = meshgrid(x, y, z, indexing = 'ij')
    
    q = hfile[qua][qua][:]
    
    if iflog:
        vmin = log10(q[q>0.].min())
        vmax = log10(q[q>0.].max())
        q = log10(q)
    else:
        vmin = q.min()
        vmax = q.max()
    
    hfile.close()
    
    fig = go.Figure(data=go.Isosurface(x=x3.flatten(), y=y3.flatten(),z=z3.flatten(), value=q.flatten(), isomin=vmin, isomax=vmax, caps=dict(x_show=False, y_show=False, z_show = False), surface_count = 10, opacity = 0.5))
    
    camera = dict(
        up=dict(x=0, y=0, z=1),
        center=dict(x=0, y=0, z=0),
        eye=dict(x=1.25, y=1.25, z=1.25)
    )

    name = qua
    fig.update_layout(scene_camera=camera, title=name)
    fig.write_html('flow.html', auto_open=True)
    if ifshow:
        fig.show()
    # else:
    #     fig.close()
    
def Bcubeset(narr, ddir = 'tintoD3_high600', prefix = 'from_array.prim', tcor = 1630.):
    
    
    for k in narr:
        filename = ddir+'/'+prefix+'.'+'{:05d}'.format(k)+'.athdf'
        if os.path.exists(filename):
            Bcube(k, ddir = ddir, prefix = prefix, tcor = tcor, iflog = True, minlevel=0, alias=2, xrange = [-300, 500], yrange = [-300, 300], zrange = [-100.,100.], nx = 256, ny = 192, nz = 64, starframe = False, camtheta = pi/3., camphi = pi/2., vrange = [-7,-5],flyaround=False, qua='rho', ifstream=True, seedalias=10, tracercut = 0.995, qcut = 3e-8, bmin = 1e-4)
            os.system('cp flow.png '+ddir+'/flow{:05d}'.format(k)+'.png')
        else:
            print(filename+" not found\n")
        # close('all')
    
if False:
    Bcubeset(arange(500)*10+300, ddir = 'tintoD3_high600', prefix = 'from_array.prim', tcor = 1630.)
    
# ffmpeg -f image2 -r 15 -pattern_type glob -i 'models/tintoD3_high1/*_flow?????.png' -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2"  -pix_fmt yuv420p -b 4096k  models/flyaround.mp4
