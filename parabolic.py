from numpy import *
from matplotlib import gridspec

import os
import sys
import glob
sys.path.append("/Users/pasha/athena/vis/python")
# import athena_read

from scipy.optimize import root_scalar

# for T1C: tper = 100. rper = 300. addmass = 1e6
# for T3C/D3C: tper = 100. rper = 30. addmass = 1e3
# D3: tper = 100 rper=100 addmass = 1e3
# for GT: rper = 30.  rzero = 100. (tper = 20.0, using tabread.py)
# for D4: rper = 100 tper = 100 addmass = 3e4
# for D6g: rper = 300 tper = 100 addmass = 1e6

tper = 100.0 # for the star frame (time before pericenter)
rper = 100.0
addmass = 3e3
rstar = 10.
mstar = 3.

def star_coords(time, rzero = 100.):
    # finding the root of Barker's equation, black hole frame
    f0 = arccos(2.*rper/rzero-1.)
    t0 = sqrt(2.*rper**3/addmass)*tan(f0/2.)*(1.+tan(f0/2.)**2/3.)
    print("f0 = ", f0)
    print("t0 = ", t0)
    f = root_scalar(time_from_anomaly, args=(time-t0), bracket = [-pi*0.99, pi*0.99])
    print("true anomaly ",f)
    r = 2.*rper/(1.+cos(f.root))
    x = r * cos(f.root+f0)
    y = r * sin(f.root+f0)
    
    return x,y

def time_from_anomaly(f, dt):
    # Barker's equation
    tf = tan(f/2.)
    return sqrt(2.*rper**3/addmass)*tf*(1.+tf**2/3.) - dt

def anomaly_from_time(t):
    f = root_scalar(time_from_anomaly, args=t-tper, bracket = [-pi*0.99, pi*0.99])
    return f.root

def BHcoords(time):
    # finding the root of Barker's equation, star frame (BH coordinates)
    f = root_scalar(time_from_anomaly, args=(time-tper), bracket = [-pi*0.99, pi*0.99])
    print("true anomaly ",f)
    r = 2.*rper/(1.+cos(f.root))
    x = r * cos(f.root)
    y = r * sin(f.root)
    
    return x,y

def tangent(x, y, f0 = None):
    '''
    tangent to parabolic trajectory
    '''
    if f0 is None:
        f = root_scalar(time_from_anomaly, args=-tper, bracket = [-pi*0.99, pi*0.99])
        f0 = f.root
    # print("f0 = ", f0)
    
    theta = arctan2(y,x)
    
    norm = sqrt(2.*(1.+cos(theta-f0)))
    
    dx = - (sin(theta)+sin(f0))/norm
    dy = (cos(theta)+cos(f0))/norm
    
    return dx, dy
