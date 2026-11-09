import numpy as np
import matplotlib.pyplot as plt
from harris import get_harris_corners, dist2
from a3 import load

def harris(im, kept_corners=3000):
    bw_im = im @ [0.299, 0.587, 0.114]                  
    corner_strength_map, coords = get_harris_corners(bw_im)            
    xy = coords[::-1].T.astype(float)               
    strength = corner_strength_map[coords[0], coords[1]] 
    order = np.argsort(-strength)    
    best = order[:kept_corners]       
    return xy[best], strength[best]

def anms(xy, strength, kept_corners=500, c_robust=0.9):
    distance_table = dist2(xy, xy)   
    stronger = strength.reshape(-1, 1) < c_robust * strength.reshape(1, -1)                       
    distance_table[~stronger] = np.inf                                           
    r_suppression = distance_table.min(axis=1)     
    order = np.argsort(-r_suppression)        
    best = order[:kept_corners]              
    return xy[best]                                  