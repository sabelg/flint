"""Describe observed camera directions; an occupied direction does not prove surface coverage."""
import numpy as np


def coverage(frames, center):
    direction=np.asarray([v.center-center for v in frames])
    direction/=np.linalg.norm(direction,axis=1,keepdims=True)
    azimuth=np.sort(np.degrees(np.arctan2(direction[:,0],direction[:,2]))%360)
    elevation=np.degrees(np.arcsin(direction[:,1]))
    gaps=np.diff(np.r_[azimuth,azimuth[0]+360])
    counts=np.histogram(azimuth,bins=np.arange(0,361,30))[0]
    return dict(views=len(frames),azimuth_count_30deg=counts.tolist(),max_azimuth_gap_degrees=float(gaps.max()),
                median_azimuth_gap_degrees=float(np.median(gaps)),min_elevation_degrees=float(elevation.min()),
                max_elevation_degrees=float(elevation.max()),missing_sectors=[int(i*30) for i,v in enumerate(counts) if v==0])
