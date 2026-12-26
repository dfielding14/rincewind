"""Radial illumination for J1416+1223 from the COS MIRRORA acquisition."""
from pathlib import Path
import csv
import hashlib

import numpy as np

FILE = 'lc3410ckq_flt.fits'
URL = 'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST/product/' + FILE
DIGEST = 'e0a9d328902d62f274198357f9a392f03611c258f186e37398859a67883003a6'
R50_ARCSEC = .13


def centroid(f, scale, sky, radius, center):
    yy,xx = np.indices(f.shape)
    x,y = center
    for _ in range(16):
        good = np.hypot(xx-x,yy-y)*scale < radius
        weight = f[good] - sky
        x1,y1 = [np.average(a[good],weights=weight) for a in (xx,yy)]
        if np.hypot(x1-x,y1-y)<.01:
            return x1,y1
        x,y = x1,y1
    return x,y


def radial(f, scale, sky, center, aperture, edges, n=7):
    """Integrate actual pixels in a disk about aperture into rings about center."""
    xa,ya = aperture
    xc,yc = center
    yy,xx = np.indices(f.shape)
    keep = np.hypot(xx-xa,yy-ya)*scale <= 1.25+scale
    yy,xx,intensity = yy[keep],xx[keep],(f[keep]-sky)/n**2
    total = np.zeros(len(edges)-1)
    shifts = (np.arange(n)+.5)/n-.5
    for dy in shifts:
        for dx in shifts:
            in_disk = np.hypot(xx+dx-xa,yy+dy-ya)*scale < 1.25
            b = np.hypot(xx+dx-xc,yy+dy-yc)*scale
            total += np.histogram(b[in_disk],bins=edges,weights=intensity[in_disk])[0]
    return np.maximum(0.,total)


def read(path):
    from astropy.io import fits
    with fits.open(path) as d:
        assert d[0].header['ROOTNAME'] == 'lc3410ckq'
        assert d[0].header['OPT_ELEM'] == 'MIRRORA'
        assert d[0].header['FLATCORR'] == 'COMPLETE'
        # SCI 2 is the post-slew confirmation exposure, in counts/s.
        h = d['SCI',2].header
        f = d['SCI',2].data * h['EXPTIME']
        dq = d['DQ',2].data
        scale = d[0].header['PLATESC']
        ypk,xpk = np.unravel_index(f.argmax(),f.shape)
        assert np.hypot(xpk-h['CRPIX1'],ypk-h['CRPIX2']) < 2
        y,x = np.indices(f.shape)
        b = np.hypot(x-xpk,y-ypk)*scale
        bg = (b>2.) & (b<3.) & (dq==0)
        assert np.all(dq[b<1.3] == 0)
        sky = f[bg].mean()
        crop = slice(ypk-64,ypk+65),slice(xpk-64,xpk+65)
        image = f[crop]
        return image,scale,sky,(xpk-64,ypk-64)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help=FILE)
    parser.add_argument('stem',type=Path,help='prefix for .csv and .npz')
    parser.add_argument('--width',type=float,default=.025,help='annulus width in arcsec')
    args = parser.parse_args()
    assert hashlib.sha256(args.source.read_bytes()).hexdigest() == DIGEST
    f,scale,sky,origin = read(args.source)
    narrow = centroid(f,scale,sky,.20,(64.,64.))
    broad = centroid(f,scale,sky,1.25,narrow)
    edges = np.arange(0,1.5001,args.width)
    out = dict(blo=edges[:-1]/R50_ARCSEC,bhi=edges[1:]/R50_ARCSEC)
    print('Sky counts/pixel',sky,'center [0-based]',np.array(narrow)+origin,
          'broad',np.array(broad)+origin,'offset arcsec',np.linalg.norm(np.subtract(narrow,broad))*scale)
    variants = [('nuv',sky,narrow), ('wide_center',sky,broad), ('no_sky',0.,narrow)]
    for label,bg,center in variants:
        rate = radial(f,scale,bg,center,narrow,edges)
        out[label] = rate / rate.sum()
        cdf = np.r_[0.,out[label].cumsum()]
        print(label,'counts',rate.sum(),'rhalf',np.sqrt(np.interp(.5,cdf,edges**2)),
              'encircled',np.interp((np.arange(1,5)*R50_ARCSEC)**2,edges**2,cdf))
    # Broaden the radial CDF to give a measured half-light radius of .13".
    # Retain the full rescaled aperture flux, allowing more extended sightlines.
    native = np.r_[0.,out['nuv'].cumsum()]
    stretch = R50_ARCSEC / np.sqrt(np.interp(.5,native,edges**2))
    n = int(np.ceil(stretch*len(out['nuv'])))
    ext = np.arange(n+1)*args.width
    for name in ['nuv','wide_center','no_sky']:
        out[name] = np.pad(out[name],(0,n-len(out[name])))
    out['blo'],out['bhi'] = ext[:-1]/R50_ARCSEC,ext[1:]/R50_ARCSEC
    out['stretch'] = np.diff(np.interp((ext/stretch)**2,edges**2,native))
    data = dict(out,scale=scale,sky=sky,narrow=narrow,broad=broad,origin=origin,
                image=f,r50_arcsec=R50_ARCSEC,stretch_factor=stretch)
    np.savez_compressed(args.stem.with_suffix('.npz'),**data)
    with args.stem.with_suffix('.csv').open('w',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(out.keys())
        writer.writerows(zip(*out.values()))


if __name__ == '__main__':
    main()
