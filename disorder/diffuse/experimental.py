#!/usr/bin/env python3

import numpy as np

np.bool = bool

import h5py
import pyvista as pv

from functools import reduce

from disorder.diffuse import filters

def data(filename):

    f = h5py.File(filename, 'r')

    if 'MDHistoWorkspace' in f.keys():
        data = f['MDHistoWorkspace/data/']
    else:
        data = f['disorder/data']

    signal = data['signal'][...].T
    error_sq = data['errors_squared'][...].T

    if 'Q1' in data.keys():
        h = data['Q1'][...]
        k = data['Q2'][...]
        l = data['Q3'][...]
    elif 'D0' in data.keys():
        h = data['D0'][...]
        k = data['D1'][...]
        l = data['D2'][...]
    elif '[H,0,0]'in data.keys():
        h = data['[H,0,0]'][...]
        k = data['[0,K,0]'][...]
        l = data['[0,0,L]'][...]
    else:
        h = data['h'][...]
        k = data['k'][...]
        l = data['l'][...]

    f.close()

    h_min, k_min, l_min = h.min(), k.min(), l.min()
    h_max, k_max, l_max = h.max(), k.max(), l.max()

    mh, mk, ml = h.size, k.size, l.size

    nh = mh-1
    nk = mk-1
    nl = ml-1

    step_h = (h_max-h_min)/nh
    step_k = (k_max-k_min)/nk
    step_l = (l_max-l_min)/nl

    min_h = np.round(h_min+step_h/2, 4)
    min_k = np.round(k_min+step_k/2, 4)
    min_l = np.round(l_min+step_l/2, 4)

    max_h = np.round(h_max-step_h/2, 4)
    max_k = np.round(k_max-step_k/2, 4)
    max_l = np.round(l_max-step_l/2, 4)

    h_range, k_range, l_range = [min_h, max_h], [min_k, max_k], [min_l, max_l]

    return signal, error_sq, h_range, k_range, l_range, nh, nk, nl

def mask(signal, error_sq):
    """
    Mask of invalid values for signal and weights.

    Parameters
    ----------
    signal : nd array
        The signal.
    error_sq : nd array
        The weigts.

    Returns
    -------
    mask : nd-array, bool
        The mask of invalid values.

    """

    return measurement_mask(signal, error_sq) | (np.ma.getdata(signal) <= 0)


def measurement_mask(signal, error_sq):
    """A signed background-subtracted measurement is valid with finite positive variance."""
    variance = np.ma.getdata(error_sq)
    return (np.ma.getmaskarray(signal) | np.ma.getmaskarray(error_sq)
            | ~np.isfinite(np.ma.getdata(signal))
            | ~np.isfinite(variance) | (variance <= 0))

def measurement_bin_edges(old, new):
    """Disjoint voxel groups with uniformly spaced mean source coordinates."""
    if not isinstance(new, (int, np.integer)) or not 1 <= new <= old:
        raise ValueError("Invalid output bin count: {} for {} inputs".format(new, old))
    if new == 1:
        return np.array([0, old], dtype=int)
    # Consecutive centroid gaps are half the sum of adjacent group widths.
    # Alternating widths are therefore necessary and sufficient for a regular grid.
    even, odd = (new+1)//2, new//2
    choices = []
    for a in range(1, (old-odd)//even+1):
        b, rem = divmod(old-even*a, odd)
        if rem == 0:
            choices.append((abs(a-b), a, b))
    if not choices:
        raise ValueError("Cannot bin {} voxels into {} disjoint groups with "
                         "uniformly spaced centroids".format(old, new))
    _, a, b = min(choices)
    widths = np.empty(new, dtype=int)
    widths[::2], widths[1::2] = a, b
    return np.r_[0, np.cumsum(widths)]


def rebin_measurements(signal, error_sq, binsize, ranges):
    """Mean intensities, variances of the means and their center-coordinate ranges.

    Original voxel estimates are assumed independent. Each voxel enters exactly
    one group. An incomplete group is invalid so its reported centroid and
    normalization continue to describe the same measurement.
    """
    if np.shape(signal) != np.shape(error_sq) or np.ndim(signal) != 3:
        raise ValueError("Signal and variance must have the same 3D shape")
    if len(binsize) != 3 or len(ranges) != 3:
        raise ValueError("Three output sizes and coordinate ranges are required")
    invalid = measurement_mask(signal, error_sq)
    values = np.where(invalid, np.nan, np.ma.getdata(signal))
    variances = np.where(invalid, np.nan, np.ma.getdata(error_sq))
    extents = []
    for axis, (old, new, limits) in enumerate(zip(signal.shape, binsize, ranges)):
        edges = measurement_bin_edges(old, new)
        coords = np.linspace(*limits, old)
        first = (coords[0]+coords[edges[1]-1])/2
        last = (coords[edges[-2]]+coords[-1])/2
        extents.append([first, last])
        if old != new:
            shape = [1, 1, 1]
            shape[axis] = new
            widths = np.diff(edges).astype(float).reshape(shape)
            values = np.add.reduceat(values, edges[:-1], axis=axis)/widths
            variances = np.add.reduceat(variances, edges[:-1], axis=axis)/widths**2
    return values, variances, extents


def rebin(a, binsize):

    changed = np.array(binsize) != np.array(a.shape)

    if changed[0] and changed[1] and changed[2]:
        comp0 = weights(a.shape[0], binsize[0])
        comp1 = weights(a.shape[1], binsize[1])
        comp2 = weights(a.shape[2], binsize[2])
        b = filters.rebin0(a, comp0)
        c = filters.rebin1(b, comp1)
        d = filters.rebin2(c, comp2)
        return d
    elif changed[0] and changed[1]:
        comp0 = weights(a.shape[0], binsize[0])
        comp1 = weights(a.shape[1], binsize[1])
        b = filters.rebin0(a, comp0)
        c = filters.rebin1(b, comp1)
        return c
    elif changed[1] and changed[2]:
        comp1 = weights(a.shape[1], binsize[1])
        comp2 = weights(a.shape[2], binsize[2])
        b = filters.rebin1(a, comp1)
        c = filters.rebin2(b, comp2)
        return c
    elif changed[2] and changed[0]:
        comp2 = weights(a.shape[2], binsize[2])
        comp0 = weights(a.shape[0], binsize[0])
        b = filters.rebin2(a, comp2)
        c = filters.rebin0(b, comp0)
        return c
    elif changed[0]:
        comp0 = weights(a.shape[0], binsize[0])
        b = filters.rebin0(a, comp0)
        return b
    elif changed[1]:
        comp1 = weights(a.shape[1], binsize[1])
        b = filters.rebin1(a, comp1)
        return b
    elif changed[2]:
        comp2 = weights(a.shape[2], binsize[2])
        b = filters.rebin2(a, comp2)
        return b
    else:
        return a

def weights(old, new):

    weights = np.zeros((new,old))

    binning = old/new
    interval = binning

    row, col = 0, 0

    while row < weights.shape[0] and col < weights.shape[1]:

        if np.round(interval-col, 1) >= 1:

            weights[row,col] = 1
            col += 1

        elif interval == col:

            row += 1
            interval += binning

        else:

            partial = interval-col
            weights[row,col] = partial
            row += 1
            weights[row,col] = 1-partial
            col += 1
            interval += binning

    weights /= binning

    return weights

def crop(x, h_slice, k_slice, l_slice):

    if (h_slice[0] == 0 and h_slice[1] == x.shape[0] and
        k_slice[0] == 0 and k_slice[1] == x.shape[1] and
        l_slice[0] == 0 and l_slice[1] == x.shape[2]):

        return np.ascontiguousarray(x)

    else:

        return np.ascontiguousarray(x[h_slice[0]:h_slice[1],\
                                      k_slice[0]:k_slice[1],\
                                      l_slice[0]:l_slice[1]].copy(order='C'))

def factors(n):

    return np.unique(reduce(list.__add__,
      ([i, n/i] for i in range(1, int(n**0.5) + 1) if n % i == 0))).astype(int)

def punch(data, radius_h, radius_k, radius_l, h_range, k_range, l_range,
          centering='P', outlier=1.5, ptype='cuboid'):

    box = [int(round(radius_h)), int(round(radius_k)), int(round(radius_l))]

    # The bounds describe voxel centers, including after cropping and rebinning.
    sites = []
    for (low, high), n in zip((h_range, k_range, l_range), data.shape):
        coords = np.linspace(low, high, n)
        sites.append([(v, int(np.argmin(abs(coords-v))))
                      for v in range(int(np.ceil(low)), int(np.floor(high))+1)])

    for h, ih in sites[0]:
        for k, ik in sites[1]:
            for l, il in sites[2]:

                if reflections(h, k, l, centering=centering):

                    i_hkl = [ih, ik, il]

                    h0, h1 = i_hkl[0]-box[0], i_hkl[0]+box[0]+1
                    k0, k1 = i_hkl[1]-box[1], i_hkl[1]+box[1]+1
                    l0, l1 = i_hkl[2]-box[2], i_hkl[2]+box[2]+1

                    if (h0 < 0): h0 = 0
                    if (k0 < 0): k0 = 0
                    if (l0 < 0): l0 = 0

                    if (h1 >= data.shape[0]): h1 = data.shape[0]
                    if (k1 >= data.shape[1]): k1 = data.shape[1]
                    if (l1 >= data.shape[2]): l1 = data.shape[2]

                    region = data[h0:h1,k0:k1,l0:l1]
                    values = np.ma.getdata(region)
                    usable = ~np.ma.getmaskarray(region) & np.isfinite(values)

                    if ptype == 'ellipsoid':
                        x, y, z = np.meshgrid(np.arange(h0,h1)-i_hkl[0],
                                              np.arange(k0,k1)-i_hkl[1],
                                              np.arange(l0,l1)-i_hkl[2],
                                              indexing='ij')
                        usable &= ((x/max(1,box[0]))**2+(y/max(1,box[1]))**2
                                   +(z/max(1,box[2]))**2 <= 1)
                    if not np.any(usable):
                        continue
                    Q1, Q3 = np.percentile(values[usable], [25, 75])

                    interquartile = Q3-Q1

                    reject = (values > Q3+outlier*interquartile) | \
                             (values <  Q1-outlier*interquartile)
                    region[usable & reject] = np.nan

    return data

def outlier(signal, size):

    median = filters.median(signal, size)

    mad = filters.median(np.abs(signal-median), size=size)

    asigma = np.abs(mad*3*1.4826)

    mask = np.logical_or(signal < median-asigma, signal > median+asigma)
    signal[mask] = np.nan

    return signal

def reflections(h, k, l, centering='P'):

    # centering == 'P', 'R (rhombohedral axes, primitive cell)'
    allow = 1

    if centering == 'I':
        if (h+k+l) % 2 != 0:
            allow = 0

    elif centering == 'F':
        if (h+k) % 2 != 0 or (k+l) % 2 != 0 or (l+h) % 2 != 0:
            allow = 0

    elif centering == 'A':
        if (k+l) % 2 != 0:
            allow = 0

    elif centering == 'B':
        if (l+h) % 2 != 0:
            allow = 0

    elif centering == 'C':
        if (h+k) % 2 != 0:
            allow = 0

    elif centering == 'R(obv)': # (hexagonal axes, triple obverse cell)
        if (-h+k+l) % 3 != 0:
            allow = 0

    elif centering == 'R(rev)': # (hexagonal axes, triple reverse cell)
        if (h-k+l) % 3 != 0:
            allow = 0

    elif centering == 'H': # (hexagonal axes, triple hexagonal cell)
        if (h-k) % 3 != 0:
            allow = 0

    elif centering == 'D': # (rhombohedral axes, triple rhombohedral cell)
        if (h+k+l) % 3 != 0:
            allow = 0

    return allow

def correlations(fname, data, label, standard_errors=None):

    blocks = pv.MultiBlock()
    points = np.column_stack((data[0],data[1],data[2]))

    vectors = ['Correlation', 'Collinearity']
    scalars = ['Correlation']

    if label == 'vector-pair':
        datasets = [data[3], data[4]]
        pairs = data[5]
    elif label == 'scalar-pair':
        datasets = [data[3]]
        pairs = data[4]
    elif label == 'vector':
        datasets = [data[3], data[4]]
    elif label == 'scalar':
        datasets = [data[3]]

    form = vectors if label.startswith('vector') else scalars
    if label.endswith('pair'):
        labels = np.unique(pairs)
        for i, (t, array) in enumerate(zip(form, datasets)):
            for label in labels:
                mask = pairs == label
                blocks[t+'-'+label] = pv.PolyData(points[mask])
                blocks[t+'-'+label].point_data[t] = array[mask]
                if standard_errors is not None:
                    blocks[t+'-'+label].point_data[t+'_SEM'] = standard_errors[i][mask]
    else:
        for i, (t, array) in enumerate(zip(form, datasets)):
            blocks[t] = pv.PolyData(points)
            blocks[t].point_data[t] = array
            if standard_errors is not None:
                blocks[t].point_data[t+'_SEM'] = standard_errors[i]

    blocks.save(fname, binary=False)

def intensity(fname, h, k, l, intensity, B=np.eye(3)):

    T = np.eye(4)
    T[:3,:3] = B

    grid = pv.StructuredGrid(h, k, l)
    grid.point_data['intensity'] = intensity.flatten(order='F')
    grid.transform(T, inplace=True)
    grid.save(fname, binary=True)
