"""Every HDF5 file the plugin opens, reading or writing, with HDF5's metadata cache capped.

HDF5 lets that cache grow to 32 MB for each open file, and each MB of it costs the process about 7 MB: reading a
1,000-demo Isaac Lab file grew the upload's process by 217 MB, freed only when the file closed. Capped at 4 MB it
grows 27 MB and levels off, reading at the same speed (3.0 s for the 1,000 demos either way).
"""
import h5py

MDC_MAX = 4 * 2 ** 20
MDC_MIN = 2 ** 20


def open_hdf5(path, mode="r", **kw):
    """h5py.File(path, mode, **kw) with the metadata cache at most MDC_MAX. Raises what h5py.File raises."""
    f = h5py.File(path, mode, **kw)
    try:
        c = f.id.get_mdc_config()
        c.set_initial_size, c.initial_size = True, MDC_MIN
        c.min_size, c.max_size = MDC_MIN, MDC_MAX
        f.id.set_mdc_config(c)
    except BaseException:
        f.close()
        raise
    return f
