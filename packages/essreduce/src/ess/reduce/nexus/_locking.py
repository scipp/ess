# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Open HDF5 files that cannot be locked."""

import errno
from collections.abc import Callable
from typing import TypeVar

_T = TypeVar('_T')


# On ESS machines, some network filesystems are read-only.
# E.g., data that was ingested into SciCat, including raw data.
# HDF5 fails to open such files because it cannot lock the files.
# In this case, it is safe(*) to open the file without locking because:
#
# - For raw files, they were written on a separate machine and are synced
#   with the one running reduction software. So there cannot be concurrent
#   write and read accesses to the same file on the same filesystem.
#   The ground truth on the filesystem used by the file writer is protected
#   and cannot be corrupted by our reader.
# - For processed data, the file was copied to the read-only filesystem.
#   So the copy we are opening was not written by HDF5 directly and thus
#   locking has no effect anyway.
#
# When running on user machines, disabling locking can potentially corrupt
# files. But the risk is minimal because very few users will have read-only
# filesystems and do concurrent reads and writes.
#
# (*) Files on the read-only filesystem may still change while a file is open for
# reading if they get updated from the original file. E.g., when reading a file that is
# currently being written to. This can crash the reader. But our code is anyway not set
# up to deal with changing files, so the added risk is not significant.
#
# See https://github.com/HDFGroup/hdf5/blob/e9ab45f0f4d7240937d5f88055f6c217da80f0d4/doxygen/dox/file-locking.dox
# about HDF5 file locking.
def open_without_locking_if_needed(open_file: Callable[[bool | None], _T]) -> _T:
    """
    Open an HDF5 file for reading, without locking it if locking fails.

    Parameters
    ----------
    open_file:
        Opens the file. Takes the ``locking`` argument of :class:`h5py.File`:
        ``None`` for the default, ``False`` to not lock the file.

    Returns
    -------
    :
        What ``open_file`` returns.
    """
    try:
        return open_file(None)
    except OSError as err:
        if not _is_caused_by_locking(err):
            raise
        return open_file(False)


def _is_caused_by_locking(err: OSError) -> bool:
    if err.errno == errno.EROFS:
        # Read-only filesystem.
        # (According to https://www.ioplex.com/%7Emiallen/errcmpp.html
        # this error code is universal.)
        return True

    # HDF5 tracks file locking flags internally within a single process.
    # If the same file is opened multiple times, we can get a flag mismatch.
    # We can try opening without locking, maybe this matches the original flags.
    error_message = err.args[0]
    if isinstance(error_message, str):
        if "file locking flag values don't match" in error_message:
            return True
        if (
            "file locking 'ignore disabled locks' flag values don't match"
            in error_message
        ):
            return True
    return False
