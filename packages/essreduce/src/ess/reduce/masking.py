# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Pixel masks stored in files.

Reading is independent of runs and detector banks, so a workflow reads its mask files
once. Converting the file content to masks for a detector is a separate step.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import NewType

import h5py
import numpy as np
import scipp as sc
import scippnexus as snx

from . import __version__

PixelMaskFilenames = NewType('PixelMaskFilenames', Sequence[str | Path])
"""Files with pixel masks to apply. Use an empty sequence to apply none."""
DetectorMasks = dict[str, sc.Variable]
"""Masks for detector pixels"""
MaskIdCoordLocations = NewType(
    'MaskIdCoordLocations',
    Collection[str] | None,
)
"""Location in the `.coords` to pull the detector IDs from. Pass None to
use the default ("detector_number")."""


@dataclass(frozen=True, kw_only=True)
class PixelMasks:
    """Pixel masks of the whole instrument."""

    by_bank: dict[str, dict[str, sc.Variable]] = field(default_factory=dict)
    """Boolean masks by bank name, then mask name."""
    by_detector_id: dict[str, sc.Variable] = field(default_factory=dict)
    """Masked detector IDs by mask name (ISIS XML, scipp HDF5). Apply to any bank."""

    @property
    def empty(self) -> bool:
        """Return True if no masks are defined."""
        return not self.by_bank and not self.by_detector_id


_HDF5_SUFFIXES = ('.h5', '.hdf', '.hdf5', '.nxs')


def read_pixel_masks(filenames: PixelMaskFilenames) -> PixelMasks:
    """Read pixel masks from files.

    The following formats are supported, selected by file suffix and content:

    - ``.xml``: Masked detector IDs in the ISIS format,
      see :py:func:`read_xml_masked_detector_ids`.
    - ``.h5``, ``.hdf``, ``.hdf5``, ``.nxs``: Either of

      - A NeXus file with named masks by detector bank,
        see :py:func:`write_pixel_masks`:

        .. code-block:: text

            /entry                         (NXentry)
                instrument                 (NXinstrument)
                    name                   "LOKI"
                    loki_detector_0        (NXdetector)
                        masks              (NXcollection)
                            broken_tubes   integer array
                            beamstop       integer array

        Detector names are the names of the NeXus detector groups, and mask names are
        the names of the datasets. The data of each detector gets the masks in its
        ``masks`` collection. A pixel is masked if its value is not zero. The dimensions
        of a dataset are given by HDF5 dimension labels. They are named after the
        logical dimensions of the detector, and may be a subset of them, in any order.
        Other entries of the file, such as the instrument name or a validity date, are
        ignored.
      - A file written by :py:func:`scipp.io.save_hdf5` with a variable of masked
        detector IDs. The mask is named after the file, without the directory, since
        directories differ between hosts. The same applies to ``.xml`` files.

    Parameters
    ----------
    filenames:
        Paths to the mask files.

    Raises
    ------
    ValueError
        If a file has an unsupported suffix or content, or two files define the same
        mask for a detector, or same-named masks in different detectors have different
        dimension labels. One mask would replace the other otherwise.
    """
    masks = {"by_bank": {}, "by_detector_id": {}}
    for filename in map(Path, filenames):
        masks_from_file = _read_mask_file(filename)
        for kind in masks.keys():
            for name, read_masks in getattr(masks_from_file, kind).items():
                if name not in masks[kind]:
                    masks[kind][name] = read_masks
                else:
                    if kind == "by_detector_id":
                        raise ValueError(
                            "Several mask files give detector id masks "
                            f"with name {name}"
                        )
                    else:
                        duplicates = set(masks[kind][name]) & set(read_masks)
                        if duplicates:
                            raise ValueError(
                                "Several mask files give detector masks "
                                f"{sorted(duplicates)} for '{name}'."
                            )
                        masks[kind][name].update(read_masks)

    return PixelMasks(**masks)


def to_detector_masks(
    pixel_masks: PixelMasks,
    detector: sc.DataArray,
    bank: str | None = None,
    known_banks: Collection[str] | None = None,
    id_coord: str | None = None,
) -> DetectorMasks:
    """Create boolean masks for the pixels of a detector bank.

    The masks use the logical dimensions of the bank, which are the dimensions of
    ``detector``:

    - Masks given per bank are selected by ``bank``. They keep their dimensions, which
      may be a subset of those of ``detector``, and are transposed to the order of
      ``detector``. Detector IDs are not used.
    - Masks given as a list of detector IDs, such as ISIS XML files, apply to any bank,
      since IDs identify a pixel. They are converted to a mask with the dimensions of
      the ID coordinate of ``detector`` by looking up each pixel's ID in the list.

    Parameters
    ----------
    pixel_masks:
        Pixel masks of the instrument.
    detector:
        Data of the detector bank, with its logical dimensions.
    bank:
        Name of the detector bank. Without it, masks given per bank raise an error.
    known_banks:
        Names of all banks of the instrument. If given, a file with masks for any other
        bank raises an error. A misspelled name would otherwise mask nothing.
    id_coord:
        Name of the coordinate of ``detector`` that holds the detector IDs. Only masks
        given as a list of detector IDs use it. If not specified, use
        "detector_number".
    """
    if known_banks is not None and (
        unknown := pixel_masks.by_bank.keys() - set(known_banks)
    ):
        raise ValueError(f"Masks have unknown banks: {list(unknown)}.")
    if pixel_masks.by_bank and bank is None:
        raise ValueError("Masks are given per bank, but no bank is known.")
    if id_coord is None:
        id_coord = 'detector_number'
    id_masks = {
        name: _mask_from_ids(ids, detector.coords[id_coord], name)
        for name, ids in pixel_masks.by_detector_id.items()
    }
    bank_masks = {
        name: _align_bank_mask(m, detector.sizes, name)
        for name, m in pixel_masks.by_bank.get(bank, {}).items()
    }
    # raise if id_masks and bank_masks share a name
    if overlap := set(id_masks) & set(bank_masks):
        raise ValueError(
            "Masks with the same name were found in both ID and bank masks: "
            f"{list(overlap)}."
        )
    return {**id_masks, **bank_masks}


def write_pixel_masks(
    filename: str | Path,
    masks: Mapping[str, Mapping[str, sc.Variable]],
    *,
    instrument: str,
) -> None:
    """Write named boolean masks by detector to a NeXus file.

    See :py:func:`read_pixel_masks` for the layout of the file. Masks are stored as
    unsigned 8-bit integers, since HDF5 has no boolean type.

    As in raw data files, the file records the instrument name in
    ``/entry/instrument/name``, and the time, software and software version that wrote
    it in the root attributes ``file_time``, ``creator`` and ``creator_version``.
    Workflows do not read them.

    Parameters
    ----------
    filename:
        Path of the file to write.
    masks:
        Boolean masks by detector name and mask name. Each outer key names an
        ``NXdetector`` group; each inner key names a dataset in its ``masks``
        collection. Dimensions are named after the logical dimensions of the detector,
        and may be a subset of them, in any order.
    instrument:
        Name of the instrument, as in ``/entry/instrument/name`` of its raw data
        files, for example ``'LOKI'``.
    """
    with h5py.File(filename, 'w') as h5file:
        h5file.attrs['file_time'] = datetime.now(UTC).isoformat(timespec='seconds')
        h5file.attrs['creator'] = 'essreduce'
        h5file.attrs['creator_version'] = __version__
        entry = snx.File(h5file).create_class('entry', snx.NXentry)
        nx_instrument = entry.create_class('instrument', snx.NXinstrument)
        nx_instrument.create_field('name', instrument)
        for detector_name, detector_masks in masks.items():
            detector = nx_instrument.create_class(detector_name, snx.NXdetector)
            collection = detector.create_class('masks', snx.NXcollection)
            for name, mask in detector_masks.items():
                dataset = collection.create_field(name, mask.values.astype('uint8'))
                for axis, dim in zip(dataset.dims, mask.dims, strict=True):
                    axis.label = dim


def read_xml_masked_detector_ids(filename: str | Path) -> sc.Variable:
    """Read a pixel mask from an ISIS XML file.

    The format is as follows, where the detids are inclusive ranges of detector IDs:

    .. code-block:: xml

        <?xml version="1.0"?>
        <detector-masking>
            <group>
                <detids>1400203-1400218,1401199,1402190-1402223</detids>
            </group>
        </detector-masking>

    Parameters
    ----------
    filename:
        Path to the XML file.
    """
    import xml.etree.ElementTree as ET  # nosec

    tree = ET.parse(filename)  # noqa: S314
    root = tree.getroot()

    masked_detids = []
    for group in root.findall('group'):
        for detids in group.findall('detids'):
            for detid in detids.text.split(','):
                detid = detid.strip()
                if '-' in detid:
                    start, stop = detid.split('-')
                    masked_detids += list(range(int(start), int(stop) + 1))
                else:
                    masked_detids.append(int(detid))

    return sc.array(
        dims=['detector_id'], values=masked_detids, unit=None, dtype='int32'
    )


def _read_mask_file(filename: Path) -> PixelMasks:
    if filename.suffix == '.xml':
        return PixelMasks(
            by_detector_id={filename.name: read_xml_masked_detector_ids(filename)}
        )
    if filename.suffix in _HDF5_SUFFIXES:
        return _read_hdf5(filename)
    raise ValueError(f"Unsupported suffix of mask file '{filename}'.")


def _read_hdf5(filename: Path) -> PixelMasks:
    with snx.File(filename) as file:
        # Reading only one of several entries would leave pixels unmasked.
        if len(file[snx.NXentry]) > 1:
            raise ValueError(f"Mask file '{filename}' has several NXentry groups.")
        if 'entry' in file:
            return PixelMasks(by_bank=_read_nexus_masks(file['entry'], filename))
    ids = sc.io.load_hdf5(filename)
    if isinstance(ids, sc.Variable) and ids.dtype in ('int32', 'int64'):
        return PixelMasks(by_detector_id={filename.name: ids})
    raise ValueError(
        f"Mask file '{filename}' holds neither a NeXus entry nor integer detector IDs."
    )


def _read_nexus_masks(entry: snx.Group, filename: Path) -> dict[str, sc.DataGroup]:
    masks = {}
    for detector_name, detector in entry['instrument'][snx.NXdetector].items():
        if 'masks' not in detector:
            continue
        detector_masks = {}
        for name, item in detector['masks'].items():
            detector_masks[name] = _read_bank_mask(item, filename)
        if detector_masks:
            masks[detector_name] = sc.DataGroup(detector_masks)
    if not masks:
        raise ValueError(f"Mask file '{filename}' has no detector with masks.")
    return masks


def _read_bank_mask(field: snx.Field | snx.Group, filename: Path) -> sc.Variable:
    if not isinstance(field, snx.Field):
        raise ValueError(f"Mask file '{filename}' has a group '{field.name}' in masks.")
    dataset = field.dataset
    values = dataset[()]
    # h5py reads its boolean enumeration as bool.
    if not (values.dtype == bool or np.issubdtype(values.dtype, np.integer)):
        raise ValueError(f"Mask '{dataset.name}' in '{filename}' is not integer.")
    # scippnexus does not read HDF5 dimension labels of fields in an NXcollection.
    dims = [axis.label for axis in dataset.dims]
    if not all(dims):
        raise ValueError(
            f"Mask '{dataset.name}' in '{filename}' lacks HDF5 dimension labels."
        )
    return sc.array(dims=dims, values=values != 0)


def _mask_from_ids(masked_ids: sc.Variable, ids: sc.Variable, name: str) -> sc.Variable:
    if masked_ids.dtype not in ('int32', 'int64'):
        raise sc.DTypeError(
            f"Mask '{name}' must hold integer detector IDs, not {masked_ids.dtype}."
        )
    return sc.array(dims=ids.dims, values=np.isin(ids.values, masked_ids.values))


def _align_bank_mask(
    mask: sc.Variable, sizes: Mapping[str, int], name: str
) -> sc.Variable:
    if mask.dtype != 'bool':
        raise sc.DTypeError(f"Mask '{name}' must be boolean, not {mask.dtype}.")
    # Masks with a dimension that the data lacks would be ignored without an error.
    if not mask.sizes.items() <= sizes.items():
        raise sc.DimensionError(
            f"Mask '{name}' has sizes {mask.sizes}, which are not part of the sizes "
            f"of the detector, {sizes}."
        )
    # A mask file may use any order. DetectorMasks then has one layout for all of them.
    return mask.transpose([dim for dim in sizes if dim in mask.dims])
