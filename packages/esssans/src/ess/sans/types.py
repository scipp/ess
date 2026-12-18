# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023 Scipp contributors (https://github.com/scipp)
"""
This modules defines the domain types uses in esssans.

The domain types are used to define parameters and to request results from a Sciline
pipeline."""

from collections.abc import Sequence
from typing import Generic, NewType, TypeVar

import sciline
import scipp as sc

from ess.reduce import masking as masking_t
from ess.reduce.nexus import types as reduce_t
from ess.reduce.uncertainty import UncertaintyBroadcastMode as _UncertaintyBroadcastMode
from ess.reduce.unwrap import types as unwrap_t

EmptyDetector = reduce_t.EmptyDetector
EmptyMonitor = reduce_t.EmptyMonitor
RawDetector = reduce_t.RawDetector
DetectorPositionOffset = reduce_t.DetectorPositionOffset
Filename = reduce_t.Filename
GravityVector = reduce_t.GravityVector
RawMonitor = reduce_t.RawMonitor
MonitorPositionOffset = reduce_t.MonitorPositionOffset
NeutronSourcePosition = reduce_t.NeutronSourcePosition
NeXusMonitorName = reduce_t.NeXusName
NeXusComponent = reduce_t.NeXusComponent
NeXusTransformation = reduce_t.NeXusTransformation
Position = reduce_t.Position
SampleRun = reduce_t.SampleRun

DetectorLtotal = unwrap_t.DetectorLtotal
LookupTableRelativeErrorThreshold = unwrap_t.LookupTableRelativeErrorThreshold
LookupTableFilename = unwrap_t.LookupTableFilename
LookupTable = unwrap_t.LookupTable
WavelengthMonitor = unwrap_t.WavelengthMonitor
WavelengthDetector = unwrap_t.WavelengthDetector

DetectorBankSizes = reduce_t.DetectorBankSizes
NeXusDetectorName = reduce_t.NeXusDetectorName

BackgroundRun = NewType("BackgroundRun", int)
EmptyBeamRun = NewType("EmptyBeamRun", int)

Incident = NewType('Incident', int)
Transmission = NewType('Transmission', int)


ScatteringRunType = TypeVar(
    'ScatteringRunType',
    BackgroundRun,
    SampleRun,
)


class TransmissionRun(Generic[ScatteringRunType]):
    """
    Mapping between ScatteringRunType and transmission run.

    In the case where no transmission run is provided, the transmission run should be
    the same as the measurement (sample or background) run.
    """


MonitorType = TypeVar('MonitorType', Incident, Transmission)
RunType = reduce_t.RunType


UncertaintyBroadcastMode = _UncertaintyBroadcastMode

# 1.3  Numerator and denominator of IofQ
Numerator = NewType('Numerator', sc.DataArray)
"""Numerator of IntensityQ"""
Denominator = NewType('Denominator', sc.DataArray)
"""Denominator of IntensityQ"""
ResolutionZerothMoment = NewType('ResolutionZerothMoment', sc.DataArray)
"""Sum of ``N``, used for the Q resolution of IntensityQ.

``N`` is the denominator of IntensityQ for a single pixel and wavelength, excluding
pixels and wavelengths that do not contribute to the numerator. Like numerator and
denominator, the sum can be merged across runs by addition.
See :py:class:`QResolution`."""
ResolutionFirstMoment = NewType('ResolutionFirstMoment', sc.DataArray)
"""Sum of ``N*Q``, used for the Q resolution of IntensityQ.

``N`` is the denominator of IntensityQ for a single pixel and wavelength. Like numerator
and denominator, the sum can be merged across runs by addition.
See :py:class:`QResolution`."""
ResolutionSecondMoment = NewType('ResolutionSecondMoment', sc.DataArray)
"""Sum of ``N*(sigma**2 + Q**2)``, used for the Q resolution of IntensityQ.

``N`` is the denominator of IntensityQ and ``sigma`` the Q resolution for a single pixel
and wavelength. Like numerator and denominator, the sum can be merged across runs by
addition. See :py:class:`QResolution`."""
IofQPart = TypeVar(
    'IofQPart',
    Numerator,
    Denominator,
    ResolutionZerothMoment,
    ResolutionFirstMoment,
    ResolutionSecondMoment,
)
"""TypeVar used for specifying Numerator, Denominator, or the resolution moments of
IntensityQ"""
ResolutionMoment = TypeVar(
    'ResolutionMoment',
    ResolutionZerothMoment,
    ResolutionFirstMoment,
    ResolutionSecondMoment,
)
"""TypeVar used for specifying the moments used for the Q resolution of IntensityQ"""

# 1.4  Entry paths in NeXus files
PixelShapePath = NewType('PixelShapePath', str)
"""
Name of the entry where the pixel shape is stored in the NeXus file
"""

TransformationPath = NewType('TransformationPath', str)
"""
Name of the entry where the transformation computed from the
transformation chain is stored, for the detectors and the monitors
"""

# 2  Workflow parameters

ReturnEvents = NewType('ReturnEvents', bool)
"""Whether to return events in the output I(Q)"""

WavelengthBins = NewType('WavelengthBins', sc.Variable)
"""Wavelength binning"""

WavelengthBands = NewType('WavelengthBands', sc.Variable | None)
"""Wavelength bands. Typically a single band, set to first and last value of
WavelengthBins.

The wavelength bands can however be used to compute the scattering cross section inside
multiple wavelength bands. In this case, the wavelength bands must be either one- or
two-dimensional.

In the case of a one-dimensional array, the values represent a set of non-overlapping
bins in the wavelength dimension.

In the case of a two-dimensional array, the values represent a set of (possibly
overlapping or non-contiguous) wavelength bands, with the first dimension being the
band index and the second dimension being the wavelength. For each band, there must be
two wavelength values defining the start and end wavelength of the band.
"""

ProcessedWavelengthBands = NewType('ProcessedWavelengthBands', sc.Variable)
"""Processed wavelength bands, as a two-dimensional variable, with the first dimension
being the band index and the second dimension being the wavelength. For each band, there
must be two wavelength values defining the start and end wavelength of the band.

Band edges coincide exactly with values of :py:obj:`WavelengthBins`. Reducing over a
band relies on this, so that event data, dense data with a bin-edge wavelength coord and
dense data with a midpoint wavelength coord all select the same wavelength range.
Construct this via :py:func:`ess.sans.normalization.process_wavelength_bands`, which
establishes the alignment; hand-built bands silently bias I(Q) per band."""


QBins = NewType('QBins', sc.Variable)
"""Q binning used when computing IofQ"""

QxBins = NewType('QxBins', sc.Variable)
"""Qx binning used when computing IofQxy"""

QyBins = NewType('QyBins', sc.Variable)
"""Qy binning used when computing IofQxy"""

NonBackgroundWavelengthRange = NewType(
    'NonBackgroundWavelengthRange', sc.Variable | None
)
"""Range of wavelengths that are not considered background in the monitor"""

DirectBeamFilename = NewType('DirectBeamFilename', str)
"""Filename of direct beam correction"""

BeamCenter = NewType('BeamCenter', sc.Variable)
"""Position of the beam center relative to the sample.

The beam passes through the sample, but its direction, set by the collimation, in
general deviates from the nominal beam axis defined by source and sample. Together with
the sample position, the beam center defines that direction: it is a point on the actual
beam, given as an offset from the sample.

Its component along the nominal beam is therefore the distance from the sample at which
the transverse offset was determined, typically the distance of the detector bank used
for the beam-center determination. Recording that distance is essential, since the same
angular deviation of the beam corresponds to a proportionally smaller transverse offset
on banks closer to the sample.

Only the direction of this vector enters the correction, its magnitude cancels. A value
determined on one detector bank therefore applies to all banks, and, as long as the beam
direction is set by the collimation alone, also to a detector that has been moved to a
different distance from the sample. Changing the slits changes the beam direction, so
re-determine the beam center whenever the slits change.

Set to a zero vector to apply no beam-center correction. May be set directly or computed
using a beam-center finder, see :py:mod:`ess.sans.beam_center_finder`.
"""

WavelengthMask = NewType('WavelengthMask', sc.DataArray | None)
"""Optional wavelength mask"""

CorrectForGravity = NewType('CorrectForGravity', bool)
"""Whether to correct for gravity when computing wavelength and Q."""

DimsToKeep = NewType('DimsToKeep', Sequence[str])
"""Dimensions that should not be reduced and thus still be present in the final
I(Q) result (this is typically the layer dimension)."""

SourceApertureRadius = NewType('SourceApertureRadius', sc.Variable)
"""Radius R1 of the source aperture, used for the Q resolution."""

SampleApertureRadius = NewType('SampleApertureRadius', sc.Variable)
"""Radius R2 of the sample aperture, used for the Q resolution."""

CollimationLength = NewType('CollimationLength', sc.Variable)
"""Distance L1 between source aperture and sample aperture, used for the Q
resolution."""

OutFilename = NewType('OutFilename', str)
"""Filename of the output"""


PixelMaskFilenames = masking_t.PixelMaskFilenames
PixelMasks = masking_t.PixelMasks

ComputedMasks = NewType('ComputedMasks', masking_t.DetectorMasks)
"""Masks that are computed, as opposed to instrument-specific pixel masks
(which are already applied by the standard workflow)."""


# 3  Workflow (intermediate) results


DirectBeam = NewType('DirectBeam', sc.DataArray | None)
"""Direct beam"""


class TransmissionFraction(sciline.Scope[RunType, sc.DataArray], sc.DataArray):
    """Transmission fraction"""


CleanDirectBeam = NewType('CleanDirectBeam', sc.DataArray)
"""Direct beam after resampling to required wavelength bins, else and array of ones."""


class DetectorPixelShape(sciline.Scope[RunType, sc.DataGroup], sc.DataGroup):
    """Geometry of the detector from description in nexus file."""


class SolidAngle(sciline.Scope[RunType, sc.DataArray], sc.DataArray):
    """Solid angle of detector pixels seen from sample position"""


PixelMask = NewType('PixelMask', sc.Variable)


class MonitorTerm(sciline.Scope[RunType, sc.DataArray], sc.DataArray):
    """Monitor-dependent factor of the Normalization term (numerator) for IofQ."""


class CorrectedDetector(sciline.Scope[RunType, IofQPart, sc.DataArray], sc.DataArray):
    """
    Data with masks and corrections applied, used for numerator or denominator of IofQ.
    """


class DetectorTerm(sciline.Scope[RunType, IofQPart, sc.DataArray], sc.DataArray):
    """
    Prerequisite for IofQ numerator or denominator.

    This can either be the sample or background counts, converted to wavelength,
    or the respective normalization terms computed from the respective solid angle,
    direct beam, and monitors.
    """


class NormalizedQ(sciline.Scope[RunType, IofQPart, sc.DataArray], sc.DataArray):
    """Result of applying wavelength scaling/masking to :py:class:`BinnedQ`"""


class NormalizedQxQy(sciline.Scope[RunType, IofQPart, sc.DataArray], sc.DataArray):
    """Result of applying wavelength scaling/masking to :py:class:`BinnedQxQy`"""


class QDetector(sciline.Scope[RunType, IofQPart, sc.DataArray], sc.DataArray):
    """Result of converting :py:class:`DetectorTermMasked` to Q"""


class QxyDetector(sciline.Scope[RunType, IofQPart, sc.DataArray], sc.DataArray):
    """Result of converting :py:class:`DetectorTermMasked` to Qx and Qy"""


class BinnedQ(sciline.Scope[RunType, IofQPart, sc.DataArray], sc.DataArray):
    """Result of histogramming/binning :py:class:`QDetector` over all pixels into Q
    bins"""


class BinnedQxQy(sciline.Scope[RunType, IofQPart, sc.DataArray], sc.DataArray):
    """Result of histogramming/binning :py:class:`QxyDetector` over all pixels into Qx
    and Qy bins"""


class ReducedQ(sciline.Scope[RunType, IofQPart, sc.DataArray], sc.DataArray):
    """Result of reducing :py:class:`BinnedQ` over the wavelength dimensions"""


class ReducedQxQy(sciline.Scope[RunType, IofQPart, sc.DataArray], sc.DataArray):
    """Result of reducing :py:class:`BinnedQxQy` over the wavelength dimensions"""


class IntensityQ(sciline.Scope[RunType, sc.DataArray], sc.DataArray):
    """I(Q)"""


class SourceWavelengthSpread(sciline.Scope[RunType, sc.Variable], sc.Variable):
    """Standard deviation of the wavelength of neutrons detected with a given wavelength
    at a given pixel, due to the pulse length of the source and chopper openings.

    NaN where events get no wavelength; these pixels and wavelengths are excluded from
    the Q resolution. Scalar, or broadcastable to the detector pixel dims and the
    ``wavelength`` dim of the midpoints of :py:class:`WavelengthBins`."""


class PixelScatteringAngleVariance(sciline.Scope[RunType, sc.Variable], sc.Variable):
    """Variance of the scattering angle ``2 theta`` within each detector pixel, seen
    from the sample, in rad**2 (dimensionless).

    Used for the Q resolution. Scalar, or broadcastable to the detector pixel dims."""


class DetectorQVariance(sciline.Scope[RunType, sc.Variable], sc.Variable):
    """Variance of the Q resolution of each detector pixel and wavelength."""


class QResolution(sciline.Scope[RunType, sc.DataArray], sc.DataArray):
    """Standard deviation of the resolution function of each bin of I(Q).

    The resolution function of a bin is the mixture of the Gaussian resolution
    functions of all pixels and wavelengths that contribute to the bin, weighted by
    their contribution to the denominator of I(Q). The standard deviation is computed
    about the mean Q of this mixture, which is stored as the ``Q_mean`` coordinate.
    Corresponds to ``Qdev`` in NXcanSAS."""


class IntensityQxQy(sciline.Scope[RunType, sc.DataArray], sc.DataArray):
    """I(Qx, Qy)"""


BackgroundSubtractedIofQ = NewType('BackgroundSubtractedIofQ', sc.DataArray)
"""I(Q) with background (given by I(Q) of the background run) subtracted"""

BackgroundSubtractedIofQxy = NewType('BackgroundSubtractedIofQxy', sc.DataArray)
"""I(Qx, Qy) with background (given by I(Qx, Qy) of the background run) subtracted"""


class CorrectedMonitor(sciline.Scope[RunType, MonitorType, sc.DataArray], sc.DataArray):
    """Monitor data cleaned of background counts"""


# 4  Metadata

Beamline = reduce_t.Beamline
Measurement = reduce_t.Measurement
