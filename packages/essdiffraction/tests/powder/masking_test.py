# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
from ess.powder import providers
from ess.powder.types import MaskIdCoordLocations, SampleRun

from ess.reduce.nexus import GenericNeXusWorkflow


def test_detector_pixel_mask_loc_override() -> None:
    workflow = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    for provider in providers:
        workflow.insert(provider)

    locs = workflow.compute(MaskIdCoordLocations)
    assert 'spectrum' in locs
    assert 'detector_id' in locs
