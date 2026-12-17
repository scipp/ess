from dataclasses import dataclass
from typing import Literal

import h5py
import scippnexus as snx

from ..nmx.types import NMXInstrument, NMXSourceMetadata


@dataclass(kw_only=True)
class MandiSourceMetadata(NMXSourceMetadata):
    name: Literal['SNS'] = "SNS"


@dataclass(kw_only=True)
class MandiInstrument(NMXInstrument):
    instrument_xml: str
    name: str = "MANDI"

    def __write_to_nexus_group__(self, group: h5py.Group):
        super().__write_to_nexus_group__(group)
        idf = snx.create_class(group, 'instrument_xml', 'NXnote')
        snx.create_field(idf, 'data', self.instrument_xml)
        snx.create_field(idf, 'description', 'XML contents of the instrument IDF')
        snx.create_field(idf, 'type', 'text/xml')
