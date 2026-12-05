import logging
from typing import Literal

from auroraplot.data import Data

logger = logging.getLogger(__name__)


class VoltageData(Data):
    """Class to manipulate and display voltage data."""

    # def __init__(
    #     self,
    #     project: str | None = None,
    #     site: str | None = None,
    #     channels=None,
    #     start_time=None,
    #     end_time=None,
    #     sample_start_time: ndarray=np.array([]),
    #     sample_end_time: ndarray=np.array([]),
    #     integration_interval: ndarray=np.array([]),
    #     nominal_cadence=None,
    #     data: ndarray=np.array([]),
    #     units=None,
    #     sort: bool=True,
    # ) -> None:
    #     Data.__init__(
    #         self,
    #         project=project,
    #         site=site,
    #         channels=channels,
    #         start_time=start_time,
    #         end_time=end_time,
    #         sample_start_time=sample_start_time,
    #         sample_end_time=sample_end_time,
    #         integration_interval=integration_interval,
    #         nominal_cadence=nominal_cadence,
    #         data=data,
    #         units=units,
    #         sort=sort,
    #     )

    def data_description(self) -> Literal["Voltage"]:
        return "Voltage"
