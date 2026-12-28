"""Public entry point for the ground station."""

__all__ = ["GroundStationApp"]


def __getattr__(name):
    # Importing the station alone must work without loading Textual.
    if name == "GroundStationApp":
        from .app import GroundStationApp
        return GroundStationApp
    raise AttributeError(name)
