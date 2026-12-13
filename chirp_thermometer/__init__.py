"""Species and temperature from one recording of a singing insect: the networks of release v1 and their front end.

predict(path) gives the reading of one local audio file (reading.py; python -m chirp_thermometer prints it).
network.py holds the network and its read, frontend.py the path from an audio file to groups of song windows.
Nothing here imports the training code; sources.json names the files each part repeats, with their sha256.
"""
from .reading import predict

__all__ = ["predict"]
