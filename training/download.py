"""Download the ETH/UCY pedestrian trajectories used to train the forecasters.

The five scenes (ETH, HOTEL from BIWI; UNIV, ZARA1, ZARA2 from UCY) are
fetched as the plain-text files distributed with Trajectron++
(github.com/StanfordASL/Trajectron-plus-plus, experiments/pedestrians/raw).
Each line is `frame  pedestrian_id  x_m  y_m`; consecutive annotated frames
are 0.4 s apart. The data are not redistributed by this repository; see the
original authors' terms (Pellegrini et al. 2009, Lerner et al. 2007).

Usage: python3 training/download.py [data_dir]   (default: data/eth_ucy)
"""

import pathlib
import sys
import urllib.request

BASE = (
    "https://raw.githubusercontent.com/StanfordASL/Trajectron-plus-plus/"
    "master/experiments/pedestrians/raw"
)
SCENES = {
    "eth": "eth/test/biwi_eth.txt",
    "hotel": "hotel/test/biwi_hotel.txt",
    "univ": "univ/test/students001.txt",
    "zara1": "zara1/test/crowds_zara01.txt",
    "zara2": "zara2/test/crowds_zara02.txt",
}


def main() -> None:
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "data/eth_ucy")
    out.mkdir(parents=True, exist_ok=True)
    for name, path in SCENES.items():
        target = out / f"{name}.txt"
        if target.exists():
            print(f"{target} exists")
            continue
        with urllib.request.urlopen(f"{BASE}/{path}", timeout=60) as r:
            target.write_bytes(r.read())
        print(f"{target}: {target.stat().st_size} bytes")


if __name__ == "__main__":
    main()
