##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'main.py'
#   Entry point: Flet GUI for the RL antenna-alignment demo.
#   Run with:  python main.py            (desktop window)
#              python main.py --web      (in your web browser)
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import argparse

import flet as ft
from ui.app import run


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Reconfigurable Antenna RL Simulator")
    p.add_argument("--web", action="store_true",
                   help="open in a web browser instead of a desktop window")
    p.add_argument("--port", type=int, default=0,
                   help="port for --web (default: pick a free one)")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    if args.web:
        ft.run(run, view=ft.AppView.WEB_BROWSER, port=args.port)
    else:
        ft.run(run)
