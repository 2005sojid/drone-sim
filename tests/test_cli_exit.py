"""Exit codes that scripts/check.py relies on."""

from __future__ import annotations

import pytest

from drone_sim import cli
from drone_sim.missions import precision_landing
from drone_sim.missions.precision_landing import LandingReport, Phase


def _report(phase: Phase, landed: bool) -> LandingReport:
    return LandingReport(
        profile="esp32_mini",
        phase=phase,
        landed=landed,
        error_m=0.05 if landed else None,
        flight_time_s=10.0,
        retries=0,
        losses=0,
        detections=0,
        frames=0,
        dropped_busy=0,
        lost_link=0,
        max_latency_s=0.0,
        mean_compute_load=0.0,
        energy_mah=1.0,
    )


@pytest.mark.parametrize(
    ("phases", "code"),
    [
        ([(Phase.CRASHED, False)], 3),
        ([(Phase.CRASHED, False), (Phase.CRASHED, False)], 3),
        ([(Phase.CRASHED, False), (Phase.LANDED, True)], 0),
        ([(Phase.LANDED, True)], 0),
    ],
)
def test_land_fails_when_no_run_landed(monkeypatch, capsys, phases, code):
    """The smoke landing in check.py passed even when the drone crashed."""
    queue = list(phases)
    monkeypatch.setattr(precision_landing, "run_landing", lambda *a, **k: _report(*queue.pop(0)))
    args = cli.build_parser().parse_args(
        ["land", "esp32_mini", "--headless", "--runs", str(len(phases))]
    )
    assert args.func(args) == code
    assert ("no run landed" in capsys.readouterr().out) == (code == 3)


@pytest.mark.parametrize(("picked", "code"), [([False, False], 3), ([False, True], 0)])
def test_pick_fails_when_no_run_picked(monkeypatch, capsys, picked, code):
    from drone_sim.missions import pickup

    queue = list(picked)

    class R:
        def __init__(self, ok):
            self.picked, self.log = ok, []

        def summary(self):
            return "PICKED" if self.picked else "align"

    monkeypatch.setattr(pickup, "fly_pickup", lambda *a, **k: R(queue.pop(0)))
    args = cli.build_parser().parse_args(["pick", "--runs", "2"])
    assert args.func(args) == code
    assert ("no run picked" in capsys.readouterr().out) == (code == 3)


def test_pick_on_a_drone_without_an_arm_is_an_error(capsys):
    assert cli.main(["pick", "--profile", "quad450_jetson"]) == 2
    assert "has no arm" in capsys.readouterr().err
