import numpy as np

from energyintel.crosswell_alarm import alarm_state, episodes, label_exposure


def test_alarm_confirmation_and_hysteresis():
    score = np.array([.9, .9, .7, .4, .4, .9, .9])
    reset = np.array([True, False, False, False, False, True, False])
    active, trigger = alarm_state(score, reset, .8, 2, .6, 2)
    assert active.tolist() == [False, True, True, True, False, False, True]
    assert np.flatnonzero(trigger).tolist() == [1, 6]


def test_first_unknown_trigger_can_occupy_every_normal_window():
    active, trigger = alarm_state(np.ones(5), np.array([True, False, False, False, False]), .5, 1)
    normal = np.array([False, False, True, True, True])
    assert np.sum(trigger & normal) == 0
    assert np.sum(active & normal) == np.sum(normal)


def test_episode_merge_does_not_cross_a_gap():
    times = np.array([0, 30, 60, 120, 150])
    active = np.array([True, False, True, True, True])
    reset = np.array([True, False, False, True, False])
    durations, count = episodes(times, active, reset, 30, 60)
    assert durations.tolist() == [30, 30, 60]
    assert count == 2


def test_exposure_uses_raw_phases_and_clips_file_end():
    raw = np.arange(8)
    labels = np.array([-1, -1, 0, 1, 1, 1, 0, 0])
    assert label_exposure(np.array([1, 5]), raw, labels, 4).tolist() == [[1, 2, 1], [2, 1, 0]]
