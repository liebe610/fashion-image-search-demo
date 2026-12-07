"""服飾挑選邏輯的單元測試（不需要模型或 GPU）。  python -m pytest tests"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from searchdemo.detector import select_garments  # noqa: E402

W, H = 1000, 1000
PERSON = ("person", 0.9, [300, 50, 700, 980])


def labels(items):
    return [it["label"] for it in items]


def test_no_person_means_full_image_search():
    assert select_garments([("jacket", 0.8, [100, 100, 400, 400])], W, H) == []


def test_tiny_person_is_ignored():
    assert select_garments([("person", 0.9, [0, 0, 100, 100]), ("jacket", 0.8, [10, 10, 90, 60])], W, H) == []


def test_garments_on_person_sorted_top_to_bottom():
    dets = [PERSON, ("shoes", 0.6, [380, 900, 620, 975]), ("pants", 0.7, [350, 480, 650, 900]),
            ("jacket", 0.8, [320, 120, 680, 500])]
    assert labels(select_garments(dets, W, H)) == ["外套", "褲子", "鞋子"]


def test_background_rack_is_filtered_out():
    dets = [PERSON, ("jacket", 0.8, [320, 120, 680, 500]), ("coat", 0.85, [750, 100, 990, 600])]
    assert labels(select_garments(dets, W, H)) == ["外套"]


def test_left_and_right_shoes_are_merged():
    dets = [PERSON, ("shoes", 0.6, [380, 900, 480, 975]), ("shoes", 0.55, [520, 905, 620, 975])]
    items = select_garments(dets, W, H)
    assert labels(items) == ["鞋子"]
    box = items[0]["box"]
    assert box[0] < 380 and box[2] > 620  # 合併後涵蓋兩腳（含邊距）


def test_near_identical_boxes_keep_only_one():
    dets = [PERSON, ("jacket", 0.8, [320, 120, 680, 500]), ("sweater", 0.7, [322, 125, 678, 498])]
    assert labels(select_garments(dets, W, H)) == ["外套"]


def test_person_without_garments_returns_whole_body():
    assert labels(select_garments([PERSON], W, H)) == ["全身"]
