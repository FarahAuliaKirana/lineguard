import pytest

from lineguard.geometry import (
    anchor_point,
    point_in_polygon,
    segments_intersect,
    side,
    signed_distance,
)

A, B = (0.0, 100.0), (200.0, 100.0)  # horizontal line pointing right


def test_side_of_line_image_coordinates():
    # y grows downwards, so "below" the rightward line is its right-hand (positive) side
    assert side(A, B, (50, 150)) == 1
    assert side(A, B, (50, 50)) == -1
    assert side(A, B, (50, 100)) == 0


def test_signed_distance_and_dead_band():
    assert signed_distance(A, B, (10, 130)) == pytest.approx(30)
    assert side(A, B, (10, 104), eps=5) == 0
    assert side(A, B, (10, 106), eps=5) == 1


def test_degenerate_line_rejected():
    with pytest.raises(ValueError):
        signed_distance((1, 1), (1, 1), (0, 0))


def test_crossing_inside_segment():
    assert segments_intersect((100, 50), (100, 150), A, B)


def test_crossing_on_extension_is_not_a_segment_crossing():
    # moves across the infinite line y=100 but at x=300, beyond endpoint B
    assert not segments_intersect((300, 50), (300, 150), A, B)


def test_touching_endpoint_counts():
    assert segments_intersect((200, 50), (200, 100), A, B)


def test_point_in_polygon_square_and_concave():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), square)
    assert not point_in_polygon((15, 5), square)
    # U shape: the notch between the arms is outside
    u = [(0, 0), (3, 0), (3, 7), (7, 7), (7, 0), (10, 0), (10, 10), (0, 10)]
    assert not point_in_polygon((5, 3), u)
    assert point_in_polygon((1, 3), u)
    assert point_in_polygon((5, 9), u)


def test_anchor_point_modes():
    box = (10, 20, 30, 80)
    assert anchor_point(box, "bottom_center") == (20, 80)
    assert anchor_point(box, "center") == (20, 50)
    with pytest.raises(ValueError):
        anchor_point(box, "top")
