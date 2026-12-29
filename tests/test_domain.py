import pytest

from trance_generator.domain import (
    AbsolutePitch, Duration, Hit, Note, NotePattern, RelativePitch,
    RhythmPattern, Scale, ScaledRelativePitch,
)


def test_duration_uses_integer_sixteenths():
    assert Duration(4).units == 4
    with pytest.raises(TypeError):
        Duration(0.5)


def test_absolute_pitch_range():
    assert AbsolutePitch(60).value == 60
    with pytest.raises(ValueError):
        AbsolutePitch(128)


def test_rhythm_pattern_rejects_overlap():
    with pytest.raises(ValueError):
        RhythmPattern([
            Hit(Duration(4), Duration(0)),
            Hit(Duration(2), Duration(3)),
        ])


def test_note_pattern_allows_overlap():
    pattern = NotePattern([
        Note(Duration(8), Duration(0), AbsolutePitch(60)),
        Note(Duration(8), Duration(0), AbsolutePitch(64)),
    ])
    assert len(pattern.notes) == 2


def test_scale_degree_wraps_across_octaves_and_below_root():
    scale = Scale(
        root=AbsolutePitch(60),
        intervals_from_root=tuple(RelativePitch(x) for x in (0, 2, 3, 5, 7, 8, 10)),
    )
    assert scale.pitch_for_degree(ScaledRelativePitch(7)) == AbsolutePitch(72)
    assert scale.pitch_for_degree(ScaledRelativePitch(-1)) == AbsolutePitch(58)
