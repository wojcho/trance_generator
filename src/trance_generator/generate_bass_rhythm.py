from .domain import Duration, Hit, RhythmPattern

def generate_bass_rhythm() -> RhythmPattern:
    """Generate bass rhythm using a provisional algorithm which always returns rhythm for triplets in 1 bar"""
    hits: list[Hit] = []
    for i in range(4):
        for j in range(3):
            hits.append(
                Hit(
                    duration=Duration(units=1),
                    since_start=Duration(units=(1 + j) + (4 * i)),
                )
            )
    return RhythmPattern(hits=hits)
