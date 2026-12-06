"""Turn containers and RTTM / JSON I/O."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict


@dataclass
class Turn:
    start: float
    end: float
    speaker: str
    text: str = ""

    @property
    def dur(self) -> float:
        return self.end - self.start


def read_rttm(path: str) -> list[Turn]:
    turns = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 8 and p[0] == "SPEAKER":
                turns.append(Turn(float(p[3]), float(p[3]) + float(p[4]), p[7]))
    return sorted(turns, key=lambda t: t.start)


def write_rttm(path: str, turns: list[Turn], file_id: str = "meeting") -> None:
    with open(path, "w") as f:
        for t in sorted(turns, key=lambda t: t.start):
            f.write(f"SPEAKER {file_id} 1 {t.start:.3f} {t.dur:.3f} <NA> <NA> {t.speaker} <NA> <NA>\n")


def read_turns_json(path: str) -> list[Turn]:
    with open(path, encoding="utf-8") as f:
        return sorted([Turn(float(d["start"]), float(d["end"]), str(d["speaker"]), d.get("text", "")) for d in json.load(f)],
                      key=lambda t: t.start)


def write_turns_json(path: str, turns: list[Turn]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump([asdict(t) for t in turns], f, ensure_ascii=False, indent=1)
