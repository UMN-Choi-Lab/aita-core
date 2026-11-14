"""Weekly pulse scheduling: once per student-week, never after a declined consent."""
import dataclasses

from aita_core import db


@dataclasses.dataclass
class _Cfg:
    data_dir: str


def test_survey_due_lifecycle(monkeypatch, tmp_path):
    cfg = _Cfg(data_dir=str(tmp_path))
    monkeypatch.setattr(db, "get_config", lambda: cfg)
    monkeypatch.setattr(db, "_initialized", False)

    assert db.get_survey_consent("a") is None
    assert db.survey_due("a", 10)                      # never asked -> consent screen
    db.set_survey_consent("a", 1)
    db.add_survey_response("a", 10, "done", helpful=4, learned=3, trust=5, hints=2,
                           substitute="Asked a classmate", comment="")
    assert not db.survey_due("a", 10)                  # answered this week
    assert db.survey_due("a", 11)                      # due again next week
    db.add_survey_response("a", 11, "skipped")
    assert not db.survey_due("a", 11)                  # "Not now" also counts

    db.set_survey_consent("b", 0)
    assert not db.survey_due("b", 10)                  # declined -> never shown


def test_survey_rows_carry_consent(monkeypatch, tmp_path):
    cfg = _Cfg(data_dir=str(tmp_path))
    monkeypatch.setattr(db, "get_config", lambda: cfg)
    monkeypatch.setattr(db, "_initialized", False)

    db.set_survey_consent("a", 1)
    db.add_survey_response("a", 10, "done", helpful=4, learned=3, trust=5, hints=2,
                           substitute="Asked a classmate")
    db.set_survey_consent("a", 0)                      # withdrawal must reach the export filter
    rows = db.get_survey_rows()
    assert [r["consent"] for r in rows] == [0]
    assert db.get_survey_consent_counts() == {0: 1}
