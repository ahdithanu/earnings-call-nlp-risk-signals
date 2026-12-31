"""The embedded-data blob lands inside a <script> tag and carries
third-party transcript text: no raw '<' may survive (kills </script>
breakout and the <!--<script> double-escape parser quirk)."""

import json


def embed(payload) -> str:
    # mirrors scripts/export_web_data.py's escaping exactly
    blob = json.dumps(payload, separators=(",", ":"))
    return blob.replace("<", "\\u003c")


def test_no_raw_angle_bracket_survives():
    evil = "</script><script>alert(1)</script> <!--<script> <img src=x onerror=alert(2)>"
    blob = embed({"quote": evil})
    assert "<" not in blob
    # and the escape round-trips to the identical string
    assert json.loads(blob)["quote"] == evil


def test_export_uses_the_same_escape():
    import inspect

    import scripts.export_web_data as ex

    src = inspect.getsource(ex)
    assert '.replace("<", "\\\\u003c")' in src
