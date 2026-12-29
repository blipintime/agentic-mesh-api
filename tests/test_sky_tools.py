from agentic_mesh_api.tools.sky_tools import SKY_COLORS, get_sky_conditions


def test_get_sky_conditions_default_location():
    result = get_sky_conditions()
    assert result["location"] == "local"
    assert result["color"] in SKY_COLORS


def test_get_sky_conditions_custom_location():
    result = get_sky_conditions("San Francisco")
    assert result["location"] == "San Francisco"
    assert result["color"] in SKY_COLORS


def test_get_sky_conditions_returns_valid_colors(monkeypatch):
    for expected in ("black", "dark gray", "blue"):
        monkeypatch.setattr("agentic_mesh_api.tools.sky_tools.random.choice", lambda choices, e=expected: e)
        assert get_sky_conditions("Seattle") == {"location": "Seattle", "color": expected}
