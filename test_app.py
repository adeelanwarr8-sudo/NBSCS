"""App tests with Streamlit's AppTest (plan step 15): the app runs without errors for each study area,
and the main controls respond. Run: python -m pytest test_app.py"""

from streamlit.testing.v1 import AppTest


def _run(area=None):
    at = AppTest.from_file("app.py", default_timeout=240)
    at.run()
    if area:
        at.sidebar.radio[0].set_value(area).run()
    return at


def test_kristianstad_loads():
    at = _run()
    assert not at.exception
    assert any("Hot-day air temperature" in str(m.value) for m in at.markdown)


def test_stockholm_loads():
    at = _run("Stockholm")
    assert not at.exception


def test_levers_change_results():
    at = _run()
    before = [str(m.value) for m in at.markdown if "kpi" in str(m.value)]
    at.sidebar.slider(key="wetland_ha").set_value(150).run()
    pending = [str(m.value) for m in at.markdown if "kpi" in str(m.value)]
    assert pending == before  # nothing changes until Run analysis is pressed
    at.sidebar.slider(key="wetland_ha").set_value(150)
    at.sidebar.button(key="run_analysis").click().run()
    after = [str(m.value) for m in at.markdown if "kpi" in str(m.value)]
    assert not at.exception and before != after
