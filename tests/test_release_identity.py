"""Release identity is distinct from the supported study-file schema."""
import pytest

from test_reliability_stage1_ui import ui


def test_about_identifies_application_release(ui, monkeypatch):
    from semi_beam.ui import main_window as mw
    _, window = ui
    seen = []
    monkeypatch.setattr(mw.QMessageBox, "about", lambda *args: seen.append(args))
    window.btn_about.click()
    assert len(seen) == 1
    assert "Versión 3.0.0" in seen[0][2]


def test_startup_sets_application_version_without_upgrading_old_studies(monkeypatch):
    from semi_beam.ui import main_window as mw
    from semi_beam.services.study_storage import required_study_version
    seen = {}

    class Application:
        def __init__(self, argv): pass
        def setApplicationName(self, value): seen["name"] = value
        def setApplicationVersion(self, value): seen["version"] = value
        def setWindowIcon(self, icon): pass
        def exec(self): return 0

    class Window:
        def show(self): seen["shown"] = True

    monkeypatch.setattr(mw, "QApplication", Application)
    monkeypatch.setattr(mw, "FBDApp", Window)
    monkeypatch.setattr(mw, "ensure_calculeitor_icon", lambda: "")
    with pytest.raises(SystemExit) as exit_info:
        mw.main()
    assert exit_info.value.code == 0
    assert seen == {"name": "Calculeitor", "version": "3.0.0", "shown": True}
    assert required_study_version({"tabs": {}}) == 1
    assert required_study_version({"tabs": {"semi": {"design_context": {"tare_source": "declarada"}}}}) == 3
