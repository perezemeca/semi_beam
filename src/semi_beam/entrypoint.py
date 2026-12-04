"""Single application entry; alternative APIs remain explicitly importable.

No filename discovery or fallback to historical windows/exporters is allowed.
The same contract is checked by module launchers and the packaged launcher.
"""


def main():
    from semi_beam.ui import main_window

    expected = (
        (main_window.FBDApp, "semi_beam.ui.main_window"),
        (main_window.SectionCheckPanel, "semi_beam.ui.section_check_panel"),
        (main_window.export_memoria_docx, "semi_beam.services.memoria_calculo_docx"),
    )
    for implementation, module in expected:
        if implementation.__module__ != module:
            raise RuntimeError(f"Implementación inesperada para {implementation.__name__}: "
                               f"{implementation.__module__}; se requiere {module}.")
    return main_window.main()
