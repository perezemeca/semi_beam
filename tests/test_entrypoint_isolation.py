"""F12: exercise launch selection/packaging without building or running old UI."""
from pathlib import Path
import runpy
import sys
import logging
import math
import pytest


def test_entrypoint_calls_current_app_and_rejects_substitution(monkeypatch):
    from semi_beam import entrypoint
    from semi_beam.ui import main_window as mw
    called=[]
    monkeypatch.setattr(mw,"main",lambda:called.append("current"))
    entrypoint.main()
    assert called==["current"]
    for symbol in ("FBDApp","SectionCheckPanel","export_memoria_docx"):
        with monkeypatch.context() as patch:
            def wrong():pass
            wrong.__module__="semi_beam.ui.main_window copy"
            patch.setattr(mw,symbol,wrong)
            with pytest.raises(RuntimeError,match="Implementación inesperada"):
                entrypoint.main()
    assert called==["current"]


@pytest.mark.parametrize("path",["semi_beam/__main__.py","src/semi_beam/__main__.py","scripts/run_app.py"])
def test_all_launchers_enter_the_guarded_route(monkeypatch,path):
    from semi_beam import entrypoint
    from semi_beam.services import logging_setup
    calls=[]
    monkeypatch.setattr(entrypoint,"main",lambda:calls.append(path))
    monkeypatch.setattr(logging_setup,"setup_logging",lambda:logging.getLogger("launch-test"))
    monkeypatch.setattr(sys,"excepthook",sys.excepthook)
    runpy.run_path(path,run_name="__main__")
    assert calls==[path]


def test_packaging_uses_guarded_launcher_and_keeps_public_apis():
    calls={}
    class Analysis:
        def __init__(self,scripts,**kwargs):
            calls.update(scripts=scripts,**kwargs)
            self.pure=self.zipped_data=self.scripts=self.binaries=self.zipfiles=self.datas=[]
    root=Path(__file__).resolve().parents[1]
    runpy.run_path(str(root/"calculeitor.spec"),init_globals={"SPECPATH":str(root),"Analysis":Analysis,
        "PYZ":lambda *a,**kw:None,"EXE":lambda *a,**kw:None})
    assert calls["scripts"]==[str(root/"scripts/run_app.py")]
    assert "semi_beam.ui.main_window copy" in calls["excludes"]
    assert "semi_beam.services.memoria_calculo_pdf" not in calls["excludes"]
    assert "semi_beam.sections.check" not in calls["excludes"]
    from semi_beam.sections.check import check_sections
    from semi_beam.services.memoria_calculo_pdf import export_memoria_pdf
    assert callable(check_sections) and callable(export_memoria_pdf)


def test_check_sections_retains_mm_input_cm_output_and_two_beam_scaling():
    from semi_beam.sections.check import check_sections
    from semi_beam.sections.i_section import ISection
    # Independent symmetric rectangle + parallel-axis reference, not props_mm.
    b,tf,h,tw=100.,10.,200.,5.
    inertia=tw*h**3/12+2*(b*tf**3/12+b*tf*(h/2+tf/2)**2)
    w_single=inertia/(h/2+tf)/1000
    section=ISection(b_f_mm=b,t_top_mm=tf,t_bot_mm=tf,h_web_mm=h,t_web_mm=tw)
    for n in (1,2):
        rows=check_sections(section=section,sections_input=[(1234.,100000.),(1234.,-100000.)],
                            sigma_adm_kgcm2=2000.,n_beams=n,ceil_decimals=6)
        for row in rows:
            assert row.x_cm==123.4
            assert row.Jx_cm4==math.ceil(n*inertia/1e4*1e6)/1e6
            assert row.Wd_cm3==math.ceil(n*w_single*1e6)/1e6
            assert row.Wn_cm3==50.
            assert row.n==math.ceil(n*w_single/50*1e6)/1e6
        assert [r.M_kgcm for r in rows]==[100000.,-100000.]


def test_pdf_contract_remains_independent_and_preserves_values(monkeypatch,tmp_path):
    from semi_beam.services import memoria_calculo_pdf as pdf
    from semi_beam.services import memoria_calculo_docx as docx
    observed=[]
    build=pdf.SimpleDocTemplate.build
    def capture(self,flowables,*args,**kwargs):
        for f in flowables:
            if hasattr(f,"getPlainText"):observed.append(f.getPlainText())
            if hasattr(f,"_cellvalues"):
                observed.extend(str(c) for row in f._cellvalues for c in row)
        return build(self,flowables,*args,**kwargs)
    monkeypatch.setattr(pdf.SimpleDocTemplate,"build",capture)
    assert pdf.MemoriaResultados is not docx.MemoriaResultados
    result=pdf.MemoriaResultados(.125,1234.,None,0.,0.,[("MAX",200.,25.)],[("MAX",300.,6789.)])
    path=tmp_path/"compatibility.pdf"
    pdf.export_memoria_pdf(str(path),pdf.MemoriaHeader("API independiente"),
        pdf.MemoriaCaso("Unidad",2000.,2500.,"Contrato",[("Rp1","x=800 mm")],[]),result)
    assert path.read_bytes().startswith(b"%PDF-")
    text="\n".join(observed)
    assert "1234" in text and "6789" in text
