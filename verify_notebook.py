"""Verify notebook code cells in an in-process IPython shell and exercise widget callbacks.

This does not emulate a browser or certify live Jupyter frontend rendering.
"""
from pathlib import Path
import contextlib
import io
import nbformat
from IPython.terminal.interactiveshell import TerminalInteractiveShell
from dashboard import build_dashboard, scenario, presentation
import matplotlib.pyplot as plt

def main():
    nb=nbformat.read("Cooling_Plant_Dashboard.ipynb",as_version=4)
    nbformat.validate(nb)
    shell=TerminalInteractiveShell.instance(simple_prompt=True)
    for i,cell in enumerate(nb.cells):
        if cell.cell_type=="code":
            capture=io.StringIO()
            with contextlib.redirect_stdout(capture),contextlib.redirect_stderr(capture):
                result=shell.run_cell(cell.source)
            if not result.success:
                raise RuntimeError(f"Notebook cell {i} failed: {capture.getvalue()}")
            print(f"Notebook code cell {i}: PASS")
            if i==3:
                print(capture.getvalue().strip())
    # Widget state changes call the registered observers, and the actual
    # dashboard presentation is recomputed for an off-design condition.
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        ui=build_dashboard()
        ui.children[2].value=5.0
        ui.children[1].children[1].value="40"
    p,r=scenario(2006,174.362237,"C","40","1000",38)
    text,fig=presentation(p,r)
    assert not r["design"]["feasible"] and not r["operating"]["feasible"]
    assert "INFEASIBLE" in text and "Motor shaft demand exceeds rating" in text
    plt.close(fig)
    print("Widget construction, value-change callbacks, and off-design warning presentation: PASS")
    print("Notebook verified in-process; separate browser/Jupyter rendering not exercised.")

if __name__=="__main__": main()

