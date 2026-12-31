"""Interactive Jupyter dashboard backed by the same model as the CLI."""
import math
from dataclasses import replace
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display, Markdown, clear_output
from model import Plant,evaluate,fan_pressure,transformer_point,motor_point

def scenario(racks,pressure,pitch,motor,transformer,ambient):
    p=replace(Plant(),racks=int(racks),static_pressure_pa=float(pressure))
    return p,evaluate(p,float(ambient),pitch,motor,transformer)

def presentation(p,r):
    """Create summary text and current-scenario plot; does not use cached values."""
    h=r["thermal"]; d=r["design"]; f=d["fan"]; e=d["equipment"]; o=r["operating"]
    m=e["motor"];t=e["transformer"];oe=o.get("equipment")
    lines=["### Design and operating results",
           f"**Design status:** {'Within modeled limits' if d['feasible'] else 'INFEASIBLE'}",
           f"**Operating status at {o['ambient_c']:.1f} °C:** {'Within modeled limits' if o['feasible'] else 'INFEASIBLE'}",
           "| Metric | Design | Requested operating point |","|---|---:|---:|"]
    def row(label,a,b,fmt):
        lines.append(f"| {label} | {format(a,fmt) if a is not None else 'N/A'} | {format(b,fmt) if b is not None else 'N/A'} |")
    of=o.get("fan") or {}; om=(oe or {}).get("motor") or {}; ot=(oe or {}).get("transformer") or {}
    row("Heat rejection target (MW)",h["heat_rejection_W"]/1e6,h["heat_rejection_W"]/1e6,".2f")
    row("Fan speed (rpm)",f["rpm"],of.get("rpm"),".2f")
    row("Fan tip speed (ft/min)",f["tip_fpm"],of.get("tip_fpm"),".0f")
    row("Motor shaft power (kW)",f["motor_shaft_W"]/1000,of["motor_shaft_W"]/1000 if of else None,".2f")
    row("VFD frequency (Hz)",m["frequency_Hz"] if m else None,om.get("frequency_Hz"),".2f")
    row("Motor efficiency (%)",m["efficiency"]*100 if m else None,om["efficiency"]*100 if om else None,".2f")
    row("Transformer loading (%)",t["load_fraction"]*100 if t else None,ot["load_fraction"]*100 if ot else None,".2f")
    row("Fan-field input (MW)",e["field_W"]/1e6 if e["field_W"] is not None else None,
        oe["field_W"]/1e6 if oe and oe["field_W"] is not None else None,".3f")
    lines+=["",f"**Selected:** pitch {f['pitch']}, {e['motor_hp']} hp motors, "
            f"{t['rating_kVA']:,} kVA per transformer block." if t else "**Selected:** no transformer point."]
    for label,issues in [("Design",e["violations"]),("Operating",o["violations"])]:
        if issues: lines+=["",f"**{label} warnings:**"]+["- "+x for x in issues]
    lines+=["","Infeasible results are demand estimates only; the model does not guarantee delivery."]
    fig,axes=plt.subplots(1,3,figsize=(14,4.2))
    q=np.linspace(0,f["flow_m3_s"]*1.35,250)
    axes[0].plot(q,h["system_k"]*q*q,label="System",color="#172b3a",lw=2)
    axes[0].plot(q,np.maximum(0,[fan_pressure(p,f["pitch"],f["rpm"],x) for x in q]),label="Fan",color="#07857f",lw=2)
    axes[0].scatter([f["flow_m3_s"]],[f["pressure_Pa"]],color="#c9762c",s=50,zorder=5)
    axes[0].set(title="Fan / system",xlabel="Airflow (m³/s)",ylabel="Pressure (Pa)")
    axes[0].legend()
    if m:
        pp=[motor_point(60,float(x),e["motor_parameters"]) for x in np.linspace(.0001,1,300)]
        axes[1].plot([x["rpm"] for x in pp],[x["induced_torque_Nm"] for x in pp],color="#146d8e",lw=2)
        axes[1].set(title="Motor induced torque (60 Hz)",xlabel="Rotor speed (rpm)",ylabel="Torque (N·m)")
    else: axes[1].text(.5,.5,"No motor solution",ha="center",transform=axes[1].transAxes)
    if t:
        loads=np.linspace(.05,max(1.3,(ot.get("load_fraction",1))*1.05),220)
        axes[2].plot(loads*100,[100*transformer_point(t["rating_kVA"],float(x),p.grid_pf)["efficiency"] for x in loads],color="#07857f",lw=2)
        axes[2].scatter([t["load_fraction"]*100],[t["efficiency"]*100],c="#c9762c",label="Design")
        if ot: axes[2].scatter([ot["load_fraction"]*100],[ot["efficiency"]*100],c="#146d8e",label="Requested")
        axes[2].axvline(100,c="#b7413e",ls="--",label="Rating")
        axes[2].set(title="Transformer efficiency",xlabel="Loading (%)",ylabel="Efficiency (%)")
        axes[2].legend(fontsize=8)
    else: axes[2].text(.5,.5,"No transformer solution",ha="center",transform=axes[2].transAxes)
    for a in axes: a.grid(alpha=.2);a.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    return "\n".join(lines),fig

def build_dashboard():
    controls={
        "racks":widgets.IntSlider(value=2006,min=1600,max=2300,step=1,description="Racks",continuous_update=False),
        "pressure":widgets.FloatSlider(value=174.362237,min=120,max=200,step=.1,description="Static Pa",continuous_update=False),
        "pitch":widgets.Dropdown(options=["auto","A","B","C"],description="Pitch"),
        "motor":widgets.Dropdown(options=["auto","40","50"],description="Motor hp"),
        "transformer":widgets.Dropdown(options=["auto","1000","1500","2000","2500"],description="Trafo kVA"),
        "ambient":widgets.FloatSlider(value=32.2,min=-20,max=38,step=.1,description="Ambient °C",continuous_update=False),
    }
    output=widgets.Output()
    def refresh(_=None):
        with output:
            clear_output(wait=True)
            try:
                p,r=scenario(**{k:v.value for k,v in controls.items()})
                summary,fig=presentation(p,r)
                display(Markdown(summary));display(fig);plt.close(fig)
            except ValueError as exc:
                display(Markdown("**Input error:** "+str(exc)))
    for v in controls.values(): v.observe(refresh,names="value")
    ui=widgets.VBox([widgets.HBox([controls["racks"],controls["pressure"]]),
                     widgets.HBox([controls["pitch"],controls["motor"],controls["transformer"]]),
                     controls["ambient"],output])
    refresh()
    return ui

