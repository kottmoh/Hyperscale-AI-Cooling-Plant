"""Deterministic engineering plots and numerical evidence for the reference design."""
import csv
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from model import Plant,FANS,evaluate,fan_pressure,motor_point,transformer_point

ROOT=Path(__file__).resolve().parent
DOC=ROOT/"docs"; RES=ROOT/"results"
INK="#172b3a"; BLUE="#146d8e"; TEAL="#07857f"; ORANGE="#c9762c"; RED="#b7413e"; GREY="#738495"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","axes.labelcolor":INK,"text.color":INK,"axes.edgecolor":"#a8b6be",
                     "xtick.color":INK,"ytick.color":INK,"figure.facecolor":"white","axes.facecolor":"white",
                     "axes.grid":True,"grid.alpha":.22,"grid.linestyle":"--"})
def save(fig,name):
    fig.savefig(DOC/name,dpi=170,bbox_inches="tight",facecolor="white")
    plt.close(fig)
def title(fig,head,sub):
    fig.suptitle(head,x=.065,y=.99,ha="left",va="top",fontsize=19,fontweight="bold",color=INK)
    fig.text(.065,.99-31/(fig.get_figheight()*72),sub,ha="left",va="top",fontsize=10,color=GREY)
def architecture(r):
    h=r["thermal"]; e=r["design"]["equipment"]
    f,ax=plt.subplots(figsize=(12,6)); ax.set_xlim(0,12); ax.set_ylim(0,6); ax.axis("off")
    title(f,"Cooling plant architecture","Steady-state energy boundary and electrical conversion chain | reference scenario")
    def box(x,y,w,ht,name,desc,color):
        ax.add_patch(FancyBboxPatch((x,y),w,ht,boxstyle="round,pad=0.045,rounding_size=.09",fc="#f6fafb",ec=color,lw=1.8))
        ax.text(x+.13,y+ht-.20,name,fontsize=12,weight="bold",va="top",color=color)
        ax.text(x+.13,y+ht-.57,desc,fontsize=10,va="top",linespacing=1.35)
    def arr(x,y,a,b,label="",color=GREY,rad=0):
        ax.add_patch(FancyArrowPatch((x,y),(a,b),arrowstyle="-|>",mutation_scale=15,lw=1.8,color=color,connectionstyle=f"arc3,rad={rad}"))
        if label: ax.text((x+a)/2,(y+b)/2+.11,label,ha="center",va="bottom",fontsize=9,color=color,backgroundcolor="white")
    box(.15,3.23,2.05,1.35,"IT racks","2,006 x 140 kW\n280.84 MW",BLUE)
    box(3.05,4.0,2.35,1.35,"Liquid loop","238.71 MW IT heat\n176 CDU capacity units",TEAL)
    box(3.05,2.35,2.35,1.25,"Air-side loop","42.13 MW IT heat\n+ air handler power",TEAL)
    box(6.3,3.23,2.25,1.35,"Facility loop","6.022 m³/s coolant\n+ pump shaft heat",TEAL)
    box(9.4,3.23,2.4,1.35,"Dry-cooler field","172 induced-draft cells\n286.54 MW rejection",ORANGE)
    arr(2.2,4.22,3.05,4.67,color=TEAL); arr(2.2,3.65,3.05,2.97,color=TEAL)
    arr(5.4,4.67,6.3,4.22,color=TEAL); arr(5.4,2.97,6.3,3.65,color=TEAL)
    arr(8.55,3.91,9.4,3.91,color=TEAL)
    box(.15,.45,2.05,1.18,"13.8 kV grid","4 transformer blocks",BLUE)
    box(3.05,.45,2.35,1.18,"480 V distribution","4 x 2,000 kVA\n0.95 assumed grid PF",BLUE)
    box(6.3,.45,2.25,1.18,"Motor + VFD","172 x 50 hp\n6-pole induction motors",BLUE)
    box(9.4,.45,2.4,1.18,"Gearbox + fan","7:1 reduction\n171.26 rpm",ORANGE)
    arr(2.2,1.04,3.05,1.04,color=BLUE); arr(5.4,1.04,6.3,1.04,color=BLUE)
    arr(8.55,1.04,9.4,1.04,color=BLUE); arr(10.6,1.63,10.6,3.23,"airflow",ORANGE)
    ax.text(.15,.10,"Thermal boundary excludes fan-field electrical losses and pump-motor losses. Values are modeled, not measured.",fontsize=9,color=GREY)
    f.tight_layout(rect=(0,.02,1,.90)); save(f,"architecture.png")

def fan_plot(p,r):
    h=r["thermal"]; fig,ax=plt.subplots(1,2,figsize=(12,5.8),gridspec_kw={"width_ratios":[1.4,1]})
    title(fig,"Fan and system operating points","Illustrative pitch curves scaled to meet the same design airflow and pressure")
    q=np.linspace(0,h["cell_flow_m3_s"]*1.45,400)
    colors=[GREY,BLUE,TEAL]
    ax[0].plot(q,h["system_k"]*q*q,color=INK,lw=2.8,label="System resistance")
    speeds=[]; powers=[]; labels=[]
    for c,col in zip(r["candidates"],colors):
        f=c["fan"]; name=f["pitch"]
        pp=np.asarray([fan_pressure(p,name,f["rpm"],x) for x in q]); pp[pp<0]=np.nan
        ax[0].plot(q,pp,lw=2,color=col,label=f"Pitch {name} ({f['rpm']:.1f} rpm)")
        speeds.append(f["tip_fpm"]); powers.append(f["motor_shaft_W"]/1000); labels.append(name)
    ax[0].scatter([h["cell_flow_m3_s"]],[h["total_pressure_Pa"]],c=ORANGE,s=80,zorder=5)
    ax[0].annotate(f"{h['cell_flow_m3_s']:.2f} m³/s\n{h['total_pressure_Pa']:.2f} Pa",
                   (h["cell_flow_m3_s"],h["total_pressure_Pa"]),xytext=(12,-44),textcoords="offset points",fontsize=10,backgroundcolor="white",arrowprops={"arrowstyle":"-","color":ORANGE})
    ax[0].set(xlabel="Volumetric airflow per cell (m³/s)",ylabel="Total pressure (Pa)",ylim=(0,None)); ax[0].legend(loc="upper right",fontsize=9)
    bars=ax[1].bar(labels,speeds,color=[TEAL if c["feasible"] else ORANGE for c in r["candidates"]],width=.55)
    ax[1].axhline(p.max_tip_fpm,c=RED,ls="--",label="Tip-speed limit")
    for b,v,kw in zip(bars,speeds,powers):
        ax[1].text(b.get_x()+b.get_width()/2,max(v,p.max_tip_fpm)+260,f"{v:,.0f}\n{kw:.2f} kW",ha="center",fontsize=10)
    ax[1].set(xlabel="Blade pitch",ylabel="Tip speed (ft/min)",ylim=(0,max(speeds)*1.22));ax[1].legend(loc="lower right",fontsize=9)
    fig.tight_layout(rect=(0,0,1,.9));save(fig,"fan_selection.png")

def motor_plot(r):
    f=r["design"]["fan"]; e=r["design"]["equipment"]; m=e["motor"]; par=e["motor_parameters"]
    slip=np.geomspace(.0001,1,650)
    pts=[motor_point(60,float(s),par) for s in slip]
    rpm=np.asarray([x["rpm"] for x in pts]); torque=np.asarray([x["induced_torque_Nm"] for x in pts])
    fig,ax=plt.subplots(1,2,figsize=(12,5.8))
    title(fig,"Induction motor characteristics","50 hp representative six-pole equivalent circuit | 480 V, 60 Hz curves; VFD design point indicated separately")
    ax[0].plot(rpm,torque,c=BLUE,lw=2.4,label="Induced torque at 60 Hz")
    load_torque=f["motor_shaft_W"]/(2*math.pi*f["motor_rpm"]/60)*(rpm/f["motor_rpm"])**2
    ax[0].plot(rpm,load_torque,c=ORANGE,lw=2,label="Fan load torque, affinity model")
    peak=int(np.argmax(torque))
    ax[0].scatter([rpm[peak]],[torque[peak]],c=TEAL,s=55,zorder=5)
    ax[0].annotate(f"Breakdown ≈ {torque[peak]:.0f} N·m",(rpm[peak],torque[peak]),xytext=(-120,-27),textcoords="offset points")
    ax[0].set(xlabel="Rotor speed (rpm)",ylabel="Torque (N·m)");ax[0].legend(fontsize=9,loc="upper left")
    valid=[x for x in pts[:peak+1] if 0<x["shaft_W"]<=50*746*1.35]
    ax[1].plot([x["shaft_W"]/1000 for x in valid],[100*x["efficiency"] for x in valid],c=TEAL,lw=2.3,label="Efficiency, 60 Hz")
    ax[1].plot([x["shaft_W"]/1000 for x in valid],[100*x["power_factor"] for x in valid],c=BLUE,lw=2.3,label="Power factor × 100, 60 Hz")
    ax[1].scatter([m["shaft_W"]/1000],[m["efficiency"]*100],c=ORANGE,s=55,zorder=5,label=f"VFD point ({m['frequency_Hz']:.2f} Hz)")
    ax[1].set(xlabel="Shaft output (kW)",ylabel="Efficiency / power factor (%)",ylim=(0,105))
    ax[1].axvline(50*746/1000,c=RED,ls="--",label="50 hp rating");ax[1].legend(fontsize=8,loc="lower right")
    fig.tight_layout(rect=(0,0,1,.90));save(fig,"motor_characteristics.png")

def transformer_plot(p,r):
    t=r["design"]["equipment"]["transformer"]; rating=t["rating_kVA"]
    loads=np.linspace(.01,1.3,250); points=[transformer_point(rating,float(x),p.grid_pf) for x in loads]
    fig,ax=plt.subplots(1,2,figsize=(12,5.3))
    title(fig,"Transformer loading and performance",f"{rating:,} kVA modeled 13.8 kV Δ / 480 V Y transformer | {p.grid_pf:.2f} lagging PF")
    ax[0].plot(loads*100,[100*x["efficiency"] for x in points],c=TEAL,lw=2.5)
    ax[1].plot(loads*100,[100*x["voltage_regulation"] for x in points],c=BLUE,lw=2.5)
    for axis,key in zip(ax,["efficiency","voltage_regulation"]):
        axis.axvline(100,c=RED,ls="--",label="Nameplate loading")
        axis.scatter([100*t["load_fraction"]],[100*t[key]],s=60,c=ORANGE,zorder=5,label="Design point")
        axis.axvspan(100,130,color=RED,alpha=.07)
        axis.set(xlabel="Transformer load (% rated kVA)",ylabel="Efficiency (%)" if key=="efficiency" else "Voltage regulation (%)",xlim=(0,130))
    x=t["peak_efficiency_load"]; y=transformer_point(rating,x,p.grid_pf)["efficiency"]
    ax[0].scatter([100*x],[100*y],c=BLUE,s=55,zorder=5,label="Maximum efficiency")
    ax[0].set_ylim(88,100);ax[0].legend(fontsize=9,loc="lower right");ax[1].legend(fontsize=9)
    fig.tight_layout(rect=(0,0,1,.89));save(fig,"transformer_loading.png")

def sweep(p,r):
    rows=[]
    for ambient in np.linspace(-20,38,117):
        o=evaluate(p,float(ambient),r["design"]["fan"]["pitch"],r["design"]["equipment"]["motor_hp"],r["design"]["equipment"]["transformer"]["rating_kVA"])["operating"]
        e=o["equipment"]; m=e["motor"] if e else None; t=e["transformer"] if e else None
        rows.append(dict(ambient_c=float(ambient),feasible=o["feasible"],speed_fraction=o.get("speed_fraction"),
                         tip_fpm=o["fan"]["tip_fpm"] if o["fan"] else None,
                         motor_shaft_kW=o["fan"]["motor_shaft_W"]/1000 if o["fan"] else None,
                         vfd_Hz=m["frequency_Hz"] if m else None,
                         transformer_loading_pct=t["load_fraction"]*100 if t else None,
                         required_field_MW=e["field_W"]/1e6 if e and e["field_W"] is not None else None,
                         violations="; ".join(o["violations"])))
    with (RES/"ambient_sweep.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    fig,ax=plt.subplots(2,2,figsize=(12,8))
    title(fig,"Ambient-temperature operating envelope","Requested operating points with fixed selected equipment. Dashed red = modeled limit; shaded red = modeled violation.")
    temps=np.array([x["ambient_c"] for x in rows]); ok=np.array([x["feasible"] for x in rows])
    for a,key,y,lim in zip(ax.flat,["required_field_MW","tip_fpm","vfd_Hz","transformer_loading_pct"],
                           ["Fan-field input (MW)","Tip speed (ft/min)","VFD frequency (Hz)","Transformer load (%)"],
                           [None,p.max_tip_fpm,p.max_vfd_hz,100]):
        v=np.array([x[key] if x[key] is not None else np.nan for x in rows])
        a.plot(temps,v,c=GREY,lw=1.3,label="Requested, not guaranteed")
        a.plot(temps,np.where(ok,v,np.nan),c=TEAL,lw=2.6,label="Within modeled limits")
        a.fill_between(temps,0,1,where=~ok,transform=a.get_xaxis_transform(),color=RED,alpha=.11)
        a.axvline(p.design_ambient_c,c=ORANGE,ls=":",label="Design ambient")
        if lim is not None:a.axhline(lim,c=RED,ls="--")
        if key=="vfd_Hz":a.axhline(p.min_vfd_hz,c=RED,ls="--")
        a.set(xlabel="Outdoor ambient (°C)",ylabel=y,xlim=(-20,38))
    ax[0,0].legend(fontsize=8,loc="upper left")
    fig.tight_layout(rect=(0,0,1,.92));save(fig,"ambient_envelope.png")
    return rows

def heat_plot(r):
    h=r["thermal"]; e=r["design"]["equipment"]; fig,ax=plt.subplots(1,2,figsize=(12,5.5))
    title(fig,"Thermal and electrical budgets","Reference scenario: thermal boundary and modeled cooling auxiliary electrical input")
    data=[h["liquid_W"]/1e6,h["air_W"]/1e6,h["rack_shaft_W"]/1e6,h["facility_shaft_W"]/1e6,h["air_handler_W"]/1e6]
    names=["Liquid IT heat","Air-side IT heat","Rack pump shaft","Facility pump shaft","Air handlers"]
    ax[0].barh(names[::-1],data[::-1],color=[TEAL,TEAL,ORANGE,ORANGE,ORANGE][::-1])
    for j,v in enumerate(data[::-1]):ax[0].text(v+3,j,f"{v:.2f}",va="center")
    ax[0].set(xlabel="Heat entering coolant boundary (MW)",xlim=(0,275),title=f"Total rejected: {h['heat_rejection_W']/1e6:.2f} MW")
    data=[h["rack_electric_W"]/1e6,h["facility_electric_W"]/1e6,h["air_handler_W"]/1e6,e["field_W"]/1e6]
    names=["Rack pumps","Facility pumps","Air handlers","Fan field incl. transformers"]
    ax[1].barh(names[::-1],data[::-1],color=[BLUE,BLUE,TEAL,ORANGE][::-1])
    for j,v in enumerate(data[::-1]):ax[1].text(v+.12,j,f"{v:.2f}",va="center")
    ax[1].set(xlabel="Cooling electricity (MW)",xlim=(0,7.2),title=f"Total modeled cooling: {r['design_total_cooling_W']/1e6:.2f} MW")
    fig.tight_layout(rect=(0,0,1,.89));save(fig,"energy_budget.png")

def main():
    p=Plant();r=evaluate(p)
    (RES/"design_case.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (ROOT/"config"/"reference.json").write_text(json.dumps(r["config"],indent=2)+"\n",encoding="utf-8")
    architecture(r);heat_plot(r);fan_plot(p,r);motor_plot(r);transformer_plot(p,r);rows=sweep(p,r)
    h=r["thermal"];f=r["design"]["fan"];e=r["design"]["equipment"];m=e["motor"];t=e["transformer"]
    actual=[h["heat_rejection_W"]/1e6,h["cell_flow_m3_s"],f["rpm"],f["motor_shaft_W"]/1000,m["frequency_Hz"],
            m["line_current_A"],100*m["efficiency"],100*t["voltage_regulation"],e["field_W"]/1e6]
    ref=[286.54,127.22,171.26,32.22,60.6795,48.45,94.48,2.19,6.1]
    names=["Heat rejection (MW)","Cell airflow (m3/s)","Fan speed (rpm)","Motor shaft power (kW)","VFD frequency (Hz)",
           "Motor current (A)","Motor efficiency (%)","Transformer regulation (%)","Fan field input (MW)"]
    checks=[dict(metric=n,prior_rounded_calculation=a,model=b,relative_difference_pct=abs(b-a)/abs(a)*100)
            for n,a,b in zip(names,ref,actual)]
    assert max(x["relative_difference_pct"] for x in checks)<.2
    (RES/"benchmark.json").write_text(json.dumps({"comparison":"Regression against prior rounded hand calculations; not measured data",
        "max_relative_difference_pct":max(x["relative_difference_pct"] for x in checks),"comparisons":checks},indent=2)+"\n")
    summary={"design_feasible":r["design"]["feasible"],"sweep_points":len(rows),"feasible_sweep_points":sum(x["feasible"] for x in rows),
             "minimum_feasible_sample_c":min(x["ambient_c"] for x in rows if x["feasible"]),
             "maximum_feasible_sample_c":max(x["ambient_c"] for x in rows if x["feasible"]),
             "largest_benchmark_difference_pct":max(x["relative_difference_pct"] for x in checks)}
    (RES/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
