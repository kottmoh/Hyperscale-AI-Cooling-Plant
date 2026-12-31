"""Steady-state thermal, fan, motor and transformer model; all internal powers in W."""
from dataclasses import dataclass, asdict, replace
import math
G = 9.81
HP_W = 746.0
# Representative model fixtures, not certified vendor data.
FANS = {"A": (280.,160.,.80), "B": (320.,170.,.78), "C": (360.,180.,.76)}
MOTORS = {40:(44.,16.74,751.,1240.), 50:(55.,20.93,926.,1550.)}
TRANSFORMERS = {1000:(14.5,1.80,794.,9.5), 1500:(19.5,2.45,828.,13.2),
                2000:(24.,3.00,828.,16.5), 2500:(29.,3.60,856.,19.8)}

@dataclass(frozen=True)
class Plant:
    racks: int = 2006
    rack_kw: float = 140.
    liquid_fraction: float = .85
    cdu_kw: float = 1360.
    rack_density: float = 1020.
    rack_cp: float = 3900.
    rack_delta_k: float = 13.
    rack_head_m: float = 30.
    rack_pump_eff: float = .78
    facility_density: float = 1030.
    facility_cp: float = 3850.
    facility_delta_k: float = 12.
    facility_head_m: float = 35.
    facility_pump_eff: float = .80
    pump_motor_eff: float = .95
    air_handler_fraction: float = .03
    fan_count: int = 172
    transformer_blocks: int = 4
    elevation_m: float = 211.
    design_ambient_c: float = 32.2
    discharge_rise_k: float = 12.
    air_cp: float = 1006.
    air_r: float = 287.05
    fan_diameter_ft: float = 20.
    hub_ratio: float = .2
    static_pressure_pa: float = 174.362237
    reference_rpm: float = 170.
    gearbox_ratio: float = 7.
    gearbox_eff: float = .97
    vfd_eff: float = .97
    grid_pf: float = .95
    min_speed_fraction: float = .2
    max_tip_fpm: float = 11000.
    min_vfd_hz: float = 12.
    max_vfd_hz: float = 66.

    def validate(self):
        d=asdict(self)
        if not all(isinstance(x,(int,float)) and math.isfinite(x) for x in d.values()):
            raise ValueError("All configuration values must be finite numbers")
        for n in ("racks","fan_count","transformer_blocks"):
            if type(d[n]) is not int or d[n]<=0: raise ValueError(f"{n} must be a positive integer")
        if self.fan_count % self.transformer_blocks: raise ValueError("Fan count must divide evenly among transformer blocks")
        for n in ("liquid_fraction","hub_ratio","min_speed_fraction"):
            if not 0<d[n]<1: raise ValueError(f"{n} must lie strictly between 0 and 1")
        for n in ("rack_pump_eff","facility_pump_eff","pump_motor_eff","gearbox_eff","vfd_eff","grid_pf"):
            if not 0<d[n]<=1: raise ValueError(f"{n} must be in (0,1]")
        for n in ("rack_kw","cdu_kw","rack_density","rack_cp","rack_delta_k","facility_density",
                  "facility_cp","facility_delta_k","discharge_rise_k","air_cp","air_r","fan_diameter_ft",
                  "reference_rpm","gearbox_ratio","max_tip_fpm","min_vfd_hz","max_vfd_hz"):
            if d[n]<=0: raise ValueError(f"{n} must be positive")
        for n in ("rack_head_m","facility_head_m","static_pressure_pa","air_handler_fraction"):
            if d[n]<0: raise ValueError(f"{n} must be nonnegative")
        if not -50<=self.design_ambient_c<=60 or not -500<=self.elevation_m<=5000:
            raise ValueError("Design ambient/elevation outside model range")
        if self.min_vfd_hz>=self.max_vfd_hz: raise ValueError("VFD limits reversed")

def heat_balance(p):
    p.validate()
    it=p.racks*p.rack_kw*1000
    liquid=it*p.liquid_fraction; air=it-liquid
    rack_flow=liquid/(p.rack_density*p.rack_cp*p.rack_delta_k)
    rack_hyd=p.rack_density*G*p.rack_head_m*rack_flow
    rack_shaft=rack_hyd/p.rack_pump_eff
    ah=air*p.air_handler_fraction
    feedback=G*p.facility_head_m/(p.facility_cp*p.facility_delta_k*p.facility_pump_eff)
    if feedback>=1: raise ValueError("Facility-loop pump heat feedback has no finite positive solution")
    rejected=(it+rack_shaft+ah)/(1-feedback)
    facility_flow=rejected/(p.facility_density*p.facility_cp*p.facility_delta_k)
    facility_hyd=p.facility_density*G*p.facility_head_m*facility_flow
    facility_shaft=facility_hyd/p.facility_pump_eff
    pressure=101325*(1-2.25577e-5*p.elevation_m)**5.2559
    discharge=p.design_ambient_c+p.discharge_rise_k
    rho=pressure/(p.air_r*(discharge+273.15))
    cell=rejected/p.fan_count
    massflow=cell/(p.air_cp*p.discharge_rise_k)
    flow=massflow/rho
    area=math.pi*(p.fan_diameter_ft*.3048)**2*(1-p.hub_ratio**2)/4
    vp=.5*rho*(flow/area)**2
    total_pressure=p.static_pressure_pa+vp
    return dict(it_W=it,liquid_W=liquid,air_W=air,cdu_count=math.ceil(liquid/(p.cdu_kw*1000)),
                rack_flow_m3_s=rack_flow,rack_flow_L_min_per_rack=rack_flow/p.racks*60000,
                rack_hyd_W=rack_hyd,rack_shaft_W=rack_shaft,rack_electric_W=rack_shaft/p.pump_motor_eff,
                air_handler_W=ah,facility_flow_m3_s=facility_flow,facility_hyd_W=facility_hyd,
                facility_shaft_W=facility_shaft,facility_electric_W=facility_shaft/p.pump_motor_eff,
                heat_rejection_W=rejected,heat_cell_W=cell,heat_residual_W=rejected-it-rack_shaft-ah-facility_shaft,
                atmospheric_pressure_Pa=pressure,air_density_kg_m3=rho,discharge_c=discharge,
                cell_massflow_kg_s=massflow,cell_flow_m3_s=flow,fan_annular_area_m2=area,
                velocity_pressure_Pa=vp,total_pressure_Pa=total_pressure,system_k=total_pressure/flow**2)

def fan_design(p,h,pitch):
    shutoff,qmax,eta=FANS[pitch]
    q=h["cell_flow_m3_s"]; tp=h["total_pressure_Pa"]; k=h["system_k"]
    n=p.reference_rpm*q*math.sqrt(k/shutoff+1/qmax**2)
    q_bep=.65*qmax*n/p.reference_rpm
    fan_eff=eta*(1-(q/q_bep-1)**2)
    if not 0<fan_eff<=1: raise ValueError("Fan operating point outside illustrative efficiency curve")
    air_power=q*tp; shaft=air_power/fan_eff
    return dict(pitch=pitch,flow_m3_s=q,pressure_Pa=tp,rpm=n,tip_fpm=math.pi*p.fan_diameter_ft*n,
                efficiency=fan_eff,air_power_W=air_power,fan_shaft_W=shaft,
                motor_shaft_W=shaft/p.gearbox_eff,motor_rpm=n*p.gearbox_ratio)

def fan_pressure(p,pitch,rpm,q):
    shutoff,qmax,_=FANS[pitch]
    return shutoff*((rpm/p.reference_rpm)**2-(q/qmax)**2)

def motor_parameters(hp):
    idc,inl,pnl,plr=MOTORS[hp]
    r1=10.56/(2*idc)
    znl=480/math.sqrt(3)/inl; rnl=pnl/(3*inl**2)
    xnl=math.sqrt(znl**2-rnl**2)
    zlr=84.1/math.sqrt(3)/idc; rlr=plr/(3*idc**2)
    xlr=math.sqrt(zlr**2-rlr**2)
    return dict(R1_ohm=r1,R2_ohm=rlr-r1,X1_ohm=xlr/2,X2_ohm=xlr/2,
                Xm_ohm=xnl-xlr/2,rotational_W=pnl-3*inl**2*r1)

def motor_point(freq,slip,par):
    if not (freq>0 and 0<slip<=1): raise ValueError("Positive frequency and slip in (0,1] required")
    v=min(480*freq/60,480)/math.sqrt(3)
    r1=par["R1_ohm"]; r2=par["R2_ohm"]
    z1=complex(r1,par["X1_ohm"]*freq/60)
    z2=complex(r2/slip,par["X2_ohm"]*freq/60)
    zm=1j*par["Xm_ohm"]*freq/60
    zp=z2*zm/(z2+zm)
    i1=v/(z1+zp); i2=i1*zp/z2
    pin=3*v*i1.real; gap=3*abs(i2)**2*r2/slip
    stator=3*abs(i1)**2*r1; rotor=slip*gap; rot=par["rotational_W"]
    out=gap-rotor-rot
    ns=120*freq/6; rpm=ns*(1-slip); ws=2*math.pi*ns/60
    return dict(frequency_Hz=freq,slip=slip,synchronous_rpm=ns,rpm=rpm,line_current_A=abs(i1),
                power_factor=i1.real/abs(i1),input_W=pin,air_gap_W=gap,shaft_W=out,
                stator_copper_W=stator,rotor_copper_W=rotor,rotational_W=rot,
                efficiency=out/pin,induced_torque_Nm=gap/ws,
                power_residual_W=pin-stator-rotor-rot-out)

def solve_motor(rpm,shaft,par):
    """Find first rising-power root at specified mechanical speed; fixed V/f up to base."""
    if rpm<=0 or shaft<0: raise ValueError("Positive speed, nonnegative shaft demand required")
    def calc(s): return motor_point(rpm/(20*(1-s)),s,par)
    lo=1e-8
    for i in range(1,2001):
        hi=i*.5/2000
        if calc(hi)["shaft_W"]>=shaft:
            for _ in range(55):
                mid=(lo+hi)/2
                if calc(mid)["shaft_W"]<shaft: lo=mid
                else: hi=mid
            return calc((lo+hi)/2)
        lo=hi
    return None

def transformer_parameters(rating):
    ioc,poc,vsc,psc=TRANSFORMERS[rating]
    v=480/math.sqrt(3); rc=v*v/(poc*1000/3)
    xm=v/math.sqrt(ioc**2-(v/rc)**2)
    # 13.8 kV delta / 480 V wye. SC fixture reports HV line voltage and total losses.
    ihv_line=rating*1000/(math.sqrt(3)*13800); ihv_phase=ihv_line/math.sqrt(3)
    req=psc*1000/(3*ihv_phase**2); zeq=vsc/ihv_phase
    a=13800/v
    return dict(Rc_ohm=rc,Xm_ohm=xm,Req_ohm=req/a**2,Xeq_ohm=math.sqrt(zeq**2-req**2)/a**2,
                core_W=poc*1000,rated_copper_W=psc*1000)

def transformer_point(rating,load,pf=.95):
    if load<0 or not 0<pf<=1: raise ValueError("Invalid load or power factor")
    par=transformer_parameters(rating)
    v=480/math.sqrt(3); i=load*rating*1000/(math.sqrt(3)*480)
    ic=i*complex(pf,-math.sqrt(1-pf**2))
    vr=(abs(v+ic*complex(par["Req_ohm"],par["Xeq_ohm"]))-v)/v
    out=load*rating*1000*pf
    loss=par["core_W"]+load**2*par["rated_copper_W"]
    return dict(rating_kVA=rating,load_fraction=load,line_current_A=i,voltage_regulation=vr,
                efficiency=out/(out+loss),loss_W=loss,output_W=out,
                peak_efficiency_load=math.sqrt(par["core_W"]/par["rated_copper_W"]))

def equipment(p,fan,motor_hp="auto",transformer_kva="auto"):
    hp=(next((n for n in MOTORS if n*HP_W>=fan["motor_shaft_W"]),max(MOTORS))
        if motor_hp=="auto" else int(motor_hp))
    if hp not in MOTORS: raise ValueError("Unknown motor rating")
    par=motor_parameters(hp)
    m=solve_motor(fan["motor_rpm"],fan["motor_shaft_W"],par)
    violations=[]
    if fan["tip_fpm"]>p.max_tip_fpm: violations.append("Fan tip speed exceeds limit")
    if fan["motor_shaft_W"]>hp*HP_W: violations.append("Motor shaft demand exceeds rating")
    if m is None:
        violations.append("No modeled motor operating point")
        return dict(motor_hp=hp,motor_parameters=par,motor=None,transformer=None,field_W=None,violations=violations)
    if not p.min_vfd_hz<=m["frequency_Hz"]<=p.max_vfd_hz: violations.append("VFD frequency outside allowed band")
    grid_per_fan=m["input_W"]/p.vfd_eff
    block_kva=(p.fan_count/p.transformer_blocks)*grid_per_fan/(p.grid_pf*1000)
    kva=(next((n for n in TRANSFORMERS if n>=block_kva),max(TRANSFORMERS))
         if transformer_kva=="auto" else int(transformer_kva))
    if kva not in TRANSFORMERS: raise ValueError("Unknown transformer rating")
    t=transformer_point(kva,block_kva/kva,p.grid_pf)
    if t["load_fraction"]>1: violations.append("Transformer load exceeds rating")
    field=p.fan_count*grid_per_fan+p.transformer_blocks*t["loss_W"]
    return dict(motor_hp=hp,motor_parameters=par,motor=m,transformer=t,block_kVA=block_kva,
                field_W=field,violations=violations)

def evaluate(p=Plant(),ambient_c=None,pitch="auto",motor_hp="auto",transformer_kva="auto"):
    h=heat_balance(p)
    if ambient_c is None: ambient_c=p.design_ambient_c
    if not math.isfinite(ambient_c) or not -50<=ambient_c<=60: raise ValueError("Operating ambient outside model range")
    if pitch not in ("auto",*FANS): raise ValueError("Unknown fan pitch")
    candidates=[]
    for name in FANS:
        f=fan_design(p,h,name); e=equipment(p,f,motor_hp,transformer_kva)
        candidates.append(dict(fan=f,equipment=e,feasible=not e["violations"]))
    if pitch=="auto":
        eligible=[c for c in candidates if c["feasible"]]
        selected=min(eligible or candidates,key=lambda c:c["equipment"]["field_W"] or float("inf"))
    else: selected=next(c for c in candidates if c["fan"]["pitch"]==pitch)
    f=selected["fan"]; e=selected["equipment"]
    if ambient_c>=h["discharge_c"]:
        op=dict(ambient_c=ambient_c,feasible=False,fan=None,equipment=None,violations=["No positive exhaust-air temperature approach"])
    elif e["transformer"] is None:
        op=dict(ambient_c=ambient_c,feasible=False,fan=None,equipment=None,violations=["No design equipment solution"])
    else:
        r=max(p.min_speed_fraction,p.discharge_rise_k/(h["discharge_c"]-ambient_c))
        fo=dict(f,rpm=f["rpm"]*r,tip_fpm=f["tip_fpm"]*r,flow_m3_s=f["flow_m3_s"]*r,
                pressure_Pa=f["pressure_Pa"]*r*r,air_power_W=f["air_power_W"]*r**3,
                fan_shaft_W=f["fan_shaft_W"]*r**3,motor_shaft_W=f["motor_shaft_W"]*r**3,
                motor_rpm=f["motor_rpm"]*r)
        eo=equipment(p,fo,e["motor_hp"],e["transformer"]["rating_kVA"])
        op=dict(ambient_c=ambient_c,speed_fraction=r,fan=fo,equipment=eo,
                feasible=not eo["violations"],violations=eo["violations"])
    auxiliary=h["rack_electric_W"]+h["facility_electric_W"]+h["air_handler_W"]
    return dict(config=asdict(p),thermal=h,candidates=candidates,design=selected,operating=op,
                fixed_cooling_auxiliary_W=auxiliary,
                design_total_cooling_W=None if e["field_W"] is None else auxiliary+e["field_W"])
