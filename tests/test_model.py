"""Regression, equations, conservation, numerical behavior and limit checks."""
import json
import math
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from model import (Plant,evaluate,heat_balance,fan_pressure,motor_parameters,motor_point,
                   transformer_parameters,transformer_point,solve_motor)
ROOT=Path(__file__).resolve().parents[1]

class PlantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=Plant();cls.r=evaluate(cls.p);cls.h=cls.r["thermal"]
        cls.f=cls.r["design"]["fan"];cls.e=cls.r["design"]["equipment"]

    def test_reference_case(self):
        self.assertTrue(self.r["design"]["feasible"])
        self.assertEqual(self.f["pitch"],"C");self.assertEqual(self.e["motor_hp"],50)
        self.assertEqual(self.e["transformer"]["rating_kVA"],2000)
        self.assertAlmostEqual(self.h["heat_rejection_W"]/1e6,286.5421934,places=5)
        self.assertAlmostEqual(self.e["field_W"]/1e6,6.101219,places=5)

    def test_it_split(self):
        self.assertAlmostEqual(self.h["it_W"],2006*140000)
        self.assertAlmostEqual(self.h["liquid_W"]+self.h["air_W"],self.h["it_W"])
        self.assertEqual(self.h["cdu_count"],176)

    def test_thermal_balance(self):
        h=self.h
        self.assertLess(abs(h["heat_residual_W"]),1e-5)
        self.assertAlmostEqual(h["heat_rejection_W"],h["it_W"]+h["rack_shaft_W"]+h["facility_shaft_W"]+h["air_handler_W"],places=5)

    def test_coolant_energy(self):
        p=self.p; h=self.h
        self.assertAlmostEqual(h["rack_flow_m3_s"]*p.rack_density*p.rack_cp*p.rack_delta_k,h["liquid_W"],places=5)
        self.assertAlmostEqual(h["facility_flow_m3_s"]*p.facility_density*p.facility_cp*p.facility_delta_k,h["heat_rejection_W"],places=5)

    def test_air_heat_and_pressure(self):
        p=self.p;h=self.h
        self.assertAlmostEqual(h["cell_flow_m3_s"]*h["air_density_kg_m3"]*p.air_cp*p.discharge_rise_k,h["heat_cell_W"],places=5)
        self.assertAlmostEqual(h["total_pressure_Pa"],p.static_pressure_pa+h["velocity_pressure_Pa"])

    def test_fan_intersections(self):
        for c in self.r["candidates"]:
            f=c["fan"]
            self.assertAlmostEqual(fan_pressure(self.p,f["pitch"],f["rpm"],f["flow_m3_s"]),f["pressure_Pa"],places=8)
            self.assertAlmostEqual(self.h["system_k"]*f["flow_m3_s"]**2,f["pressure_Pa"],places=8)

    def test_pitch_limits(self):
        for c in self.r["candidates"]:
            if c["fan"]["pitch"]!="C":
                self.assertIn("Fan tip speed exceeds limit",c["equipment"]["violations"])
        self.assertTrue(self.r["design"]["feasible"])

    def test_motor_power_balance(self):
        m=self.e["motor"]
        self.assertLess(abs(m["power_residual_W"]),1e-6)
        self.assertAlmostEqual(m["shaft_W"],self.f["motor_shaft_W"],places=6)
        self.assertAlmostEqual(m["rpm"],self.f["motor_rpm"],places=6)
        self.assertAlmostEqual(m["rpm"],20*m["frequency_Hz"]*(1-m["slip"]),places=6)
        self.assertTrue(0<m["power_factor"]<1 and 0<m["efficiency"]<1)

    def test_transformer_peak_efficiency(self):
        t=self.e["transformer"];p=transformer_parameters(t["rating_kVA"])
        x=t["peak_efficiency_load"]
        self.assertAlmostEqual(x*x*p["rated_copper_W"],p["core_W"])
        a=transformer_point(t["rating_kVA"],x)["efficiency"]
        for y in (.2,.8,1):
            self.assertGreater(a,transformer_point(t["rating_kVA"],y)["efficiency"])

    def test_electrical_budget(self):
        p=self.p;e=self.e
        self.assertAlmostEqual(e["field_W"],p.fan_count*e["motor"]["input_W"]/p.vfd_eff+p.transformer_blocks*e["transformer"]["loss_W"])
        self.assertAlmostEqual(self.r["design_total_cooling_W"],e["field_W"]+self.r["fixed_cooling_auxiliary_W"])

    def test_ambient_affinity_and_equipment_fixed(self):
        low=evaluate(self.p,ambient_c=5)["operating"];e=low["equipment"];f=low["fan"]
        self.assertTrue(low["feasible"])
        self.assertAlmostEqual(low["speed_fraction"],12/(44.2-5))
        self.assertAlmostEqual(f["motor_shaft_W"],self.f["motor_shaft_W"]*low["speed_fraction"]**3)
        self.assertEqual(e["motor_hp"],50); self.assertEqual(e["transformer"]["rating_kVA"],2000)
        self.assertLess(e["field_W"],self.e["field_W"])

    def test_design_ambient_identity(self):
        o=self.r["operating"]
        self.assertAlmostEqual(o["speed_fraction"],1)
        self.assertAlmostEqual(o["equipment"]["field_W"],self.e["field_W"],places=6)

    def test_overload_and_hot_ambient(self):
        r=evaluate(self.p,ambient_c=38,pitch="C",motor_hp="40",transformer_kva="1000")
        self.assertFalse(r["design"]["feasible"])
        self.assertIn("Motor shaft demand exceeds rating",r["design"]["equipment"]["violations"])
        self.assertIn("Transformer load exceeds rating",r["design"]["equipment"]["violations"])
        self.assertFalse(r["operating"]["feasible"])
        self.assertFalse(evaluate(self.p,ambient_c=44.2)["operating"]["feasible"])

    def test_no_silent_feasible_fallback(self):
        r=evaluate(replace(self.p,max_tip_fpm=1000))
        self.assertFalse(r["design"]["feasible"])
        self.assertTrue(all(not c["feasible"] for c in r["candidates"]))

    def test_config_changed_racks(self):
        r=evaluate(replace(self.p,racks=1800))
        self.assertLess(r["thermal"]["heat_rejection_W"],self.h["heat_rejection_W"])

    def test_invalid_configuration(self):
        for p in [replace(self.p,racks=0),replace(self.p,fan_count=173),replace(self.p,rack_pump_eff=0),
                  replace(self.p,facility_head_m=100000),replace(self.p,static_pressure_pa=float("nan"))]:
            with self.subTest(p=p),self.assertRaises(ValueError): heat_balance(p)
        with self.assertRaises(ValueError): evaluate(self.p,ambient_c=float("inf"))

    def test_cli_and_json(self):
        proc=subprocess.run([sys.executable,str(ROOT/"run_model.py"),"--config",str(ROOT/"config/reference.json")],
                            capture_output=True,text=True,check=True)
        data=json.loads(proc.stdout)
        self.assertEqual(data,self.r)

    def test_prior_rounded_benchmarks(self):
        b=json.loads((ROOT/"results/benchmark.json").read_text(encoding="utf-8"))
        self.assertEqual(len(b["comparisons"]),9)
        self.assertLess(b["max_relative_difference_pct"],.2)
        h,f,e=self.h,self.f,self.e; m=e["motor"];t=e["transformer"]
        actual=[h["heat_rejection_W"]/1e6,h["cell_flow_m3_s"],f["rpm"],f["motor_shaft_W"]/1000,
                m["frequency_Hz"],m["line_current_A"],100*m["efficiency"],100*t["voltage_regulation"],e["field_W"]/1e6]
        for c,now in zip(b["comparisons"],actual):
            self.assertAlmostEqual(c["model"],now,places=8)
            self.assertLess(abs(now-c["prior_rounded_calculation"])/abs(c["prior_rounded_calculation"])*100,.2)

if __name__=="__main__": unittest.main(verbosity=2)
