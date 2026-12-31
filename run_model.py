"""Command line for the standalone cooling-plant model."""
import argparse
import json
from pathlib import Path
from dataclasses import replace
from model import Plant,evaluate

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,help="JSON Plant parameter overrides")
    parser.add_argument("--racks",type=int)
    parser.add_argument("--static-pressure-pa",type=float)
    parser.add_argument("--design-ambient",type=float)
    parser.add_argument("--ambient",type=float)
    parser.add_argument("--pitch",choices=["auto","A","B","C"],default="auto")
    parser.add_argument("--motor",choices=["auto","40","50"],default="auto")
    parser.add_argument("--transformer",choices=["auto","1000","1500","2000","2500"],default="auto")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    try:
        p=Plant(**(json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}))
        p=replace(p,**{k:v for k,v in {"racks":args.racks,"static_pressure_pa":args.static_pressure_pa,
                      "design_ambient_c":args.design_ambient}.items() if v is not None})
        r=evaluate(p,args.ambient,args.pitch,args.motor,args.transformer)
        payload=json.dumps(r,indent=2,allow_nan=False)+"\n"
        if args.output: args.output.write_text(payload,encoding="utf-8")
        else: print(payload,end="")
    except (ValueError,TypeError,OSError) as exc:
        parser.error(str(exc))

if __name__=="__main__": main()
