"""Build network and generate native SUMO scenarios, no third-party Python packages."""
from pathlib import Path
import argparse, random, subprocess, sys, math, shutil
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parent
TYPES={
'motorcycle':dict(vClass='motorcycle',guiShape='motorcycle',length='2',width='0.75',maxSpeed='11.11',accel='2.6',decel='4.5',minGap='0.7',sigma='0.5',speedFactor='normc(1,0.1,0.7,1.2)',color='0.22,0.48,0.75'),
'car':dict(vClass='passenger',guiShape='passenger',length='4.5',width='1.8',maxSpeed='13.89',accel='2.1',decel='4.5',minGap='2',sigma='0.5',speedFactor='normc(1,0.1,0.7,1.2)',color='0.84,0.84,0.88'),
'bus':dict(vClass='bus',guiShape='bus',length='12',width='2.5',maxSpeed='11.11',accel='1.2',decel='4',minGap='2.5',sigma='0.5',speedFactor='normc(1,0.08,0.7,1.2)',color='0.88,0.40,0.22')}
ROUTES={
'NW':[('tqb_nw_in','tqb_se_out',.65),('tqb_nw_in','ltn_2_out',.20),('tqb_nw_in','ltn_3_out',.15)],
'SE':[('tqb_se_in','tqb_nw_out',.65),('tqb_se_in','ltn_3_out',.20),('tqb_se_in','ltn_2_out',.15)],
'NE':[('ltn_2_in','ltn_2_out',.85),('ltn_2_in','tqb_nw_out',.15)],
'SW':[('ltn_3_in','ltn_3_out',.85),('ltn_3_in','tqb_se_out',.15)]}
RATES={'light':(140,140,260,260),'normal':(300,300,650,650),'heavy':(650,650,1200,1200),'imbalanced':(150,500,1200,350)}
def write_xml(root,path):
    if hasattr(ET,'indent'): ET.indent(root,space='  ')
    ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)
def generate(scenario,seconds,seed):
    out=ROOT/'scenarios'/scenario; out.mkdir(parents=True,exist_ok=True)
    rng=random.Random(seed); r=ET.Element('routes')
    for typ,attrs in TYPES.items(): ET.SubElement(r,'vType',id=typ,**attrs)
    requests=[]
    for (approach,routes),rate in zip(ROUTES.items(),RATES[scenario]):
        ids=[]
        for j,(a,b,_) in enumerate(routes):
            rid=f'{approach}_{j}'; ids.append(rid); ET.SubElement(r,'route',id=rid,edges=f'{a} {b}')
        t=rng.expovariate(rate/3600)
        while t<seconds:
            typ=rng.choices(list(TYPES),weights=[76,22,2])[0]; route=rng.choices(ids,weights=[v[2] for v in routes])[0]
            requests.append((t,typ,route)); t+=rng.expovariate(rate/3600)
    for i,(t,typ,route) in enumerate(sorted(requests)):
        ET.SubElement(r,'vehicle',id=f'v{i:06d}',type=typ,route=route,depart=f'{t:.2f}',departLane='best',departSpeed='max')
    write_xml(r,out/'traffic.rou.xml')
    cfg=ET.Element('configuration'); inp=ET.SubElement(cfg,'input')
    ET.SubElement(inp,'net-file',value='../../map.net.xml'); ET.SubElement(inp,'route-files',value='traffic.rou.xml')
    tim=ET.SubElement(cfg,'time'); ET.SubElement(tim,'begin',value='0'); ET.SubElement(tim,'end',value=str(seconds)); ET.SubElement(tim,'step-length',value='0.2')
    proc=ET.SubElement(cfg,'processing'); ET.SubElement(proc,'time-to-teleport',value='-1'); ET.SubElement(proc,'waiting-time-memory',value=str(seconds+1))
    rnd=ET.SubElement(cfg,'random_number'); ET.SubElement(rnd,'seed',value=str(seed))
    write_xml(cfg,out/'simulation.sumocfg'); return len(requests)
def decorate(net):
    j=ET.parse(net).getroot().find("junction[@id='J']")
    cx,cy=float(j.get('x')),float(j.get('y'))
    # Local u runs NE, local v runs NW, matching the original road axes.
    def xy(u,v): return f'{cx+(u-v)/math.sqrt(2):.3f},{cy+(u+v)/math.sqrt(2):.3f}'
    root=ET.Element('additional')
    def poly(id,points,color,layer):
        ET.SubElement(root,'poly',id=id,color=color,fill='true',layer=str(layer),shape=' '.join(xy(*p) for p in points+[points[0]]))
    def rect(id,u,v,w,h,color,layer): poly(id,[(u,v),(u+w,v),(u+w,v+h),(u,v+h)],color,layer)
    def disk(id,u,v,r,color,layer): poly(id,[(u+r*math.cos(i*math.pi/8),v+r*math.sin(i*math.pi/8)) for i in range(16)],color,layer)
    # Background blocks leave generous clearance around all lanes. Buildings are decorative, not obstacles.
    for i,(su,sv) in enumerate([(1,1),(-1,1),(-1,-1),(1,-1)]):
        def box(label,u,v,w,h,c,l):
            a,b=sorted((su*u,su*(u+w))); d,e=sorted((sv*v,sv*(v+h))); rect(f'{label}_{i}',a,d,b-a,e-d,c,l)
        box('block',7,12,143,138,'0.88,0.89,0.83',-10)
        box('pavement_u',7,12,3,138,'0.73,0.73,0.70',-9)
        box('pavement_v',10,12,140,3,'0.73,0.73,0.70',-9)
        box('garden',14,19,34,28,'0.56,0.73,0.49',-8)
        for k,(u,v,w,h) in enumerate([(54,21,36,20),(99,21,37,24),(20,58,30,37),(59,53,35,42),(104,57,30,38),(25,109,50,23),(89,109,42,25)]):
            box(f'building_shadow{k}',u+1.8,v+1.8,w,h,'0.58,0.60,0.58',-6)
            box(f'building{k}',u,v,w,h,['0.78,0.65,0.52','0.79,0.77,0.69','0.69,0.73,0.76'][k%3],-5)
            box(f'roof{k}',u+2,v+2,w-4,h-4,['0.58,0.37,0.29','0.64,0.62,0.55','0.50,0.58,0.63'][k%3],-4)
        for k,(u,v) in enumerate([(17,23),(30,23),(43,23),(17,39),(30,39),(43,39),(13,53),(13,75),(13,100),(13,139),(52,17),(77,17),(102,17),(129,17)]):
            disk(f'tree_shadow_{i}_{k}',su*u+.6,sv*v+.5,2.1,'0.36,0.45,0.33',-3)
            disk(f'tree_{i}_{k}',su*u,sv*v,1.8,'0.25,0.48,0.27',-2)
    # Median fence is visual only. Keep it away from the central turning area.
    # The source carriageway centerline separation is 7.2m; lane width total 6.6m per carriageway.
    for u0,u1 in [(-150,-15),(15,150)]:
        rect(f'fence_{u0}',u0,-.12,u1-u0,.24,'0.50,0.53,0.55',-1)
    write_xml(root,ROOT/'decoration.add.xml')
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--seconds',type=int,default=3600); p.add_argument('--regenerate',action='store_true',help='overwrite demand files with the selected seed/duration'); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    if a.seconds<1 or not 0<=a.seed<=2147483647: p.error('seconds must be positive and seed must be in 0..2147483647')
    subprocess.run([sys.executable,str(ROOT/'build_map.py')],cwd=ROOT,check=True)
    decorate(ROOT/'map.net.xml')
    for s in RATES:
        if a.regenerate or not (ROOT/'scenarios'/s/'simulation.sumocfg').exists():
            print(s,generate(s,a.seconds,a.seed),'scheduled vehicles')
        else:
            print(s, 'existing scenario retained')
    print('Ready: scenarios/<name>/simulation.sumocfg')
if __name__=='__main__': main()
