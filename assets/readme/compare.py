"""The comparison in the README: the same probes and the same model on two builds.
  python3 assets/readme/compare.py /path/to/sculta /path/to/schnapps [-v]   (needs Pillow; ffmpeg for the video probe)"""
import subprocess,json,struct,os,re,time,statistics as st,resource,sys,tempfile,shutil
from PIL import Image
SC,SN=[os.path.abspath(a) for a in sys.argv[1:3]]  # each with its -mcp binary beside it
HERE=os.path.dirname(os.path.abspath(__file__))
BIN={"Sculta 0.5.0":SC,"Schnapps":SN}
W=tempfile.mkdtemp(); Image.new("RGB",(8,8),(200,60,20)).save(W+"/t.png"); _r=Image.new("RGB",(64,64),"white"); _r.paste((20,20,20),(16,16,48,48)); _r.save(W+"/ref.png")
def glb(p):
    d=open(p,'rb').read(); n=struct.unpack_from('<I',d,12)[0]; return json.loads(d[20:20+n])
def run(b,args,code=None,name="m"):
    f=f"{W}/{name}.schnapps"
    if code is not None: open(f,"w").write(code)
    r=subprocess.run([b]+[a.replace("@F",os.path.abspath(f)).replace("@W",os.path.abspath(W)) for a in args],capture_output=True,text=True,timeout=60,cwd=W)
    out=r.stdout+r.stderr
    return r.returncode==0 and not any(l.startswith("ERR") for l in out.splitlines()), out
EV=["eval","--strict","--scene","--out","@W/o.glb","@F"]
def has(key): return lambda: key(glb(W+"/o.glb"))
P=[
("Clips of moving parts: anim(), turn(), slide()",EV,'A = box(1,1,1) | pivot((0,0,0))\nanim("open") | turn("A", axis=z, keys=[(0,0),(1,90)])\n',has(lambda g:bool(g.get("animations")))),
("Parts parented to parts: parent()",EV,'A = box(1,1,1)\nB = box(0.2,0.2,0.2) | move(0,0,0.6) | parent("A")\n',has(lambda g:any(n.get("children") for n in g["nodes"] if n.get("name")=="A"))),
("Ambient occlusion bake: bake_ao()",EV,'A = box(1,1,1)\nB = box(1,1,1) | move(0.9,0,0.5)\nbake_ao()\n',has(lambda g:any("COLOR_0" in p["attributes"] for m in g["meshes"] for p in m["primitives"]))),
("Edge wear mask: bake_wear()",EV,'A = box(1,1,1) | bevel(all, 0.05)\nbake_wear()\n',has(lambda g:any("COLOR_0" in p["attributes"] for m in g["meshes"] for p in m["primitives"]))),
("Occlusion texture: bake_ao_tex()",EV,'A = box(1,1,1)\nB = box(1,1,1) | move(0.9,0,0.5)\nbake_ao_tex(size=64)\n',has(lambda g:any("occlusionTexture" in m for m in g["materials"]))),
("Normal map from a detailed part: bake_normal()",EV,'Low = box(1,1,0.2)\nHigh = box(1,1,0.2) | add(sphere(0.2) | move(0,0,0.1))\nbake_normal(from="High", to="Low", size=64)\n',has(lambda g:any("normalTexture" in m for m in g["materials"]))),
("Collision shapes for Godot: collider()",EV,'A = box(1,1,1)\ncollider("A", "box")\n',has(lambda g:any("col" in n.get("name","") for n in g["nodes"]))),
("Organic shapes: blob()",EV,'A = blob([(0,0,0,0.1),(0.12,0,0,0.08)], k=0.05, res=0.01)\n',None),
("Image textures in the file: mat(texture=)",EV,'A = box(1,1,1) | mat("M", texture="t.png")\n',has(lambda g:bool(g.get("images")))),
("Fast box UVs (box_uv)",EV,'A = box(1,1,1) | box_uv()\n',None),
("Y-up scripts: axes(\"y_up\")",EV,'axes("y_up")\nA = box(1,1,1)\n',None),
("One-report command: check",["check","@F"],'A = box(1,1,1)\n',None),
("Silhouette against a reference: check --ref",["check","@F","--ref","@W/ref.png","--view","front"],'A = box(1,1,1)\n',None),
("Any-camera labelled views: look",["look","--sheet","34,front","--labels","-o","@W/l.png","@F"],'A = box(1,1,1)\n',None),
("Video of a clip: look --video",["look","--anim","open","--video","@W/v.mp4","--size","128","@F"],'A = box(1,1,1) | pivot((0,0,0))\nanim("open", length=0.2) | turn("A", axis=z, keys=[(0,0),(0.2,90)])\n',None),
("Triangle budget per part: --budget",["check","@F","--budget","A=100"],'A = box(1,1,1)\n',None),
("Smooth blends: smooth_add()",EV,'A = sphere(0.5) | smooth_add(sphere(0.4) | move(0.6,0,0), 0.15)\n',None),
("Swing clearance check: swing_clear()",["eval","--strict","--scene","@F"],'A = box(1,0.1,1)\nB = box(0.2,0.2,0.2) | move(0,2,0)\nswing_clear(A, B, origin=(0,0,0), axis=z, deg=90)\n',None),
("Conditions and filters in scripts",EV,'_n = 3 if 2 > 1 else 5\nA = add([box(0.1,0.1,0.1) | move(i,0,0) for i in range(6) if i % 2 == 0])\n',None),
("Format conversion: convert",["convert","@W/pre.glb","@W/c.stl"],None,None),
("Token ledger and doctor",["doctor"],None,None),
("STEP export",["eval","--strict","--out","@W/o.step","@F"],'A = box(1,1,1) | cut(cyl(0.2,2))\n',None),
]
res={}
open(W+'/pre.schnapps','w').write('A = box(1,1,1)\n'); subprocess.run([SN,'eval','--strict','--out',W+'/pre.glb',W+'/pre.schnapps'],capture_output=True)
for name,args,code,chk in P:
    row=[]
    for label,b in BIN.items():
        if os.path.exists(W+"/o.glb") and args is EV: os.remove(W+"/o.glb")
        ok,out=run(b,args,code)
        if ok and chk:
            try: ok=bool(chk())
            except Exception as e: ok=False
        row.append(ok)
        if not ok and "-v" in sys.argv: print("   ",label,name,"->",out.strip().splitlines()[-1][:160] if out.strip() else "")
    if args[0]=="convert":  # needs a glb from an earlier probe
        pass
    res[name]=row; print(f"{'yes' if row[0] else 'no ':4s} {'yes' if row[1] else 'no ':4s} {name}")
# metrics
# the supply case cut down to what both engines read: no clips, colliders, bake or parent()
src=open(HERE+"/../../examples/animated/supply_case.schnapps").read()
src=re.sub(r'(?ms)^anim\(.*?\n\n','',src+"\n"); src=re.sub(r'(?m)^(collider|bake_ao)\(.*\n','',src)
src=re.sub(r' \| parent\("\w+"\)','',src).replace(", smooth=4)",")")
case=W+"/static_case.schnapps"; open(case,"w").write(src)
def bench(b,args,n=15):
    ts=[]
    for _ in range(n+1):
        t=time.perf_counter(); subprocess.run([b]+args,capture_output=True,check=True); ts.append((time.perf_counter()-t)*1000)
    return st.median(ts[1:])
def rss(b,args):
    r=subprocess.run(["python3","-c","import resource,subprocess,sys;subprocess.run(sys.argv[1:],capture_output=True);print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)",b]+args,capture_output=True,text=True); return int(r.stdout)/1024
print()
for label,b in BIN.items():
    mcp=b+"-mcp"
    tl=subprocess.run([mcp],input='{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n',capture_output=True,text=True,timeout=20).stdout
    tools=json.loads(tl.splitlines()[0])["result"]["tools"]
    a=["eval","--strict","--scene","--out",W+"/b.glb",case]
    g=glb(W+"/b.glb") if subprocess.run([b]+a,capture_output=True).returncode==0 else None
    tris=sum(g["accessors"][p["indices"]]["count"]//3 for m in g["meshes"] for p in m["primitives"]) if g else None
    print(f"{label:13s} cli {os.path.getsize(b)/1e6:.2f} MB | mcp {os.path.getsize(mcp)/1e6:.2f} MB | spec {len(subprocess.run([b,'spec'],capture_output=True,text=True).stdout)} chars | mcp tools {len(tools)}, schema {len(json.dumps(tools))} chars | static case: {bench(b,a):.1f} ms, peak {rss(b,a):.1f} MiB, {tris} tris, glb {os.path.getsize(W+'/b.glb')//1024} KiB | --version {bench(b,['--version']):.1f} ms")
shutil.rmtree(W)
