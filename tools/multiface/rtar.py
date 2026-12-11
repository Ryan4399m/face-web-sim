# list / extract members of a remote tar via HTTP range requests
import subprocess, sys, json, os
import time
def rng(url,a,b):
    for k in range(8):
        r=subprocess.run(['curl','-s','--max-time','60','-r',f'{a}-{b}',url],capture_output=True)
        if r.returncode==0 and len(r.stdout)==b-a+1: return r.stdout
        time.sleep(2*(k+1))
    raise RuntimeError(f'range {a}-{b} failed')
def walk(url, want=None, stop=None):
    off=0; out=[]
    while True:
        h=rng(url,off,off+511)
        if len(h)<512 or h[:1]==b'\0': break
        name=h[:100].rstrip(b'\0').decode()
        prefix=h[345:500].rstrip(b'\0').decode()
        if prefix: name=prefix+'/'+name
        size=int(h[124:136].rstrip(b'\0 ').decode() or '0',8)
        typ=h[156:157]
        if typ==b'L':  # GNU long name
            d=rng(url,off+512,off+512+size-1); name=d.rstrip(b'\0').decode()
            off+=512+((size+511)//512)*512
            h=rng(url,off,off+511); size=int(h[124:136].rstrip(b'\0 ').decode() or '0',8)
        out.append((name,off+512,size))
        if want and want(name):
            yield name, rng(url,off+512,off+512+size-1)
        if stop and stop(name): break
        off+=512+((size+511)//512)*512
    yield '__list__', out
