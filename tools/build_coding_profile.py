#!/usr/bin/env python3
"""Build an approximate coding-agent reuse-distance profile from CacheWise traces.

CacheWise events expose session/timestamps and input/cache_creation/cache_read token counts,
but no original block hash IDs or prompt text. This script reconstructs a sequential
prefix-block trace from those token counts (cache_read = reused prefix blocks; input+creation
= newly appended blocks), computes LRU stack distances, and emits the same profile schema
used by kvcalc-v2's working-set model. It is an APPROXIMATION, clearly labelled in the UI.
"""
import json, glob, math, bisect, os, sys, urllib.request, zipfile, tempfile, shutil

URL = 'https://github.com/cachewise-project/cachewise-coding-traces/archive/refs/heads/main.zip'

def load_sessions(base):
    sessions=[]
    for f in sorted(glob.glob(base+'/**/events.json',recursive=True)):
        evs=json.load(open(f)); seen={}
        for e in evs:
            if e.get('event_type')!='llm_call': continue
            rid=e.get('request_id') or e.get('message_id')
            if rid not in seen: seen[rid]=e
        arr=sorted(seen.values(),key=lambda e:e.get('timestamp',''))
        if arr: sessions.append((f.split('/')[-2],arr))
    return sessions

def synth_block_refs(sessions):
    refs=[]
    for sid,arr in sessions:
        prev=[]; next_id=1
        for e in arr:
            inp=e.get('input_tokens',0) or 0
            cr=e.get('cache_creation_input_tokens',0) or 0
            rd=e.get('cache_read_input_tokens',0) or 0
            total=inp+cr+rd
            tb=max(1,math.ceil(total/512))
            hb=min(tb, math.floor(rd/512), len(prev))
            prefix=prev[:hb]
            nb=tb-hb
            new=[f'{sid}:b{next_id+i}' for i in range(nb)]
            next_id+=nb
            cur=prefix+new
            refs.extend((sid,b) for b in cur)
            prev=cur
    return refs

def stack_distances(refs):
    total=len(refs); bit=[0]*(total+1)
    def add(i,d):
        i+=1
        while i<len(bit): bit[i]+=d; i+=i&-i
    def pref(i):
        i+=1; s=0
        while i>0: s+=bit[i]; i-=i&-i
        return s
    last={}; active=0; dists=[]
    for t,b in enumerate(refs):
        if b in last:
            old=last[b]; dists.append(active-pref(old))
            add(old,-1); add(t,1); last[b]=t
        else:
            last[b]=t; add(t,1); active+=1; dists.append(None)
    return dists

def build(sessions):
    refs=synth_block_refs(sessions)
    dists=stack_distances(refs)
    seen=sorted(d for d in dists if d is not None)
    total=len(refs); unique=len(set(refs))
    maxd=max(seen) if seen else 0
    ceiling=len(seen)/total
    sum_tb=sum_hb=0; reqs=0
    for sid,arr in sessions:
        for e in arr:
            inp=e.get('input_tokens',0) or 0; cr=e.get('cache_creation_input_tokens',0) or 0; rd=e.get('cache_read_input_tokens',0) or 0
            tb=max(1,math.ceil((inp+cr+rd)/512)); sum_tb+=tb; sum_hb+=min(tb,math.floor(rd/512)); reqs+=1
    maxcap=max(1,maxd+1)
    caps={0,1,2,4,8,16,32,64,128,256,512,1024}
    N=72
    for i in range(1,N+1): caps.add(max(1,int(round(math.exp(math.log(maxcap)*i/N)))))
    caps.add(maxcap); caps=sorted(c for c in caps if c<=maxcap*2)
    pts=[[c, round((0 if c<=0 else bisect.bisect_left(seen,c)/total),8)] for c in caps]
    ws={}
    for target in [0.5,0.8,0.9,0.95]:
        if target<=ceiling:
            idx=math.ceil(target*total)-1
            ws[str(target)]=seen[max(0,min(len(seen)-1,idx))]+1
        else: ws[str(target)]=None
    return {'id':'coding','title':'Coding-agent synthetic block trace from CacheWise session/cache-token statistics (approximate)',
            'source':'CacheWise Coding Traces','url':'https://github.com/cachewise-project/cachewise-coding-traces',
            'license':'No license declared by upstream repository','trace':'sessions_events.json (synthetic block reconstruction)',
            'method':'CacheWise LLM-call timestamps and input/cache_creation/cache_read token counts -> prefix block sequence reconstruction; no original prompt hashes available',
            'requests':reqs,'sessions':len(sessions),'blockRefs':total,'uniqueBlocks':unique,
            'blockTokens':512,'seenBlocks':len(seen),'maxStackDistanceBlocks':maxd,
            'hitCeiling':round(ceiling,8),'observedBlockReadRatio':round(sum_hb/sum_tb,8),
            'workingSetBlocks':ws,'points':pts,'approximate':True}

if __name__=='__main__':
    outdir=sys.argv[1] if len(sys.argv)>1 else '.'
    tmp=tempfile.mkdtemp(prefix='cachewise_')
    try:
        zpath=os.path.join(tmp,'traces.zip'); urllib.request.urlretrieve(URL,zpath)
        with zipfile.ZipFile(zpath) as z: z.extractall(tmp)
        root=glob.glob(os.path.join(tmp,'cachewise-coding-traces-*'))[0]
        sessions=load_sessions(os.path.join(root,'parsed_traces'))
        prof=build(sessions)
        out=json.dumps(prof,ensure_ascii=False,separators=(',',':'))
        os.makedirs(outdir,exist_ok=True); open(os.path.join(outdir,'profile_coding.json'),'w').write(out)
        print('coding sessions',prof['sessions'],'requests',prof['requests'],'refs',prof['blockRefs'],'hitCeiling',prof['hitCeiling'],'observed',prof['observedBlockReadRatio'],'points',len(prof['points']))
    finally:
        shutil.rmtree(tmp,ignore_errors=True)
