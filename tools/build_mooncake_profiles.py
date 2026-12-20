import json, bisect, math, os, sys, urllib.request
from collections import defaultdict

def load_trace(path):
    reqs=[]
    with open(path) as f:
        for line in f:
            if not line.strip(): continue
            reqs.append(json.loads(line))
    reqs.sort(key=lambda r: (r.get('timestamp',0), r.get('input_length',0), r.get('output_length',0)))
    return reqs

def stack_distances(reqs):
    total_refs=sum(len(r.get('hash_ids',[])) for r in reqs)
    bit=[0]*(total_refs+1)
    def add(i,delta):
        i+=1
        while i<len(bit):
            bit[i]+=delta; i+=i&-i
    def prefix(i):
        # count indices <= i, i 0-based
        i+=1; s=0
        while i>0:
            s+=bit[i]; i-=i&-i
        return s
    last={}
    active=0
    dists=[]
    refs=0
    for r in reqs:
        for b in r.get('hash_ids',[]):
            t=refs
            if b in last:
                old=last[b]
                # before move: active distinct pages with last index > old
                d=active - prefix(old)
                dists.append(d)
                add(old,-1); last[b]=t; add(t,1)
            else:
                last[b]=t; add(t,1); active+=1
                dists.append(None)
            refs+=1
    return dists,total_refs,active

def build_profile(path,name,description):
    reqs=load_trace(path)
    dists,total_refs,unique=stack_distances(reqs)
    seen=[d for d in dists if d is not None]
    seen.sort()
    maxd=max(seen) if seen else 0
    hit_ceiling=len(seen)/max(1,total_refs)
    # capacities in 512-token blocks; log-spaced ~64 points, include 0 and max
    maxcap=max(1,maxd+1)
    caps={0}
    # powers / geometric grid
    N=72
    for i in range(1,N+1):
        v=int(round(math.exp(math.log(maxcap)*i/N)))
        caps.add(max(1,v))
    caps.add(maxcap)
    # also include small 1..32 capacities
    for v in [1,2,4,8,16,32,64,128,256,512,1024]: caps.add(v)
    caps=sorted(c for c in caps if c<=maxcap+maxcap)
    pts=[]
    for c in caps:
        hit=0 if c<=0 else bisect.bisect_left(seen,c)/max(1,total_refs)
        pts.append([c,round(hit,8)])
    # max capacity beyond maxd same ceiling; support maxCapBlocks=maxd+1
    working={}
    for target in [0.5,0.8,0.9,0.95]:
        if target<=hit_ceiling:
            idx=math.ceil(target*total_refs)-1
            idx=max(0,min(len(seen)-1,idx))
            working[str(target)]=seen[idx]+1
        else:
            working[str(target)]=None
    return {
      'id':name,
      'title':description,
      'source':'Mooncake FAST\'25 Trace Release',
      'url':'https://github.com/kvcache-ai/Mooncake/blob/main/FAST25-release/README.md',
      'license':'Apache-2.0',
      'trace':os.path.basename(path),
      'requests':len(reqs),
      'blockRefs':total_refs,
      'uniqueBlocks':unique,
      'blockTokens':512,
      'seenBlocks':len(seen),
      'maxStackDistanceBlocks':maxd,
      'hitCeiling':round(hit_ceiling,8),
      'workingSetBlocks':working,
      'points':pts
    }

if __name__=='__main__':
    sources = [
        ('chat','Mooncake conversation workload (one-hour sampled production trace)',
         'https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/conversation_trace.jsonl'),
        ('agent','Mooncake tool-agent workload (one-hour sampled production trace)',
         'https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/toolagent_trace.jsonl')]
    outdir = sys.argv[1] if len(sys.argv)>1 else '.'
    os.makedirs(outdir, exist_ok=True)
    for name,desc,url in sources:
        local = f'/tmp/kvcalc_{name}_trace.jsonl'
        if not os.path.exists(local):
            urllib.request.urlretrieve(url, local)
        prof=build_profile(local,name,desc)
        out=json.dumps(prof,ensure_ascii=False,separators=(',',':'))
        open(os.path.join(outdir,'profile_'+name+'.json'),'w').write(out)
        print(name,'requests',prof['requests'],'refs',prof['blockRefs'],'unique',prof['uniqueBlocks'],'maxD',prof['maxStackDistanceBlocks'],'ceiling',prof['hitCeiling'],'points',len(prof['points']),'bytes',len(out),'working',prof['workingSetBlocks'])
