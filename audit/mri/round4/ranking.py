from helpers import *

def compactness(mask):
 a=int(mask.sum())
 if not a:return 0.
 z=np.pad(mask.astype(np.int8),1);per=int(np.abs(np.diff(z,axis=0)).sum()+np.abs(np.diff(z,axis=1)).sum())
 return min(1.,4*np.pi*a/(per*per))

def select(stats,compact,continuity):
 result={};rankings={};gated={}
 for organ,point in [('liver',(.25,.25)),('spleen',(.75,.75)),('kidney',(.5,.75))]:
  rows=[]
  for v in stats:
   if not v['area']:continue
   x,y,c=v['x'],v['y'],v['cluster']
   eligible=(x<.5 and y<.5) if organ=='liver' else (x>.5 and y>.5 and c!=result['liver']) if organ=='spleen' else (y>.5 and c not in result.values())
   if not eligible:continue
   pos=float(np.exp(-((x-point[0])**2+(y-point[1])**2)/(2*.25**2)))
   score=(pos+float(compact[c])+float(continuity[c]))/3
   rows.append(dict(cluster=c,score=score,position=pos,compactness=float(compact[c]),continuity=float(continuity[c])))
  rows.sort(key=lambda v:(-v['score'],v['cluster']));result[organ]=rows[0]['cluster'] if rows else None
  margin=rows[0]['score']-(rows[1]['score'] if len(rows)>1 else 0) if rows else None
  gated[organ]=result[organ] if rows and rows[0]['score']>=.5 and margin>=.05 else None
  rankings[organ]=dict(candidates=rows,margin=margin,accepted=gated[organ] is not None)
 return result,gated,rankings
