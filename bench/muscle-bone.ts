// Where the muscles lie against the skull (decision log 55): tissue thickness against bone depth per region, and per muscle the
// share of its tets and drawn points that are behind bone (a ray straight outward from them hits bone within 2 cm), its
// width and how far back it reaches. Run: npx tsx bench/muscle-bone.ts
import { driveSim } from './lib/driveSim';
import type { SkullGeometry } from '../src/sim/skull';
import { ribbonPositions } from '../src/sim/anatomy';
const { sim } = driveSim('muscles');
const m = sim.mesh, S = m.nSurf, r = m.rest, L = m.layers;
const B = evalBone(sim.opts.mesh.skull!);
// depth of bone under skin along extrusion direction
const nFace = 468; const dep = new Float64Array(nFace), th = new Float64Array(nFace);
const region = (x:number,y:number)=> y>5?'forehead':y>1?'eyes/temple':y>-3?'midface':y>-6?'mouth level':'chin/jaw';
const acc:any={};
const used=new Set(m.skinTris);
for (let v=0;v<nFace;v++){ if(!used.has(v))continue; const a=v*3,b=(L*S+v)*3; const d=[0,1,2].map(c=>r[b+c]-r[a+c]); const t=Math.hypot(...d); th[v]=t; const u=d.map(c=>c/t);
 const h=B.ray([r[a],r[a+1],r[a+2]],u,0.04); dep[v]=h;
 const k=region(r[a]*100,r[a+1]*100); (acc[k]??=[]).push([t*1e3,h*1e3]); }
for(const k in acc){const A=acc[k];const inb=A.filter((q:any)=>q[1]<q[0]);const md=(z:number[])=>z.sort((a,b)=>a-b)[z.length>>1];console.log(k,'n',A.length,'deep node past bone',inb.length,'median tissue',md(A.map((q:any)=>q[0])).toFixed(1),'median bone depth',md(A.map((q:any)=>q[1])).toFixed(1),'min',Math.min(...A.map((q:any)=>q[1])).toFixed(1));}
const fb=sim.model.fiber!;
let back=0,act=0;for(let t=0;t<m.tets.length/4;t++)if(fb.muscle[t]>=0&&r[m.tets[t*4]*3+2]<-0.03){back++;if(sim.model.active?.includes(t))act++;}
console.log('muscle tets on the back of the head (z < -3 cm)',back,'of them simulated',act);
console.log('muscle | tets | tet centroid inside bone % | max depth mm | max |x| cm | min z cm | drawn pts inside %');
fb.names.forEach((n,mi)=>{ let c=0,ins=0,mx=0,X=0,Z=9; for(let t=0;t<m.tets.length/4;t++){ if(fb.muscle[t]!==mi&&fb.muscle2?.[t]!==mi)continue; c++; const p=[0,1,2].map(k=>(r[m.tets[t*4]*3+k]+r[m.tets[t*4+1]*3+k]+r[m.tets[t*4+2]*3+k]+r[m.tets[t*4+3]*3+k])/4); const d=B.inside(p); if(d>0){ins++;mx=Math.max(mx,d)} X=Math.max(X,Math.abs(p[0]));Z=Math.min(Z,p[2]);}
 console.log(n,'|',c,'|',(100*ins/Math.max(1,c)).toFixed(0),'|',(mx*1e3).toFixed(1),'|',(X*100).toFixed(1),'|',(Z*100).toFixed(1),'|',sim.mesh?drawn(mi):'');});
function drawn(mi:number){const p=ribbonPositions(m,fb.ribbons![mi]);let k=0,X=0,Z=9;for(let i=0;i<p.length;i+=3){if(B.inside([p[i],p[i+1],p[i+2]])>0)k++;X=Math.max(X,Math.abs(p[i]));Z=Math.min(Z,p[i+2]);}return (300*k/p.length).toFixed(0)+`  X ${(X*100).toFixed(1)} Z ${(Z*100).toFixed(1)}`;}
function evalBone(g: SkullGeometry){
 const T:number[][]=[];
 for(const q of g.parts) if(q.kind==='bone') for(let t=0;t<q.indices.length;t+=3){const a:number[]=[];for(let k=0;k<3;k++)for(let c=0;c<3;c++)a.push(q.positions[q.indices[t+k]*3+c]);T.push(a);}
 const C=0.01,grid=new Map<string,number[]>();
 T.forEach((a,i)=>{const lo=[0,1,2].map(c=>Math.floor(Math.min(a[c],a[3+c],a[6+c])/C)),hi=[0,1,2].map(c=>Math.floor(Math.max(a[c],a[3+c],a[6+c])/C));for(let x=lo[0];x<=hi[0];x++)for(let y=lo[1];y<=hi[1];y++)for(let z=lo[2];z<=hi[2];z++){const k=x+','+y+','+z;(grid.get(k)??grid.set(k,[]).get(k)!).push(i);}});
 const ray=(o:number[],d:number[],max:number)=>{const s=new Set<number>();for(let t=0;t<=max+C;t+=C/3){const c=[0,1,2].map(k=>Math.floor((o[k]+d[k]*t)/C));for(let i=-0;i<=0;i++)for(const q of grid.get(c.join(','))??[])s.add(q);}
  let best=Infinity;for(const i of s){const a=T[i];const e1=[a[3]-a[0],a[4]-a[1],a[5]-a[2]],e2=[a[6]-a[0],a[7]-a[1],a[8]-a[2]];const p=[d[1]*e2[2]-d[2]*e2[1],d[2]*e2[0]-d[0]*e2[2],d[0]*e2[1]-d[1]*e2[0]];const det=e1[0]*p[0]+e1[1]*p[1]+e1[2]*p[2];if(Math.abs(det)<1e-16)continue;const w=[o[0]-a[0],o[1]-a[1],o[2]-a[2]];const u=(w[0]*p[0]+w[1]*p[1]+w[2]*p[2])/det;if(u<0||u>1)continue;const q=[w[1]*e1[2]-w[2]*e1[1],w[2]*e1[0]-w[0]*e1[2],w[0]*e1[1]-w[1]*e1[0]];const v=(d[0]*q[0]+d[1]*q[1]+d[2]*q[2])/det;if(v<0||u+v>1)continue;const t=(e2[0]*q[0]+e2[1]*q[1]+e2[2]*q[2])/det;if(t>=0&&t<=max&&t<best)best=t;}return best;};
 // outward direction: from vertical axis through (0,y,-0.02)
 const inside=(p:number[])=>{const o=[p[0],0,p[2]+0.02];const l=Math.hypot(...o)||1;const h=ray(p,o.map(c=>c/l),0.02);return h===Infinity?0:h;};
 return {ray,inside};
}
