
const fs=require('node:fs');
const rows=fs.readFileSync(process.argv[2],'utf8').trim().split(/\r?\n/).map(line=>{
 const [year,course,week,r,a,h,b,y,id]=line.split(',');
 return {year,course,id,r:+r,y:+y,x:[+week,Math.log1p(+r),+a,Math.log1p(+h),+b]};
});
const train=rows.filter(o=>o.year!=='2021'), test=rows.filter(o=>o.year==='2021');
const mean=train[0].x.map((_,j)=>train.reduce((s,o)=>s+o.x[j],0)/train.length);
const sd=mean.map((m,j)=>Math.sqrt(train.reduce((s,o)=>s+(o.x[j]-m)**2,0)/train.length));
for(const o of rows)o.x=[1,...o.x.map((v,j)=>(v-mean[j])/sd[j])];
const w=Array(6).fill(0), sigmoid=z=>1/(1+Math.exp(-z));
const risk=o=>sigmoid(o.x.reduce((s,v,j)=>s+v*w[j],0));
for(let it=0;it<1800;it++){
 const g=Array(6).fill(0);
 for(const o of train){
  const e=risk(o)-o.y;
  o.x.forEach((v,j)=>g[j]+=e*v);
 }
 w.forEach((v,j)=>w[j]-=.15*(g[j]/train.length+(j?0.001*v:0)));
}
function metrics(data,score){
 const pairs=data.map(o=>[score(o),o.y]).sort((a,b)=>b[0]-a[0]);
 const n=pairs.length, p=pairs.reduce((s,o)=>s+o[1],0);
 let tp=0,fp=0,auc=0,ap=0;
 for(let i=0;i<n;){
  let j=i,h=0;
  while(j<n&&pairs[j][0]===pairs[i][0])h+=pairs[j++][1];
  const f=j-i-h;
  auc+=f*(tp+h/2); tp+=h; fp+=f;
  ap+=h*tp/(tp+fp);
  i=j;
 }
 return {n,p,prevalence:p/n,auroc:auc/(p*(n-p)),ap:ap/p};
}
const out={train_landmarks:train.length,train_events:train.filter(o=>o.y).length,results:{}};
for(const label of ['Pooled',...new Set(test.map(o=>o.course))]){
 const data=label==='Pooled'?test:test.filter(o=>o.course===label);
 out.results[label]={logistic:metrics(data,risk),recency:metrics(data,o=>o.r),brier:data.reduce((s,o)=>s+(risk(o)-o.y)**2,0)/data.length};
}

const clusters=new Map();
for (const row of test){
 if(!clusters.has(row.id))clusters.set(row.id,[]);
 clusters.get(row.id).push(row);
}
const groups=[...clusters.values()];
let seed=6216;
function draw(n){
 seed=(Math.imul(seed,1664525)+1013904223)>>>0;
 return Math.floor(seed/4294967296*n);
}
const metricsByRep=[];
for(let i=0;i<2000;i++){
 const sample=[];
 for(let j=0;j<groups.length;j++)sample.push(...groups[draw(groups.length)]);
 const a=metrics(sample,risk), b=metrics(sample,o=>o.r);
 metricsByRep.push([a.auroc,a.ap,b.auroc,b.ap,a.auroc-b.auroc,a.ap-b.ap]);
}
const keys=['logistic_auroc','logistic_ap','recency_auroc','recency_ap','paired_auroc_difference','paired_ap_difference'];
out.bootstrap={replicates:2000,seed:6216,heldout_ids:groups.length,intervals:{}};
keys.forEach((key,j)=>{
 const values=metricsByRep.map(r=>r[j]).sort((a,b)=>a-b);
 out.bootstrap.intervals[key]=[values[49],values[1949]];
});

console.log(JSON.stringify(out,null,2));


