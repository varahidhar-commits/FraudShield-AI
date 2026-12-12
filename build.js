const fs=require('fs'), read=f=>fs.readFileSync(f,'utf8').trim();
const l=JSON.parse(read('optimized_model.json')).learner;
const data={names:l.feature_names,trees:l.gradient_booster.model.trees.map(t=>[t.left_children,t.right_children,t.split_indices,t.split_conditions.map(Math.fround),t.sum_hessian]),cut:JSON.parse(read('threshold.json')).threshold,curve:read('cost_analysis.csv').split(/\r?\n/).slice(1).map(x=>x.split(',').map(Number)),examples:[],stats:[]};
if(+l.learner_model_param.base_score.replace(/[\[\]]/g,'')!==.5)throw Error('Check intercept');
function score(x){
 let z=0;
 for(const [L,R,F,V] of data.trees){
  let i=0;
  while(L[i]>=0)i=Math.fround(x[F[i]])<V[i]?L[i]:R[i];
  z=Math.fround(z+V[i]);
 }
 return Math.fround(1/(1+Math.exp(-z)))
}
let rows=read(process.argv[2]).split(/\r?\n/).slice(1).map(line=>{
 const x=line.replaceAll('"','').split(',').map(Number),y=x.pop();
 if(x.length!==30||!x.every(Number.isFinite))throw Error('Invalid test row');
 return {x,y,p:score(x)}
}).sort((a,b)=>b.p-a.p);
for(const [t] of data.curve){
 let tp=0,fp=0,fn=0,loss=0;
 for(const {p,x,y} of rows)if(p>=Math.fround(t)){if(y)tp++;else fp++}else if(y){fn++;loss+=Math.fround(x[29])}
 data.stats.push({t,tp,fp,fn,loss:+loss.toFixed(2),cost:+(loss+5*(tp+fp)).toFixed(2)})
}
data.n=rows.length;
data.examples=[...rows.slice(0,12),...rows.filter(r=>!r.y&&r.p>=data.cut).slice(0,5),...rows.filter(r=>r.y&&r.p<data.cut).slice(0,5),...rows.slice(-8)];
console.log(data.n,data.stats[49],data.stats[97]);
fs.writeFileSync('FraudShield.html',read('template.html').replace('/*DATA*/',JSON.stringify(data)).replace('/*SCORE*/',score.toString()))
